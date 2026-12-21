"""Goal-conditioned manipulation with learned gripper actions and physical outcome checks."""

from dataclasses import dataclass
from enum import Enum
from itertools import permutations

import gymnasium as gym
import mujoco
import numpy as np

from ..control.ik import ArmIK, rotmat_to_rotvec, rotvec_to_rotmat
from ..target import CUBES, OBJECTS
from .reach_pose import OBS_FIELDS as REACH_FIELDS, ReachPoseEnv
from .scene_reset import SceneReset

GAMMA = 0.995
LIFT_HEIGHT = 0.025
HOLD_STEPS = 6
HOME_TOL_RAD = 0.04
HOME_SPEED_RAD_S = 0.12
HOME_HOLD_STEPS = 6
STACK_CASES = tuple(permutations(CUBES, 2))
COURSES = ("grasp", "place")
OBS_FIELDS = {
    **REACH_FIELDS, "grasp_or_place": 2, "object_relative_goal": 3,
    "object_velocity": 6, "has_bilateral_contact": 1, "object_lift": 1,
    "support_gap": 1, "support_margin": 1, "support_contact": 1, "time_remaining": 1,
}
OBS_SIZE = sum(OBS_FIELDS.values())
HORIZON = 420
GRASP_DEADLINE = 160
GRIP_INCREMENT = 0.045
RELEASE_GAP = 0.0025
SUPPORT_STEPS = 12
CONTACT_GRACE = 4
RELEASE_GRACE = 10
# 方块边长 25 mm，_support_frame 已含 3 mm 余量；这里再放宽 4 mm，
# 让“放稳但略偏”的叠放也算落位成功，而不是逼策略去追毫米级对中。
PLACEMENT_MARGIN = -0.004
PLACEMENT_DEADLINES = {"above_support": 90, "place": 105, "retreat": 60, "empty_return": 100}


class Phase(Enum):
    APPROACH = "approach"
    PICK = "pick"
    LIFT = "lift"
    HELD_RETURN = "held_return"
    ABOVE_SUPPORT = "above_support"
    PLACE = "place"
    RETREAT = "retreat"
    EMPTY_RETURN = "empty_return"


@dataclass(frozen=True)
class Task:
    pick: str
    destination: str | None = None

    def __post_init__(self):
        if self.pick not in OBJECTS:
            raise ValueError(f"Unknown pick object: {self.pick}")
        if self.destination not in (None, "blue_zone") and (self.pick, self.destination) not in STACK_CASES:
            raise ValueError("Stacking requires two different cubes")

    @property
    def kind(self):
        if self.destination is None:
            return "grasp"
        return "zone" if self.destination == "blue_zone" else "stack"


def object_contacts(mj, object_geom):
    return {contact.geom2 if contact.geom1 == object_geom else contact.geom1
            for contact in mj.data.contact if object_geom in (contact.geom1, contact.geom2)}


class CurriculumEnv(ReachPoseEnv, gym.Env):
    def __init__(self, cfg, *, course="grasp"):
        if course not in COURSES:
            raise ValueError(f"Unknown course: {course}")
        self.scene = SceneReset(cfg)
        super().__init__(cfg, simulation=self.scene.mj)
        self.course = course
        self.reward_config = cfg["curriculum_reward"]
        self.gamma = self.reward_config.get("placement_gamma", GAMMA) if course == "place" else GAMMA
        self.action_space = gym.spaces.Box(-1.0, 1.0, (7,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
        model = self.mj.model
        self.object_geoms = {name: model.geom(f"{name}_geom").id for name in OBJECTS}
        self.left_fingers = {geom for geom in range(model.ngeom)
                             if model.geom(geom).name.startswith("gripper_left")}
        self.right_fingers = {geom for geom in range(model.ngeom)
                              if model.geom(geom).name.startswith("gripper_right")}
        self.fingers = self.left_fingers | self.right_fingers
        self.scratch = mujoco.MjData(model)
        self.waypoint_ik = ArmIK(self.mj, cfg)
        self.waypoint_ik.data = self.scratch
        self.zone = model.geom("blue_zone")
        self.table_geom = model.geom("table_top").id
        env_cfg = cfg.get("env", {}) or {}
        # 观测里的夹爪目标开度：TCP 距抓取位姿小于该值时转为闭合。
        self.grip_close_distance = float(env_cfg.get("gripper_close_distance_m", 0.02))
        self.home_pose = self.mj.tcp_pose()
        self.arm_geoms = {
            i for i in range(model.ngeom) if model.geom(i).group[0] == 1
            and model.geom(i).name != "g_base_geom"
        }

    def sample_task(self, previous=None):
        picks = [name for name in OBJECTS if previous is None or name != previous.pick]
        if self.course == "grasp":
            return Task(str(self.np_random.choice(picks)))
        zones_allowed = previous is None or previous.destination != "blue_zone"
        if zones_allowed and self.np_random.random() < 0.7:
            return Task(str(self.np_random.choice(picks)), "blue_zone")
        stacks = [(pick, support) for pick, support in STACK_CASES
                  if pick in picks and (previous is None or support != previous.destination)]
        return Task(*stacks[self.np_random.integers(len(stacks))])

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        options = options or {}
        task = options.get("task")
        if task is None:
            task = self.sample_task(options.get("exclude_task"))
        layout = int(self.np_random.integers(2**63)) if seed is None else seed
        self.scene.object_name = task.pick
        info = self.scene.reset(seed=layout)
        self.initial_z = {name: self.mj.object_position(name)[2] for name in OBJECTS}
        self.static_contacts = self._contact_pairs()
        self.command = self.mj.data.ctrl[self.mj.arm_act_ids].copy()
        self.grip_command = float(self.mj.data.ctrl[self.mj.gripper_act_id])
        self.goal_grip = self.grip_high
        self.elapsed = self.steps = 0
        self.best_aligned_closure = self.unsupported_open_cost = 0.
        self.best_aligned_release = None
        self.aligned_hold_cost = 0.
        self.collision = self.done = False
        self.previous_action = np.zeros(7)
        rng = np.random.default_rng(np.random.SeedSequence([layout, 982]))
        data = self.mj.data
        data.qpos[self.mj.arm_qpos_adr] = np.clip(
            self.mj.get_arm_qpos() + rng.uniform(-0.025, 0.025, 6), self.ik.lower, self.ik.upper)
        data.qvel[self.mj.arm_dof_adr] = rng.uniform(-0.12, 0.12, 6)
        mujoco.mj_forward(self.mj.model, data)
        obs = self.assign_task(task, grasp_pose=self.scene.target_pose)
        start_near = bool(options.get("near_grasp") and self._start_near_grasp(rng))
        if start_near:
            obs = self.observation()
        return obs, {**info, "near_grasp_start": start_near, "observed_positions": {
            name: np.asarray(p).tolist() for name, p in info["observed_positions"].items()},
            "initial_q_rad": self.mj.get_arm_qpos().tolist(),
            "initial_qvel_rad_s": self.mj.get_arm_qvel().tolist()}

    def _start_near_grasp(self, rng):
        grasp, q = self.grasp_goals[Phase.PICK]
        above = grasp.copy()
        above[2, 3] += rng.uniform(0.018, 0.032)
        initial_q, ok, _ = self.waypoint_ik.solve(above, q_seed=q)
        if not ok:
            return False
        data = self.mj.data
        data.qpos[self.mj.arm_qpos_adr] = initial_q
        data.qvel[self.mj.arm_dof_adr] = rng.uniform(-0.06, 0.06, 6)
        self.command = initial_q.copy()
        self.mj.set_arm_target(initial_q)
        mujoco.mj_forward(self.mj.model, data)
        self._set_goal(Phase.PICK, grasp, q)
        return True

    def _set_goal(self, phase, pose, q):
        self.phase = phase
        self.phase_started = self.elapsed
        self.goal_pose, self.goal_q = pose.copy(), q.copy()
        self.stable = self.contact_loss = self.support_loss = 0

    def assign_task(self, task, *, support_estimate=None, grasp_pose=None):
        if self.elapsed or self.done:
            raise RuntimeError("Assign the task before executing an action")
        grasp = self.scene.target(task.pick).T_wt if grasp_pose is None else grasp_pose
        goals = self._solve_goals(grasp)
        if goals is None:
            raise ValueError(f"No valid grasp target for {task.pick}")
        self.task = task
        self.object_name = task.pick
        self.target_geom = self.object_geoms[task.pick]
        self.support_geom = self.object_geoms[task.destination] if task.kind == "stack" else self.table_geom
        self.initial_support = self.mj.body_pose(task.destination) if task.kind == "stack" else None
        self.estimated_support = support_estimate
        self.lift_earned = self.placement_earned = False
        # Only endpoint poses are exposed. The policy selects motion, grasp and release.
        self.grasp_goals = goals
        self._set_goal(Phase.APPROACH, *self.grasp_goals[Phase.APPROACH])
        return self.observation()

    def bilateral_contact(self):
        neighbors = {b if a == self.target_geom else a
                     for a, b in self._contact_pairs() if self.target_geom in (a, b)}
        return bool(neighbors & self.left_fingers and neighbors & self.right_fingers)

    def _solve_goals(self, grasp):
        pregrasp, lift = grasp.copy(), grasp.copy()
        pregrasp[2, 3] += self.scene.pregrasp_height
        lift[2, 3] += self.scene.lift_height
        self.waypoint_ik.data.qpos[:] = self.mj.data.qpos
        q_pre, ok_pre, _ = self.waypoint_ik.solve(pregrasp, q_seed=self.command)
        q_grasp, ok_grasp, _ = self.waypoint_ik.solve(grasp, q_seed=q_pre)
        q_lift, ok_lift, _ = self.waypoint_ik.solve(lift, q_seed=q_grasp)
        if ok_pre and ok_grasp and ok_lift:
            return {
                Phase.APPROACH: (pregrasp, q_pre),
                Phase.PICK: (grasp, q_grasp),
                Phase.LIFT: (lift, q_lift),
            }

    def _errors(self):
        pose = self.mj.tcp_pose()
        pos = np.linalg.norm(self.goal_pose[:3, 3] - pose[:3, 3])
        angle = np.linalg.norm(rotmat_to_rotvec(self.goal_pose[:3, :3] @ pose[:3, :3].T))
        return float(pos), float(angle)

    def _has_collision(self):
        # 叠放收尾时手指会擦到支撑方块，这属于正常放置动作而不是碰撞。
        stacking = self.task.kind == "stack" and self.phase in (Phase.PLACE, Phase.RETREAT)
        for pair in self._contact_pairs():
            a, b = pair
            if self.arm_geoms.intersection(pair) and any(
                self.mj.model.geom_bodyid[i] == self.mj.model.geom_bodyid[self.table_geom] for i in pair
            ):
                return True
            if pair in self.static_contacts or not self.arm_geoms.intersection(pair):
                continue
            if (a == self.target_geom and b in self.fingers) or (b == self.target_geom and a in self.fingers):
                continue
            if stacking and ((a == self.support_geom and b in self.fingers)
                             or (b == self.support_geom and a in self.fingers)):
                continue
            return True
        return False

    def _object_velocity(self, name):
        return self.mj.data.joint(f"{name}_free").qvel.copy()

    def _support_frame(self):
        if self.task.kind == "stack":
            pose = self.mj.body_pose(self.task.destination)
            size = self.mj.model.geom_size[self.support_geom]
            return pose[:3, :3], pose[:3, 3] + pose[:3, 2] * size[2], size[:2] + 0.003
        center = self.mj.data.geom_xpos[self.zone.id].copy()
        center[2] = self.scene.table_z
        return np.eye(3), center, self.zone.size[:2]

    def _support_geometry(self):
        frame, top, half = self._support_frame()
        pose = self.mj.body_pose(self.object_name)
        size = self.mj.model.geom_size[self.target_geom]
        center = frame.T @ (pose[:3, 3] - top)
        extent = np.repeat(size[0], 3) if self.object_name == "apple" else np.abs(frame.T @ pose[:3, :3]) @ size
        margin = float(np.min(half - np.abs(center[:2]) - extent[:2]))
        gap = float(center[2] - extent[2])
        return margin, gap

    def _place_goal(self):
        frame, top, _ = self._support_frame()
        if self.estimated_support is not None:
            frame, top = self.estimated_support
        tcp = self.mj.tcp_pose()
        held = self.mj.body_pose(self.object_name)
        tcp_in_object = np.linalg.solve(held, tcp)
        height = self.mj.model.geom_size[self.target_geom][0 if self.object_name == "apple" else 2]
        self.scratch.qpos[:] = self.mj.data.qpos
        base_yaw = np.arctan2(held[1, 0], held[0, 0]) if self.task.kind == "zone" else 0.
        candidates = []
        for yaw in (0, 90, -90, 180):
            goal = np.eye(4)
            goal[:3, :3] = (held[:3, :3] if self.object_name == "apple" else
                             frame @ rotvec_to_rotmat(np.array([0., 0., base_yaw + np.deg2rad(yaw)])))
            goal[:3, 3] = top + frame[:, 2] * (height + RELEASE_GAP)
            goal = goal @ tcp_in_object
            angle = np.linalg.norm(rotmat_to_rotvec(goal[:3, :3] @ tcp[:3, :3].T))
            candidates.append((angle, goal))
        if self.task.kind == "zone":
            candidates.sort(key=lambda candidate: candidate[0])
        for _, goal in candidates:
            q, ok, _ = self.waypoint_ik.solve(goal, q_seed=self.command)
            if not ok:
                continue
            above = goal.copy()
            above[2, 3] += 0.045
            above_q, above_ok, _ = self.waypoint_ik.solve(above, q_seed=q)
            if above_ok:
                self.placement_goal = goal, q
                self.retreat_goal = above, above_q
                self._set_goal(Phase.ABOVE_SUPPORT, above, above_q)
                return True
        return False

    def _lift_height(self):
        return float(self.mj.object_position(self.object_name)[2] - self.initial_z[self.object_name])

    def tracking_target(self):
        if self.phase not in (Phase.PICK, Phase.LIFT, Phase.PLACE, Phase.RETREAT):
            return self.goal_pose, self.goal_q
        # Position-only reference for the final vertical approach. This never actuates
        # the robot and leaves all seven motor commands with the learned policy.
        pos = self.mj.tcp_pose()[:3, 3]
        pose = self.goal_pose.copy()
        delta = pose[:3, 3] - pos
        distance = np.linalg.norm(delta)
        if distance <= 0.005:
            return pose, self.goal_q
        pose[:3, 3] = pos + 0.005 * delta / distance
        self.scratch.qpos[:] = self.mj.data.qpos
        iterations = 24 if self.task.kind == "zone" and self.phase in (Phase.PLACE, Phase.RETREAT) else None
        q, ok, _ = self.waypoint_ik.solve(pose, q_seed=self.command, max_iter=iterations)
        return (pose, q) if ok else (self.goal_pose, self.goal_q)

    def _desired_grip(self):
        """给策略的夹爪目标开度：靠近抓取位姿闭合，搬运保持闭合，放置阶段张开。"""
        if self.phase in (Phase.LIFT, Phase.HELD_RETURN, Phase.ABOVE_SUPPORT):
            return self.grip_low
        if self.phase in (Phase.PLACE, Phase.RETREAT, Phase.EMPTY_RETURN):
            return self.grip_high
        distance = np.linalg.norm(self.grasp_goals[Phase.PICK][0][:3, 3] - self.mj.tcp_pose()[:3, 3])
        return self.grip_low if distance < self.grip_close_distance else self.grip_high

    def observation(self):
        self.goal_grip = self._desired_grip()
        place = self.phase in (Phase.ABOVE_SUPPORT, Phase.PLACE, Phase.RETREAT, Phase.EMPTY_RETURN)
        object_position = self.mj.object_position(self.object_name)
        support_feedback = place
        if support_feedback:
            _, top, _ = self._support_frame()
            relative = (top - object_position) / 0.15
            margin, gap = self._support_geometry()
            support = self.support_geom in object_contacts(self.mj, self.target_geom)
        else:
            relative = (object_position - self.mj.tcp_pose()[:3, 3]) / 0.15
            margin, gap, support = 0., 0., False
        target_pose, target_q = self.tracking_target()
        return np.concatenate((
            ReachPoseEnv.observation(self, goal_pose=target_pose, goal_q=target_q),
            [not place, place], relative, self._object_velocity(self.object_name),
            [self.bilateral_contact(), self._lift_height() / 0.05, gap / 0.1, margin / 0.1,
             support, 1 - self.elapsed / HORIZON],
        )).astype(np.float32)

    def _progress(self, phase):
        pos, angle = self._errors()
        pose_progress = 1 - np.clip(0.75 * pos / 0.14 + 0.25 * angle / 1.2, 0, 1)
        if phase == Phase.LIFT:
            return float(0.5 * pose_progress + 0.5 * np.clip(self._lift_height() / LIFT_HEIGHT, 0, 1))
        if phase == Phase.PLACE:
            margin, gap = self._support_geometry()
            return float(1 - np.clip((max(0., -margin) + abs(gap)) / 0.10, 0, 1))
        return float(pose_progress)

    def _aligned_closing_progress(self):
        pos, angle = self._errors()
        aligned = float(np.clip(1. - pos / 0.018 - angle / 0.28, 0., 1.))
        closure = float(np.clip((self.grip_high - self.mj.get_gripper_qpos()) /
                                (self.grip_high - self.grip_low), 0., 1.))
        progress = max(0., aligned * closure - self.best_aligned_closure)
        self.best_aligned_closure += progress
        return self.reward_config["aligned_closing_scale"] * progress

    def _aligned_release_progress(self):
        margin, gap = self._support_geometry()
        if margin < PLACEMENT_MARGIN or not -0.003 <= gap <= 0.012:
            return 0.
        opening = float(np.clip((self.mj.get_gripper_qpos() - self.grip_low) /
                                (self.grip_high - self.grip_low), 0., 1.))
        if self.best_aligned_release is None:
            self.best_aligned_release = opening
        progress = max(0., opening - self.best_aligned_release)
        self.best_aligned_release += progress
        return self.reward_config["aligned_release_scale"] * progress

    def _opening_cost(self, phase, action):
        if phase not in (Phase.ABOVE_SUPPORT, Phase.PLACE):
            return 0.
        margin, gap = self._support_geometry()
        if phase == Phase.PLACE and margin >= PLACEMENT_MARGIN and -0.003 <= gap <= 0.012:
            return 0.
        remaining = self.reward_config["unsupported_open_cost_cap"] - self.unsupported_open_cost
        cost = min(remaining, self.reward_config["unsupported_open_cost"] * max(0., action[-1]))
        self.unsupported_open_cost += cost
        return -cost

    def _late_hold_cost(self, phase, action):
        if phase != Phase.PLACE:
            return 0.
        margin, gap = self._support_geometry()
        vel = self._object_velocity(self.object_name)
        if margin < PLACEMENT_MARGIN or not -0.003 <= gap <= 0.010 or np.linalg.norm(vel[:3]) > 0.04:
            return 0.
        remaining = max(0., self.reward_config["aligned_hold_cost_cap"] - self.aligned_hold_cost)
        cost = min(remaining, self.reward_config["aligned_hold_cost"] * max(0., -action[-1]))
        self.aligned_hold_cost += cost
        return -cost

    def _supported(self, contacts):
        # 夹爪接触不算额外支撑：松爪瞬间手指仍会碰到方块。
        margin, gap = self._support_geometry()
        return margin >= PLACEMENT_MARGIN and abs(gap) < 0.005 and contacts - self.fingers == {self.support_geom}

    def _at_home(self):
        return (np.max(np.abs(self.mj.get_arm_qpos() - self.home_q)) < HOME_TOL_RAD
                and np.max(np.abs(self.mj.get_arm_qvel())) < HOME_SPEED_RAD_S)

    def _support_displaced(self):
        if self.task.kind != "stack":
            return False
        pose = self.mj.body_pose(self.task.destination)
        return bool(pose[2, 2] < 0.95 or np.linalg.norm(pose[:3, 3] - self.initial_support[:3, 3]) > 0.01)

    def _advance(self, contact):
        rw = self.reward_config
        if self.collision:
            return False, "collision", 0.
        if any(self.mj.object_position(name)[2] - z > LIFT_HEIGHT
               for name, z in self.initial_z.items() if name != self.object_name):
            return False, "wrong_object", 0.
        if self._support_displaced():
            return False, "support_displaced", 0.
        if self.phase == Phase.APPROACH:
            distance, angle = self._errors()
            if distance < 0.005 and angle < 0.09:
                self._set_goal(Phase.PICK, *self.grasp_goals[Phase.PICK])
            elif self.elapsed >= GRASP_DEADLINE:
                return False, "approach_timeout", 0.
        elif self.phase == Phase.PICK:
            self.stable = self.stable + 1 if contact else 0
            if self.stable >= 2:
                self._set_goal(Phase.LIFT, *self.grasp_goals[Phase.LIFT])
                return False, "", rw["bilateral_grasp_bonus"]
            elif self.elapsed >= GRASP_DEADLINE:
                return False, "grasp_timeout", 0.
        elif self.phase == Phase.LIFT:
            if self.contact_loss >= CONTACT_GRACE:
                return False, "grasp_failed", 0.
            self.stable = self.stable + 1 if contact and self._lift_height() >= LIFT_HEIGHT else 0
            if self.stable >= HOLD_STEPS:
                self.lift_earned = True
                self._set_goal(Phase.HELD_RETURN, self.home_pose, self.home_q)
                return False, "", rw["stable_lift_bonus"]
            if self.elapsed >= GRASP_DEADLINE:
                return False, "lift_timeout", 0.
        elif self.phase == Phase.HELD_RETURN:
            if self.contact_loss >= CONTACT_GRACE or self._lift_height() < 0.012:
                return False, "dropped_in_transport", 0.
            self.stable = self.stable + 1 if contact and self._at_home() else 0
            if self.stable >= HOME_HOLD_STEPS:
                if self.task.kind == "grasp":
                    return True, "", 0.
                if not self._place_goal():
                    return False, "unreachable_placement", 0.
        elif self.phase == Phase.ABOVE_SUPPORT:
            if self.contact_loss >= CONTACT_GRACE or self._lift_height() < 0.012:
                return False, "dropped_in_transport", 0.
            distance, angle = self._errors()
            if distance < 0.007 and angle < 0.10:
                self._set_goal(Phase.PLACE, *self.placement_goal)
        elif self.phase == Phase.PLACE:
            contacts = object_contacts(self.mj, self.target_geom)
            supported = self._supported(contacts)
            velocity = self._object_velocity(self.object_name)
            # 松爪后手指不再接触方块，给一段时间让方块落到支撑面上；只有落空才算失败。
            if self.contact_loss >= RELEASE_GRACE and not supported:
                return False, "dropped_before_placement", 0.
            settled = (supported and self.mj.get_gripper_qpos() > 0.07
                       and np.linalg.norm(velocity[:3]) < 0.012 and np.linalg.norm(velocity[3:]) < 0.5)
            self.stable = self.stable + 1 if settled else 0
            if self.stable >= SUPPORT_STEPS:
                self.placement_earned = True
                self._set_goal(Phase.RETREAT, *self.retreat_goal)
                return False, "", rw["stable_placement_bonus"]
        else:
            contacts = object_contacts(self.mj, self.target_geom)
            supported = self._supported(contacts)
            margin, _ = self._support_geometry()
            # 退让时手指可能轻推方块，允许毫米级偏移并在连续超限后才判失败。
            self.support_loss = 0 if supported and margin >= PLACEMENT_MARGIN else self.support_loss + 1
            if self.support_loss >= RELEASE_GRACE:
                return False, "dropped_after_placement", 0.
            if self.phase == Phase.RETREAT:
                distance, angle = self._errors()
                if supported and distance < 0.007 and angle < 0.10:
                    self._set_goal(Phase.EMPTY_RETURN, self.home_pose, self.home_q)
                return False, "", 0.
            at_home = supported and self._at_home() and self.mj.get_gripper_qpos() > 0.07
            self.stable = self.stable + 1 if at_home else 0
            if self.stable >= HOME_HOLD_STEPS:
                return True, "", 0.
        return False, "", 0.

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before stepping a finished episode")
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected seven finite controls")
        action = np.clip(action, -1, 1)
        phase = self.phase
        prior = self._progress(phase)
        executed = action.copy()
        executed[-1] = np.clip(self._normalize_grip(self.grip_command + GRIP_INCREMENT * action[-1]), -1, 1)
        self._apply_action(executed)
        self.elapsed += 1
        contact = self.bilateral_contact()
        self.contact_loss = 0 if contact else self.contact_loss + 1
        after = self._progress(phase)  # Compare against the old goal before any stage change.
        closing = self._aligned_closing_progress() if phase == Phase.PICK and not self.collision else 0.
        release = self._aligned_release_progress() if phase == Phase.PLACE and not self.collision else 0.
        opening_cost = self._opening_cost(phase, action)
        hold_cost = self._late_hold_cost(phase, action)
        phase_start = self.phase_started
        success, failure, milestone = self._advance(contact)
        deadline = PLACEMENT_DEADLINES.get(phase.value)
        if not (success or failure) and phase == self.phase and deadline and self.elapsed - phase_start >= deadline:
            failure = f"{phase.value}_timeout"
        if self.elapsed >= HORIZON and not (success or failure):
            failure = "timeout"
        self.done = bool(success or failure)
        rw = self.reward_config
        event = 0.
        if success:
            event = rw["grasp_home_success" if self.task.kind == "grasp" else "place_home_success"]
        elif failure:
            event = -rw["collision_penalty" if failure == "collision"
                        else "timeout_penalty" if "timeout" in failure else "failure_penalty"]
        placing_task = self.task.destination is not None
        gamma = rw.get("placement_gamma", GAMMA) if placing_task else GAMMA
        step_cost = rw.get("placement_step_penalty", rw["step_penalty"]) if placing_task else rw["step_penalty"]
        terms = {
            "outcome": event, "milestone": milestone, "aligned_closing": closing, "aligned_release": release,
            "unsupported_opening": opening_cost, "late_hold": hold_cost,
            "progress": rw["progress_scale"] * (gamma * (0. if self.done else after) - prior),
            "time": -step_cost,
            "smoothness": -rw["smoothness_penalty"] * float(np.mean((action - self.previous_action)**2)),
        }
        self.previous_action = action
        return self.observation(), sum(terms.values()), self.done, False, {
            "success": success, "failure": failure, "stage": phase.value,
            "next_stage": self.phase.value, "task": self.task.kind, "object": self.object_name,
            "destination": self.task.destination, "lifted": self.lift_earned, "placed": self.placement_earned,
            "final_home": success and self.phase == Phase.EMPTY_RETURN, "reward_terms": terms,
        }
