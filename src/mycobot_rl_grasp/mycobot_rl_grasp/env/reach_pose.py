"""Free-space, 20 Hz pose and gripper-aperture benchmark."""

from __future__ import annotations

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..control.ik import ArmIK, rotmat_to_rotvec, rotvec_to_rotmat
from .mujoco_env import MujocoGraspEnv


DT = 0.05
ARM_SCALE = 0.10
GRIP_RATE = 0.05
POSE_TOL_M = 0.005
ROT_TOL_RAD = 0.08
GRIP_TOL_RAD = 0.018
STABLE_STEPS = 5
HORIZON = 100
OBS_FIELDS = {
    "joint_position_over_3": 6, "joint_velocity_over_2": 6, "joint_command_over_3": 6,
    "joint_command_error_over_0_10": 6, "tcp_position_error_over_0_1": 3,
    "tcp_rotation_error_over_0_5": 3, "tcp_linear_velocity_over_0_3": 3,
    "tcp_angular_velocity": 3, "gripper_position_normalized": 1,
    "gripper_goal_normalized": 1, "gripper_command_normalized": 1,
}
GRIP_GOAL = slice(37, 38)

def create_empty_scene(source: Path, output: Path) -> None:
    tree = ET.parse(source)
    world = tree.getroot().find("worldbody")
    for body in list(world.findall("body")):
        if body.find("freejoint") is not None:
            world.remove(body)
    compiler = tree.getroot().find("compiler")
    meshes = source.parent / compiler.get("meshdir", ".")
    compiler.set("meshdir", os.path.relpath(meshes, output.parent))
    tree.write(output, encoding="unicode")


class ReachPoseEnv:
    """Receive a Cartesian goal, solve one IK target, then execute seven learned controls."""

    def __init__(self, cfg, model_path=None, *, simulation=None):
        self.cfg = cfg
        self.mj = simulation if simulation is not None else MujocoGraspEnv(cfg, model_path=model_path)
        if simulation is None and self.mj.object_names():
            raise ValueError("Free-space reaching requires a model without movable objects")
        self.ik = ArmIK(self.mj, cfg)
        self.physics_steps = round(DT / self.mj.model.opt.timestep)
        if not np.isclose(DT, self.physics_steps * self.mj.model.opt.timestep):
            raise ValueError("Physics timestep does not divide the 20 Hz control period")
        self.home_q = np.array(cfg["robot"]["home_qpos"], dtype=float)
        self.home_rotation = self.mj.tcp_pose()[:3, :3]
        low, high = (float(cfg["robot"][key]) for key in ("gripper_close", "gripper_open"))
        self.grip_low, self.grip_high = low, high
        self.grip_center, self.grip_span = (high + low) / 2, (high - low) / 2
        grip_joint = int(self.mj.model.actuator(self.mj.gripper_act_id).trnid[0])
        self.grip_dof = int(self.mj.model.jnt_dofadr[grip_joint])
        self.static_contacts = self._contact_pairs()

    def _contact_pairs(self):
        return {tuple(sorted((c.geom1, c.geom2))) for c in self.mj.data.contact if c.dist < 0}

    def _has_collision(self):
        return bool(self._contact_pairs() - self.static_contacts)

    def _normalize_grip(self, angle):
        return (angle - self.grip_center) / self.grip_span

    def sample_goal(self, rng):
        target = np.eye(4)
        target[:3, 3] = rng.uniform([0.145, -0.080, 0.830], [0.215, 0.080, 0.875])
        rotvec = rng.uniform([-0.12, -0.12, -0.5], [0.12, 0.12, 0.5])
        target[:3, :3] = rotvec_to_rotmat(rotvec) @ self.home_rotation
        grip = float(rng.uniform(-0.27, 0.09))
        start_q = self.home_q + rng.uniform(-0.05, 0.05, size=6)
        return target, grip, start_q

    def reset(self, goal_pose, goal_grip, start_q):
        self.mj.reset(qpos=start_q, settle_steps=100)
        self.goal_pose = goal_pose.copy()
        self.goal_grip = float(goal_grip)
        self.goal_q, reachable, _ = self.ik.solve(self.goal_pose)
        self.command = self.mj.data.ctrl[self.mj.arm_act_ids].copy()
        self.grip_command = float(self.mj.data.ctrl[self.mj.gripper_act_id])
        self.stable = self.steps = 0
        self.collision = bool(self._contact_pairs() - self.static_contacts)
        return self.observation(), reachable and not self.collision

    def _velocity(self):
        speed = np.zeros(6)
        mujoco.mj_objectVelocity(self.mj.model, self.mj.data, mujoco.mjtObj.mjOBJ_SITE,
                                 self.mj.tcp_site_id, speed, 0)
        return speed

    def observation(self, *, goal_pose=None, goal_q=None):
        goal_pose = self.goal_pose if goal_pose is None else goal_pose
        goal_q = self.goal_q if goal_q is None else goal_q
        tcp = self.mj.tcp_pose()
        speed = self._velocity()
        return np.concatenate((
            self.mj.get_arm_qpos() / 3, self.mj.get_arm_qvel() / 2, self.command / 3,
            (goal_q - self.command) / ARM_SCALE,
            (goal_pose[:3, 3] - tcp[:3, 3]) / 0.1,
            rotmat_to_rotvec(goal_pose[:3, :3] @ tcp[:3, :3].T) / 0.5,
            speed[3:] / 0.3, speed[:3],
            [self._normalize_grip(v) for v in (
                self.mj.get_gripper_qpos(), self.goal_grip, self.grip_command,
            )],
        )).astype(np.float32)

    def expert(self):
        arm = np.clip((self.goal_q - self.command) / ARM_SCALE, -0.8, 0.8)
        # Small free-space equilibrium offset of this MuJoCo gripper.
        grip = np.clip(self._normalize_grip(self.goal_grip + 0.006), -1.0, 1.0)
        return np.append(arm, grip).astype(np.float32)

    def _apply_action(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected six joint increments and one finite gripper setpoint")
        action = np.clip(action, -1.0, 1.0)
        old_q, old_grip = self.command.copy(), self.grip_command
        q = self.mj.get_arm_qpos()
        self.command = np.clip(old_q + ARM_SCALE * action[:6], q - 0.15, q + 0.15)
        self.command = np.clip(self.command, self.ik.lower, self.ik.upper)
        grip_target = self.grip_center + self.grip_span * action[6]
        self.grip_command += float(np.clip(grip_target - old_grip, -GRIP_RATE, GRIP_RATE))
        self._execute_segment(old_q, old_grip)
        mujoco.mj_forward(self.mj.model, self.mj.data)
        self.steps += 1

    def _execute_segment(self, old_q, old_grip):
        for step in range(1, self.physics_steps + 1):
            ratio = step / self.physics_steps
            self.mj.set_arm_target(old_q + ratio * (self.command - old_q))
            self.mj.set_gripper_target(old_grip + ratio * (self.grip_command - old_grip))
            self.mj.step()
            if self._has_collision():
                self.collision = True
                break

    def step(self, action):
        self._apply_action(action)
        tcp = self.mj.tcp_pose()
        pos = float(np.linalg.norm(tcp[:3, 3] - self.goal_pose[:3, 3]))
        rot = float(np.linalg.norm(rotmat_to_rotvec(self.goal_pose[:3, :3] @ tcp[:3, :3].T)))
        grip = abs(self.mj.get_gripper_qpos() - self.goal_grip)
        speed = self._velocity()
        settled = (np.linalg.norm(speed[3:]) < 0.015 and np.linalg.norm(speed[:3]) < 0.2
                   and abs(self.mj.data.qvel[self.grip_dof]) < 0.10)
        reached = pos < POSE_TOL_M and rot < ROT_TOL_RAD and grip < GRIP_TOL_RAD
        self.stable = self.stable + 1 if reached and settled else 0
        success = self.stable >= STABLE_STEPS and not self.collision
        return self.observation(), success or self.collision or self.steps >= HORIZON, {
            "success": success, "collision": self.collision,
            "position_error_m": pos, "rotation_error_rad": rot, "gripper_error_rad": grip,
            "stable_steps": self.stable, "steps": self.steps,
        }

