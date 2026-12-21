"""Sample and settle reachable object layouts in MuJoCo."""

from gymnasium.utils import seeding
import numpy as np

from ..control.ik import ArmIK
from ..target import object_grasp_pose
from .mujoco_env import MujocoGraspEnv


class SceneReset:
    def __init__(self, cfg):
        self.cfg = cfg
        self.mj = MujocoGraspEnv(cfg)
        self.ik = ArmIK(self.mj, cfg)
        env_cfg = cfg["env"]
        self.reset_settle = int(env_cfg["reset_settle_steps"])
        self.pregrasp_height = float(env_cfg.get("pregrasp_height_m", 0.05))
        self.lift_height = float(env_cfg.get("lift_height_m", 0.045))
        self.table_z = float(self.mj.data.body("table").xpos[2] + 0.01)
        self.object_name = str(cfg["target"]["object"])
        self.z_offset = float(cfg["target"].get("z_offset_m", 0.0))

    def target(self, object_name):
        return object_grasp_pose(self.mj, object_name, self.z_offset)

    def reset(self, *, seed):
        self.np_random, _ = seeding.np_random(seed)
        tries = int(self.cfg["env"].get("reset_reachability_tries", 5))
        rejected = []
        for _ in range(max(tries, 1)):
            self.mj.reset(settle_steps=0)
            sampled_positions = self._randomize_objects()
            if sampled_positions is None:
                rejected.append("layout")
                continue
            self.mj.step(self.reset_settle)
            observed_positions = {
                name: self.mj.object_position(name) for name in self.mj.object_names()
            }
            target = self.target(self.object_name)
            failure = self._unreachable_stage(target.T_wt)
            if failure is None:
                break
            rejected.append(failure)
        else:
            raise RuntimeError(f"{self.object_name} 初始化时找不到可达布局: {rejected}")

        self.target_pose = target.T_wt
        return {
            "target_source": target.source,
            "target_width": target.width,
            "target_pos": target.T_wt[:3, 3].copy(),
            "sampled_positions": sampled_positions,
            "observed_positions": observed_positions,
            "reset_rejections": rejected,
        }

    def _unreachable_stage(self, grasp_pose: np.ndarray) -> str | None:
        q = self.mj.get_arm_qpos()
        for stage, dz in (("pregrasp", self.pregrasp_height), ("grasp", 0.0),
                          ("lift", self.lift_height)):
            pose = grasp_pose.copy()
            pose[2, 3] += dz
            q, ok, _ = self.ik.solve(pose, q_seed=q)
            if not ok:
                return stage
        return None

    def _randomize_objects(self) -> dict | None:
        if "spawn_region_m" in self.cfg["target"]:
            return self._sample_region()
        spec = self.cfg["target"].get("objects", {})
        amp = float(self.cfg["target"].get("randomize_xy_m", 0.0))
        yaw_deg = self.cfg["target"].get("randomize_yaw_deg", 180.0)
        sampled = {}
        yaw_by_name = {}
        model, data = self.mj.model, self.mj.data
        table_id = model.geom("table_top").id
        table_xy = data.geom_xpos[table_id, :2]
        table_half_size = model.geom_size[table_id, :2]
        footprints = []
        for name in self.mj.object_names():
            item = spec.get(name)
            if item is None:
                xy = self.mj.object_position(name)[:2]
                yaw = None
            else:
                xy = np.array(item["xy"]) + self.np_random.uniform(-amp, amp, size=2)
                yaw = (np.deg2rad(self.np_random.uniform(-yaw_deg, yaw_deg))
                       if self.cfg["target"].get("randomize_yaw", True) else 0.0)
            geom = model.geom(f"{name}_geom")
            radius = geom.size[0] if name == "apple" else np.linalg.norm(geom.size[:2])
            if np.any(np.abs(xy - table_xy) + radius > table_half_size):
                return None
            if any(np.linalg.norm(xy - center) < radius + other_radius + 0.01
                   for center, other_radius in footprints):
                return None
            footprints.append((xy, radius))
            if item is not None:
                sampled[name] = (float(xy[0]), float(xy[1]), self.table_z + float(item["half_height"]))
                yaw_by_name[name] = yaw
        for name, pos in sampled.items():
            self.mj.set_object_pose(name, pos, yaw_by_name[name])
        return sampled

    def _sample_region(self) -> dict | None:
        cfg = self.cfg["target"]
        region = cfg["spawn_region_m"]
        bounds = np.array([region["x"], region["y"]], dtype=float)
        clearance = float(cfg.get("spawn_clearance_m", 0.015))
        if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("spawn_region_m 的 x 和 y 均需给出递增的有限边界")
        if not np.isfinite(clearance) or clearance < 0:
            raise ValueError("spawn_clearance_m 必须是有限的非负值")
        names = self.mj.object_names()
        model, data = self.mj.model, self.mj.data
        sizes = [model.geom(f"{name}_geom").size for name in names]
        radii = np.array([size[0] if name == "apple" else np.linalg.norm(size[:2])
                          for name, size in zip(names, sizes)])
        table = model.geom("table_top")
        center = data.geom_xpos[table.id, :2]
        lower = np.maximum(bounds[:, 0], center - table.size[:2] + radii[:, None])
        upper = np.minimum(bounds[:, 1], center + table.size[:2] - radii[:, None])
        if np.any(lower >= upper):
            raise ValueError("生成区域与桌面的交集不足以容纳物体")

        xy = np.empty((len(names), 2))
        for i, radius in enumerate(radii):
            candidates = self.np_random.uniform(lower[i], upper[i], size=(64, 2))
            distances = np.linalg.norm(candidates[:, None, :] - xy[None, :i, :], axis=-1)
            available = candidates[np.all(distances >= radius + radii[:i] + clearance, axis=1)]
            if not len(available):
                return None
            xy[i] = available[0]

        yaw_limit = np.deg2rad(cfg.get("randomize_yaw_deg", 12)) if cfg.get("randomize_yaw", True) else 0.0
        positions = {}
        for name, center, size in zip(names, xy, sizes):
            half_height = size[0] if name == "apple" else size[2]
            pos = (*center.tolist(), self.table_z + float(half_height))
            self.mj.set_object_pose(name, pos, self.np_random.uniform(-yaw_limit, yaw_limit))
            positions[name] = pos
        return positions
