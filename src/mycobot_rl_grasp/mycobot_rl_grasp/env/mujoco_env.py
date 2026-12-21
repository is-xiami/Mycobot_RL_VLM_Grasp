"""MuJoCo 环境封装：加载模型、步进、渲染 RGB-D、关节与物体状态读写。

约定：
    * 世界坐标系 z 轴朝上，桌面在 z=0.75；
    * 相机固定安装在场景中（external_cam），外参由 data.cam_xpos / cam_xmat 实时给出；
    * 深度图统一转成米制，点云使用 OpenCV 相机约定（x 右、y 下、z 前）。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import mujoco

ARM_JOINTS = [
    "joint2_to_joint1",
    "joint3_to_joint2",
    "joint4_to_joint3",
    "joint5_to_joint4",
    "joint6_to_joint5",
    "joint6output_to_joint6",
]
GRIPPER_MASTER = "gripper_controller"
MIMIC_JOINTS = [
    "gripper_base_to_gripper_left2",
    "gripper_left3_to_gripper_left1",
    "gripper_base_to_gripper_right3",
    "gripper_base_to_gripper_right2",
    "gripper_right3_to_gripper_right1",
]


class MujocoGraspEnv:
    def __init__(self, cfg: dict, model_path: str | Path | None = None):
        self.cfg = cfg
        scene_cfg = cfg["scene"]
        model_file = Path(model_path) if model_path else self._resolve(scene_cfg["model_path"])
        self.model = mujoco.MjModel.from_xml_path(str(model_file))
        self.data = mujoco.MjData(self.model)

        self.width = int(scene_cfg["image_width"])
        self.height = int(scene_cfg["image_height"])
        self.camera_name = scene_cfg["camera"]

        self.arm_qpos_adr = np.array(
            [self.model.joint(n).qposadr[0] for n in ARM_JOINTS], dtype=int
        )
        self.arm_dof_adr = np.array(
            [self.model.joint(n).dofadr[0] for n in ARM_JOINTS], dtype=int
        )
        self.arm_act_ids = np.array(
            [self.model.actuator(f"act_{n}").id for n in ARM_JOINTS], dtype=int
        )
        self.gripper_qpos_adr = int(self.model.joint(GRIPPER_MASTER).qposadr[0])
        self.gripper_act_id = self.model.actuator("act_gripper").id
        self.mimic_qpos_adr = [int(self.model.joint(n).qposadr[0]) for n in MIMIC_JOINTS]

        self.tcp_site_id = self.model.site(cfg["robot"]["tcp_site"]).id
        self.camera_id = self.model.camera(self.camera_name).id

        # 近裁剪：手腕相机装在夹爪上方，需要裁掉自身几何，否则画面被夹爪挡住
        znear_m = float(scene_cfg.get("camera_znear_m", 0.0) or 0.0)
        if znear_m > 0:
            self.model.vis.map.znear = znear_m / float(self.model.stat.extent)

        self.reset()

    # ------------------------------------------------------------ 基础工具

    @staticmethod
    def _resolve(path: str | Path) -> Path:
        p = Path(path)
        if p.is_absolute():
            return p
        pkg_root = Path(__file__).resolve().parents[2]
        return pkg_root / p

    def reset(self, qpos: np.ndarray | None = None, settle_steps: int = 600) -> None:
        """复位到待机位姿并稳定若干仿真步。

        RL 训练里每次 episode 都要 reset，600 步太贵，调用方可传更小的 settle_steps。
        """
        mujoco.mj_resetData(self.model, self.data)
        home = np.array(qpos if qpos is not None else self.cfg["robot"]["home_qpos"], dtype=float)
        self.data.qpos[self.arm_qpos_adr] = home
        self.data.qpos[self.gripper_qpos_adr] = self.cfg["robot"]["gripper_open"]
        for adr, joint, mult in zip(
            self.mimic_qpos_adr, MIMIC_JOINTS, [1.0, -1.0, -1.0, -1.0, 1.0]
        ):
            self.data.qpos[adr] = mult * self.cfg["robot"]["gripper_open"]
        mujoco.mj_forward(self.model, self.data)
        self.set_arm_target(home)
        self.set_gripper_target(self.cfg["robot"]["gripper_open"])
        if settle_steps > 0:
            self.step(settle_steps)

    def step(self, n: int = 1) -> None:
        for _ in range(int(n)):
            mujoco.mj_step(self.model, self.data)

    # ------------------------------------------------------------ 控制接口

    def set_arm_target(self, q: np.ndarray) -> None:
        self.data.ctrl[self.arm_act_ids] = q

    def set_gripper_target(self, value: float) -> None:
        self.data.ctrl[self.gripper_act_id] = float(
            np.clip(value, -0.45, 0.15)
        )

    def get_arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_adr].copy()

    def get_arm_qvel(self) -> np.ndarray:
        return self.data.qvel[self.arm_dof_adr].copy()

    def get_gripper_qpos(self) -> float:
        return float(self.data.qpos[self.gripper_qpos_adr])

    # ------------------------------------------------------------ 位姿查询

    def tcp_pose(self) -> np.ndarray:
        """返回 TCP site 的世界位姿 4x4（+Z 为夹爪接近方向）。"""
        T = np.eye(4)
        T[:3, :3] = self.data.site_xmat[self.tcp_site_id].reshape(3, 3)
        T[:3, 3] = self.data.site_xpos[self.tcp_site_id]
        return T

    def body_pose(self, name: str) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.data.body(name).xmat.reshape(3, 3)
        T[:3, 3] = self.data.body(name).xpos
        return T

    def object_position(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    # ------------------------------------------------------------ 相机与点云

    def _camera_id(self, camera: str | None) -> int:
        return self.camera_id if camera is None else self.model.camera(camera).id

    def camera_intrinsics(self, camera: str | None = None) -> dict:
        cam_id = self._camera_id(camera)
        fovy = float(self.model.cam_fovy[cam_id]) * math.pi / 180.0
        fy = (self.height / 2.0) / math.tan(fovy / 2.0)
        return {
            "fx": fy,
            "fy": fy,
            "cx": self.width / 2.0,
            "cy": self.height / 2.0,
            "width": self.width,
            "height": self.height,
        }

    def camera_pose(self, camera: str | None = None) -> np.ndarray:
        """返回 T_wc：相机(OpenCV 约定，x 右 y 下 z 前) -> 世界。"""
        cam_id = self._camera_id(camera)
        T = np.eye(4)
        R_mj = self.data.cam_xmat[cam_id].reshape(3, 3)
        # MuJoCo 相机是 OpenGL 约定（x 右, y 上, -z 前），绕 x 轴翻 180° 转到 OpenCV 约定
        T[:3, :3] = R_mj @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = self.data.cam_xpos[cam_id]
        return T

    # ------------------------------------------------------------ 物体操作

    def set_object_pose(self, name: str, xyz, yaw: float = 0.0) -> None:
        jid = self.model.body(name).jntadr[0]
        if jid < 0 or self.model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"{name} 不是自由物体，无法设置位姿")
        adr = self.model.jnt_qposadr[jid]
        quat = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        self.data.qpos[adr : adr + 3] = np.asarray(xyz, dtype=float)
        self.data.qpos[adr + 3 : adr + 7] = quat
        self.data.qvel[self.model.jnt_dofadr[jid] : self.model.jnt_dofadr[jid] + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def object_names(self) -> list[str]:
        """所有可抓取的自由物体（方块、苹果……），按 MuJoCo body 顺序。"""
        names = []
        for i in range(self.model.nbody):
            body = self.model.body(i)
            if body.jntnum[0] == 0:
                continue
            jid = int(body.jntadr[0])
            if self.model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                names.append(body.name)
        return names
