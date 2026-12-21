"""Calculate top-down TCP targets from the simulated object poses."""

from dataclasses import dataclass

import numpy as np

CUBES = ("cube_red", "cube_green", "cube_blue")
OBJECTS = (*CUBES, "apple")


@dataclass
class TargetPose:
    T_wt: np.ndarray
    width: float
    source: str


def top_down_pose(center_world: np.ndarray, closing_axis_xy: np.ndarray) -> np.ndarray:
    """构造 TCP 位姿：+Z 竖直向下接近，+Y 沿夹爪闭合方向。"""
    z_axis = np.array([0.0, 0.0, -1.0])
    y_axis = np.array([closing_axis_xy[0], closing_axis_xy[1], 0.0])
    y_norm = np.linalg.norm(y_axis)
    if y_norm < 1e-8:
        y_axis = np.array([1.0, 0.0, 0.0])
    else:
        y_axis = y_axis / y_norm
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x_axis, y_axis, z_axis])
    T[:3, 3] = center_world
    return T


def object_grasp_pose(simulation, object_name, z_offset):
    pose = simulation.body_pose(object_name)
    center = pose[:3, 3] + [0.0, 0.0, z_offset]
    axis = np.array([0.0, 1.0])
    if object_name in CUBES:
        planar = pose[:2, :2]
        axis = planar[:, np.argmax(np.abs(planar[1]))]
        axis = axis if axis[1] >= 0 else -axis
    target = top_down_pose(center, axis)
    return TargetPose(target, 0.036 if object_name == "apple" else 0.03, "sim_object_faces")
