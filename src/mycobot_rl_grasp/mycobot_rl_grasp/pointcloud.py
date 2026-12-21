"""Back-project RGB-D pixels into the simulator world frame."""

import numpy as np


def backproject(
    depth: np.ndarray, mask: np.ndarray, K: dict, T_wc: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """把掩码内的深度像素反投影成世界系点云。

    参数
        depth: (H,W) 米制深度
        mask:  (H,W) 布尔/0-1 掩码
        K:     相机内参 dict（fx, fy, cx, cy）
        T_wc:  相机 -> 世界 的 4x4 变换

    返回
        points: (N,3) 世界系点
        pixels: (N,2) 对应的 (u,v) 像素坐标
    """
    vs, us = np.nonzero(mask)
    d = depth[vs, us].astype(np.float64)
    valid = np.isfinite(d) & (d > 0.0)
    us, vs, d = us[valid], vs[valid], d[valid]

    x = (us - K["cx"]) * d / K["fx"]
    y = (vs - K["cy"]) * d / K["fy"]
    pts_cam = np.stack([x, y, d], axis=-1)
    pts_world = pts_cam @ T_wc[:3, :3].T + T_wc[:3, 3]
    return pts_world, np.stack([us, vs], axis=-1)
