#!/usr/bin/env python3
"""环境自检：观测/动作空间、目标位姿生成、随机策略 rollout 与吞吐。

用法:
    cd src/mycobot_rl_grasp
    MUJOCO_GL=egl python tools/smoke_test.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT))

from mycobot_rl_grasp import load_config  # noqa: E402
from mycobot_rl_grasp.env.curriculum import CurriculumEnv  # noqa: E402


def main() -> int:
    cfg = load_config()
    env = CurriculumEnv(cfg)
    print(f"观测空间: {env.observation_space.shape}  动作空间: {env.action_space.shape}")

    obs, info = env.reset(seed=0)
    print(f"物体: {env.mj.object_names()}   目标: {env.object_name}")
    print(f"复位 obs: dim={obs.shape[0]} dtype={obs.dtype} 有限={np.isfinite(obs).all()}")
    print(f"目标位姿来源: {info['target_source']}  建议开口 {info['target_width'] * 1000:.1f} mm"
          f"  目标 TCP {np.round(info['target_pos'], 4)}")
    dist, angle = env._errors()
    print(f"初始位姿误差: 位置 {dist * 1000:.1f} mm，姿态 {np.degrees(angle):.1f}°")

    rng = np.random.default_rng(0)
    total_steps = 0
    t0 = time.time()
    for ep in range(3):
        obs, info = env.reset(seed=ep)
        done, ret, steps, last = False, 0.0, 0, info
        while not done:
            action = rng.uniform(-1.0, 1.0, size=env.action_space.shape)
            obs, reward, terminated, truncated, last = env.step(action)
            ret += reward
            steps += 1
            total_steps += 1
            done = terminated or truncated
        print(
            f"[rollout {ep + 1}] {steps} 步，累计奖励 {ret:+.2f}，"
            f"抬升={last['lifted']}，成功={last['success']}，"
            f"终止阶段={last['stage']}，失败原因={last['failure']}"
        )

    dt = time.time() - t0
    print(f"\n吞吐: {total_steps} 步 / {dt:.1f} s = {total_steps / dt:.1f} 步/秒")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
