"""Matched motion-only trials with the existing myCobot PPO and MuJoCo servos."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import stable_baselines3 as sb3
import torch

from experiments import write_csv
from mycobot_rl_grasp import ARTIFACTS, load_config
from mycobot_rl_grasp.env.curriculum import CurriculumEnv, Task
from mycobot_rl_grasp.env.reach_pose import ARM_SCALE, DT

MODES = ("pd", "pd_g", "ppo_pd")
MODEL = ARTIFACTS / "ppo_grasp/checkpoint.zip"
OUT = ARTIFACTS / "experiments/motion_pd_ppo"
J2 = np.deg2rad(30.0)
SECONDS = 3
MOVE = 2
TAIL = 10  # 10 successive 50 ms windows


def gravity(env, scratch):
    # Evaluate C(q,0)+G(q) with zero velocity, without changing the simulation.
    sim = env.mj
    scratch.qpos[:] = sim.data.qpos
    mj.mj_forward(sim.model, scratch)
    return scratch.qfrc_bias[sim.arm_dof_adr]


def setup(env, task, seed):
    env.reset(seed=seed, options={"task": Task("cube_red")})
    sim = env.mj
    if task in ("approach", "approach_rate"):
        return
    if task == "example":
        # Match the earlier VLM single-joint check, retaining the RL scene.
        pose = np.array([0.61, 0.68, -1.53, -0.71, 0.0, 2.18])
        sim.reset(qpos=pose, settle_steps=600)
        mj.mj_forward(sim.model, sim.data)
        env.command = pose.copy()
        env.static_contacts = env._contact_pairs()
        env.initial_z = {k: sim.object_position(k)[2] for k in env.initial_z}
    else:
        pose = env.home_q.copy()
    env.goal_q = pose.copy()
    env.goal_q[1] = J2
    scratch = mj.MjData(sim.model)
    scratch.qpos[:] = sim.data.qpos
    scratch.qpos[sim.arm_qpos_adr] = env.goal_q
    mj.mj_forward(sim.model, scratch)
    env.goal_pose = np.eye(4)
    env.goal_pose[:3, 3] = scratch.site_xpos[sim.tcp_site_id]
    env.goal_pose[:3, :3] = scratch.site_xmat[sim.tcp_site_id].reshape(3, 3)


def motion_time(env, task):
    if task != "approach_rate":
        return MOVE
    # The peak slope of the unit quintic is 15/8. Match the native PPO
    # action scale on the nominal path, not a limit on measured velocity.
    distance = np.max(np.abs(env.goal_q - env.mj.get_arm_qpos()))
    return max(DT, (15 / 8) * distance / (ARM_SCALE / DT))


def evaluate(env, policy, mode, duration):
    sim = env.mj
    m, d = sim.model, sim.data
    ids = sim.arm_act_ids
    kp = m.actuator_gainprm[ids, 0]
    np.testing.assert_allclose(m.actuator_biasprm[ids, 1], -kp)
    np.testing.assert_allclose(m.actuator_gear[ids, 0], 1.0)
    assert not m.body_gravcomp.any()
    dt = m.opt.timestep
    scratch = mj.MjData(m)
    q0 = sim.get_arm_qpos()
    rows = []

    def record():
        pos, angle = env._errors()
        rows.append(
            np.r_[
                env.elapsed * DT,
                sim.get_arm_qpos(),
                sim.get_arm_qvel(),
                d.ctrl[ids],
                pos * 1000,
                np.rad2deg(angle),
            ]
        )

    record()
    for k in range(round(SECONDS / DT)):
        if mode == "ppo_pd":
            # Keep the original observation and six-axis command limiter. Freeze the
            # gripper and task phase so the policy cannot transition into descent.
            action = policy.predict(env.observation(), deterministic=True)[0].copy()
            action[6] = env._normalize_grip(env.grip_high)
            env._apply_action(action)
        else:
            for j in range(env.physics_steps):
                u = min(1.0, (k * env.physics_steps + j + 1) * dt / duration)
                ref = q0 + (env.goal_q - q0) * u**3 * (10 - 15 * u + 6 * u * u)
                if mode == "pd_g":
                    # Equivalent to adding G before the servo's torque saturation.
                    ref += gravity(env, scratch) / kp
                sim.set_arm_target(ref)
                sim.step()
                if env._has_collision():
                    env.collision = True
                    break
            mj.mj_forward(m, d)
        if env.collision:
            # Retain contact failures in the denominator, never pad the trace.
            break
        env.elapsed += 1
        record()
    series = np.stack(rows)
    assert np.isfinite(series).all()
    return series


def stats(task, seed, mode, series, goal):
    # True joint angles, not the command from the policy.
    error = np.rad2deg(series[:, 1:7] - goal)
    speed = np.rad2deg(series[:, 7:13])
    pos = series[:, -2]
    rot = series[:, -1]
    collision = len(series) != 1 + round(SECONDS / DT)
    valid = (pos <= 5) & (rot <= 5) & (np.abs(speed).max(axis=1) <= 5)
    bad = np.flatnonzero(~valid)
    first = bad[-1] + 1 if len(bad) else 0
    settled = not collision and first <= len(series) - TAIL
    row = dict(
        task=task,
        seed=seed,
        method=mode,
        collision=int(collision),
        j2_deg_2p3s=np.rad2deg(series[round(2.3 / DT), 2]) if not collision else "",
        j2_deg_end=np.rad2deg(series[-1, 2]),
        j2_mae_deg=np.abs(error[-TAIL:, 1]).mean(),
        joint_rmse_deg=np.sqrt(np.mean(error[-TAIL:] ** 2)),
        tcp_mm=pos[-TAIL:].mean(),
        rotation_deg=rot[-TAIL:].mean(),
        peak_speed_deg_s=np.abs(speed).max(),
        settled=int(settled),
        settle_s=round(first * DT, 3) if settled else "",
    )

    if collision:
        for key in ("j2_deg_end", "j2_mae_deg", "joint_rmse_deg", "tcp_mm", "rotation_deg"):
            row[key] = ""
    return row


def run(out, count):
    if mj.__version__ != "3.3.1":
        raise RuntimeError("Use the project's MuJoCo 3.3.1. Base contact varies between versions.")
    torch.set_num_threads(1)
    policy = sb3.PPO.load(MODEL, device="cpu")
    env = CurriculumEnv(load_config())
    assert policy.observation_space.shape == env.observation_space.shape
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(
        json.dumps(
            dict(
                checkpoint=str(MODEL.relative_to(ARTIFACTS)),
                sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                count=count,
                sim_dt=env.mj.model.opt.timestep,
                decision_dt=DT,
                duration=SECONDS,
                motion_s=MOVE,
                rate_rad_s=ARM_SCALE / DT,
                tail_samples=TAIL,
                mujoco=mj.__version__,
                sb3=sb3.__version__,
                numpy=np.__version__,
                python=sys.version,
                torch=torch.__version__,
            ),
            indent=2,
        )
    )
    rows = []
    traces = {}
    for task in ["example", "j2", "approach", "approach_rate"]:
        for seed in range(31201, 31201 + (1 if task == "example" else count)):
            for mode in MODES:
                setup(env, task, seed)
                sim = env.mj
                initial = np.r_[
                    sim.data.qpos, sim.data.qvel, sim.data.ctrl, env.goal_q, env.goal_pose.ravel()
                ]
                if mode == "pd":
                    reference = initial
                else:
                    np.testing.assert_allclose(initial, reference, atol=1e-12, rtol=0)
                duration = motion_time(env, task)
                series = evaluate(env, policy, mode, duration)
                if task == "approach_rate" and mode == "ppo_pd":
                    np.testing.assert_allclose(
                        series, traces[f"approach_{seed}_ppo_pd"], atol=1e-12, rtol=0
                    )
                rows.append(stats(task, seed, mode, series, env.goal_q))
                rows[-1]["quintic_s"] = duration if mode != "ppo_pd" else ""
                key = f"{task}_{seed}"
                traces[key + "_goal"] = env.goal_q.copy()
                traces[key + "_pose"] = env.goal_pose.copy()
                traces[key + "_" + mode] = series
            print(
                task,
                seed,
                [
                    round(float(r["tcp_mm"]), 3) if r["tcp_mm"] != "" else "contact"
                    for r in rows[-3:]
                ],
                flush=True,
            )
        write_csv(out / "cases.csv", rows)
        np.savez_compressed(out / "traces.npz", **traces)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    run(args.out, args.count)
    from experiments.legacy.motion_report import report

    report(args.out)
