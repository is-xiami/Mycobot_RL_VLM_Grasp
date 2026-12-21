"""Collect and inspect demonstrations independently of training."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml

from . import load_config
from .env.curriculum import HORIZON, OBS_FIELDS, OBS_SIZE
from .env.mujoco_env import MujocoGraspEnv
from .env.reach_pose import ReachPoseEnv, create_empty_scene
from .target import top_down_pose

SCHEMA = "arm-gripper-reaching-v2"
SPLITS = ("train", "validation", "test")


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def seeds(index, run_seed, source, split):
    return int(np.random.SeedSequence([run_seed, source, SPLITS.index(split), index]).generate_state(1, dtype=np.uint64)[0])


def load_dataset(path, course):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"Incompatible demonstration schema in {path}")
    metadata = json.loads((path / "dataset.json").read_text(encoding="utf-8"))
    if metadata.get("course") != course:
        raise ValueError(f"Expected {course} demonstrations in {path}")
    with np.load(path / "trajectories.npz") as archive:
        arrays = dict(archive)
    episode_ids = arrays["episode"]
    groups = manifest["splits"]
    all_ids = [i for split in SPLITS for i in groups[split]]
    if sorted(all_ids) != np.unique(episode_ids).tolist():
        raise ValueError("Each trajectory must belong to exactly one split")
    return arrays, {split: np.flatnonzero(np.isin(episode_ids, groups[split])) for split in SPLITS}


def observation(obs, steps):
    values = np.zeros(OBS_SIZE, dtype=np.float32)
    values[:len(obs)] = obs
    values[len(obs)] = 1
    values[-1] = 1 - steps / HORIZON
    return values


def reset_reaching(env, rng):
    pose, _, start = env.sample_goal(rng)
    if rng.random() < 0.6:
        center = rng.uniform([0.145, -0.08, 0.774], [0.22, 0.08, 0.86])
        yaw = rng.uniform(-0.50, 0.50)
        pose = top_down_pose(center, np.array([-np.sin(yaw), np.cos(yaw)]))
    # 目标开度在完整行程内采样，示教才覆盖“任意夹爪开度”。
    grip = float(rng.uniform(env.grip_low, env.grip_high))
    _, feasible = env.reset(pose, grip, start)
    velocity = rng.uniform(-0.12, 0.12, 6)
    env.mj.data.qvel[env.mj.arm_dof_adr] = velocity
    mujoco.mj_forward(env.mj.model, env.mj.data)
    return observation(env.observation(), 0), feasible, velocity


def collect_reaching(cfg, destination, seed, counts):
    scene = MujocoGraspEnv._resolve(cfg["scene"]["model_path"])
    empty_scene = destination.resolve() / "empty_scene.xml"
    create_empty_scene(scene, empty_scene)
    env = ReachPoseEnv(cfg, empty_scene)
    rows, groups, attempts = [], {}, []
    try:
        for i, (split, count) in enumerate(zip(("train", "validation", "test"), counts)):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 1281, i]))
            groups[split] = []
            for _ in range(8 * count):
                obs, feasible, velocity = reset_reaching(env, rng)
                episode = len(attempts)
                trajectory, success = [], False
                if feasible:
                    while True:
                        action = env.expert()
                        raw, done, info = env.step(action)
                        next_obs = observation(raw, env.steps)
                        trajectory.append((obs, action, next_obs, done, episode))
                        obs = next_obs
                        if done:
                            success = bool(info["success"])
                            break
                attempts.append({"episode": episode, "split": split, "goal_pose": env.goal_pose.tolist(),
                                 "goal_grip": float(env.goal_grip),
                                 "initial_qvel_rad_s": velocity.tolist(), "success": success})
                if success:
                    groups[split].append(episode)
                    rows.extend(trajectory)
                if len(groups[split]) == count:
                    break
            if len(groups[split]) != count:
                raise RuntimeError(f"Insufficient successful free-space demonstrations for {split}")
            print(f"reach {split}: {count} accepted episodes", flush=True)
    finally:
        env.close()
    arrays = {key: np.asarray(column) for key, column in
              zip(("obs", "action", "next_obs", "terminated", "episode"), zip(*rows))}
    np.savez_compressed(destination / "trajectories.npz", **arrays)
    return {"splits": groups, "attempts": attempts}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--train", type=int, default=72)
    p.add_argument("--validation", type=int, default=16)
    p.add_argument("--test", type=int, default=16)
    args = p.parse_args(argv)
    counts = (args.train, args.validation, args.test)
    if min(counts) < 1:
        p.error("Every split needs at least one complete episode")
    cfg = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "dataset.json", {"schema": SCHEMA, "course": "reach", "seed": args.seed,
                                        "observation_fields": OBS_FIELDS, "control_hz": 20})
    (args.out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    manifest = collect_reaching(cfg, args.out, args.seed, counts)
    save_json(args.out / "manifest.json", {"schema": SCHEMA, **manifest})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
