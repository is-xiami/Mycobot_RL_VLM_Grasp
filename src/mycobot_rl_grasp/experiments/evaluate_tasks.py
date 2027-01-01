"""Evaluate final-policy episodes from the first approach, and matched loaded transfers."""

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import Counter

import mujoco as mj
import numpy as np
import torch
from stable_baselines3 import PPO

from experiments import write_csv
from mycobot_rl_grasp import ARTIFACTS, load_config
from mycobot_rl_grasp.control.torque import HOLD, MODEL
from mycobot_rl_grasp.env.controlled import ControlledEnv
from mycobot_rl_grasp.env.curriculum import CUBES, STACK_CASES, Phase, Task
from mycobot_rl_grasp.task_commands import policy_steps

OUT = ARTIFACTS / "experiments/loaded_tasks"
UPPER = ARTIFACTS / "ppo_place/checkpoint.zip"
GROUPS = ("home_apple", "home_cube", "zone_apple", "zone_cube", "stack")
LOADS = ("apple", *CUBES)
N = 24
SOURCE_START = 510000


def schedule(stage):
    if stage == "tasks":
        for i in range(N):
            cube = CUBES[i % len(CUBES)]
            tasks = (
                Task("apple"),
                Task(cube),
                Task("apple", "blue_zone"),
                Task(cube, "blue_zone"),
                Task(*STACK_CASES[i % len(STACK_CASES)]),
            )
            for j, (group, task) in enumerate(zip(GROUPS, tasks)):
                yield 410000 + i * len(GROUPS) + j, group, task
    else:
        start, count = (810000, 12) if stage == "check" else (SOURCE_START, N)
        for i in range(count):
            for j, name in enumerate(LOADS):
                yield start + i * len(LOADS) + j, name, Task(name)


def init_worker():
    global env
    env = ControlledEnv(load_config(UPPER.with_name("config.yaml")), servo="torque")


def hold_worker(job):
    from experiments.train_hold import capture, rollout

    return capture(env, upper, job) if isinstance(job, int) else rollout(env, job)


def completed(task, info):
    if not (info["success"] and info["lifted"]):
        return False
    if task.kind == "grasp":
        return info["stage"] == "held_return"
    return info["stage"] == "empty_return" and info["placed"] and info["final_home"]


def episode(job):
    seed, group, task = job
    env.servo.mode = "torque"
    obs, reset = env.reset(seed=seed, options={"task": task, "near_grasp": False})
    if (
        env.phase != Phase.APPROACH
        or env.elapsed
        or reset["near_grasp_start"]
        or env.bilateral_contact()
    ):
        raise RuntimeError("Expected initial approach with an empty gripper")
    start = np.linalg.norm(env.mj.tcp_pose()[:3, 3] - env.mj.object_position(task.pick))
    counts = Counter()
    for terminal, info in policy_steps(env, upper, obs):
        counts[info["stage"]] += 1
        if terminal:
            break
    if not counts["approach"] or sum(counts.values()) != env.elapsed:
        raise RuntimeError("Incomplete episode history")
    success = completed(task, info)
    if success != bool(info["success"]):
        raise RuntimeError("Unexpected terminal state")
    row = dict(
        seed=seed,
        group=group,
        pick=task.pick,
        destination=task.destination or "",
        grams=1000 * env.mj.model.body(task.pick).mass[0],
        start_distance_mm=1000 * start,
        layout_rejections=len(reset["reset_rejections"]),
        steps=env.elapsed,
        **{p.value + "_steps": counts[p.value] for p in Phase},
        lifted=int(info["lifted"]),
        placed=int(info["placed"]),
        stage=info["stage"],
        failure=info["failure"],
        success=int(success),
    )
    if group in LOADS and success:
        from experiments.loaded_motion import compare

        return row, compare(env, seed, (seed - SOURCE_START) // len(LOADS))
    return row, []


def run(pool, stage):
    jobs = list(schedule(stage))
    rows, motions, traces = [], [], {}
    for row, trials in pool.imap(episode, jobs):
        rows.append(row)
        for result, trace in trials:
            motions.append(result)
            traces[f"{row['seed']}_{result['method']}"] = trace
        if len(rows) % 12 == 0:
            print(stage, len(rows), "/", len(jobs), flush=True)
    write_csv(OUT / f"{stage}.csv", rows)
    stats = []
    for group in GROUPS if stage == "tasks" else LOADS:
        subset = [r for r in rows if r["group"] == group]
        count = sum(r["success"] for r in subset)
        stats.append(
            dict(
                group=group,
                success=count,
                total=len(subset),
                rate=count / len(subset),
                failures=json.dumps(Counter(r["failure"] for r in subset if not r["success"])),
            )
        )
        print(stats[-1])
    write_csv(OUT / f"{stage}_summary.csv", stats)
    if motions:
        from experiments.loaded_motion import matched

        paired = matched(rows, motions)
        prefix = "check_motion" if stage == "check" else "motion"
        write_csv(OUT / f"{prefix}.csv", motions)
        np.savez_compressed(OUT / f"{prefix}_traces.npz", **traces)
        for method in dict.fromkeys(r["method"] for r in motions):
            errors = [r["tcp_mm"] for r in motions if r["method"] == method and r["seed"] in paired]
            print(method, "paired holds", len(errors), "mean TCP mm", np.mean(errors))
    hashes = {
        str(p.relative_to(ARTIFACTS)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (UPPER, UPPER.with_name("config.yaml"), MODEL, HOLD)
        if p.exists()
    }
    (OUT / (stage + "_meta.json")).write_text(
        json.dumps(
            dict(
                sha256=hashes, mujoco=mj.__version__, torch=torch.__version__, numpy=np.__version__
            ),
            indent=2,
        )
    )


def main():
    global upper
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["all", "tasks", "sources", "plot", "hold", "check"], default="all"
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage != "plot":
        if mj.__version__ != "3.3.1" or args.workers < 1:
            parser.error("Use MuJoCo 3.3.1 and a positive worker count")
        OUT.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)
        upper = PPO.load(UPPER, device="cpu")
        with mp.get_context("fork").Pool(args.workers, initializer=init_worker) as pool:
            if args.stage == "hold":
                from experiments.train_hold import train

                train(pool, hold_worker)
            for stage in ("tasks", "sources", "check"):
                if args.stage in ("all", stage):
                    run(pool, stage)
    if args.stage in ("all", "plot"):
        from experiments.plot_loaded_tasks import plot

        plot(OUT)


if __name__ == "__main__":
    main()
