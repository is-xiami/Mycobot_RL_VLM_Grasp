"""Full-task, payload-randomized adaptation of the existing 500 Hz torque actor."""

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
from experiments.train_torque_motion import GAMMA, discount, fit_value, ppo_update
from mycobot_rl_grasp import ARTIFACTS, load_config
from mycobot_rl_grasp.control.torque import DIM, MODEL, OUT, PRIOR, SIGMA, prior_weights
from mycobot_rl_grasp.env.controlled import ControlledEnv
from mycobot_rl_grasp.env.curriculum import HORIZON, OBJECTS, STACK_CASES, Task

UPPER = ARTIFACTS / "ppo_place/checkpoint.zip"
KINDS = ("grasp", "zone", "stack")
BATCH, UPDATES = 9, 16
MODES = ("pd", "pd_g", "prior", "torque")
VALID = 210000
TEST = 310000


def task_for(kind, i):
    if kind == "stack":
        return Task(*STACK_CASES[i % len(STACK_CASES)])
    return Task(OBJECTS[i % len(OBJECTS)], "blue_zone" if kind == "zone" else None)


def cases(start, n):
    # Each layout recurs at two masses. All methods get the same pick and support.
    for i in range(n):
        for k, kind in enumerate(KINDS):
            for factor in (1.0, 1.5):
                yield start + i * 3 + k, task_for(kind, i), factor


def train_cases(k):
    for i in range(BATCH):
        j = k * (BATCH // 3) + i // 3
        yield 110000 + BATCH * k + i, task_for(KINDS[i % 3], j), (0.8, 1.0, 1.25, 1.5)[
            (j + j // 4 + i % 3) % 4
        ]


class Trace:
    def __init__(self, n):
        self.state = np.empty((n, DIM))
        self.action = np.empty((n, 6))
        self.reward = np.empty(n)
        self.index = 0

    def __call__(self, x, cmd, err, dv, dtau):
        i = self.index
        self.state[i] = x
        self.action[i] = cmd  # raw Gaussian action before actuator saturation
        cost = 6.0e4 * (err @ err) + 1.5 * (dv @ dv) + 0.025 * (cmd @ cmd) + 0.06 * (dtau @ dtau)
        self.reward[i] = -min(cost, 10.0)
        self.index += 1


def init_worker():
    global env, mass, inertia
    env = ControlledEnv(load_config(UPPER.with_name("config.yaml")), servo="pd")
    m = env.mj.model
    mass, inertia = m.body_mass.copy(), m.body_inertia.copy()


def episode(args):
    (seed, task, factor), mode, w, noisy = args
    m, d = env.mj.model, env.mj.data
    servo = env.servo
    servo.restore()
    servo.mode = "torque" if mode == "prior" else mode
    servo.w = w
    servo.rng = np.random.default_rng(seed + 1000000) if noisy else None
    t = Trace(HORIZON * env.physics_steps) if noisy else None
    servo.record = t
    idx = m.body(task.pick).id
    m.body_mass[:], m.body_inertia[:] = mass, inertia
    m.body_mass[idx] *= factor
    m.body_inertia[idx] *= factor
    mj.mj_setConst(m, d)
    obs, _ = env.reset(seed=seed, options={"task": task})
    snapshot = np.concatenate(
        (
            d.qpos,
            d.qvel,
            obs,
            env.goal_q,
            env.goal_pose.ravel(),
            m.body_mass,
            m.body_inertia.ravel(),
        )
    )
    digest = hashlib.sha256(snapshot.tobytes()).hexdigest()
    counts = Counter()
    home_tau = []
    held_mean = None
    while True:
        phase = env.phase.value
        counts[phase] += 1
        a = upper.predict(obs, deterministic=True)[0]
        obs, _, done, _, info = env.step(a)
        if not noisy and phase == "held_return" and servo.mode == "torque":
            home_tau.append(servo.prev.copy())
            if (done and info["success"]) or info["next_stage"] == "above_support":
                held_mean = np.mean(home_tau[-6:], axis=0)
        if noisy:
            if phase != env.phase.value:
                t.reward[t.index - 1] += 2.0
            if done:
                t.reward[t.index - 1] += 12.0 if info["success"] else -12.0
        if done:
            break
    row = dict(
        seed=seed,
        task=task.kind,
        pick=task.pick,
        destination=task.destination or "",
        load=factor,
        grams=1000 * m.body_mass[idx],
        method=mode,
        success=int(info["success"]),
        lifted=int(info["lifted"]),
        placed=int(info["placed"]),
        failure=info["failure"],
        stage=info["stage"],
        steps=env.elapsed,
        hold_steps=counts["held_return"] + counts["above_support"],
        initial_sha256=digest,
    )
    if noisy:
        n = t.index
        return (t.state[:n].copy(), t.action[:n].copy(), t.reward[:n].copy(), row)
    for j in range(6):
        row[f"held_tau{j+1}_nm"] = held_mean[j] if held_mean is not None else ""
    return row


def sample(pool, k, w):
    result = pool.map(episode, [(case, "torque", w, True) for case in train_cases(k)], chunksize=1)
    write_csv(OUT / f"rollout_{k:02}.csv", [e[-1] for e in result])
    return result


def fit(pool):
    torch.manual_seed(234)
    actor = torch.nn.Parameter(torch.from_numpy(prior_weights()))
    opt = torch.optim.Adam([actor], lr=1.5e-5)
    scale = torch.as_tensor(SIGMA)
    value = torch.nn.Sequential(
        torch.nn.Linear(DIM, 64),
        torch.nn.Tanh(),
        torch.nn.Linear(64, 64),
        torch.nn.Tanh(),
        torch.nn.Linear(64, 1),
    ).double()
    critic_opt = torch.optim.Adam(value.parameters(), lr=0.002)
    trajectories = sample(pool, 0, actor.detach().numpy())
    x = torch.from_numpy(np.vstack([t[0] for t in trajectories]))
    returns = torch.from_numpy(np.concatenate([discount(t[2], GAMMA) for t in trajectories]))
    mse = fit_value(value, critic_opt, x, returns, 12)
    torch.save(value.state_dict(), OUT / "critic.pt")
    print("critic MSE", mse, flush=True)
    history = []
    for step in range(1, UPDATES + 1):
        trajectories = sample(pool, step, actor.detach().numpy())
        steps, mse, kl = ppo_update(trajectories, actor, opt, scale, value, critic_opt)
        w = actor.detach().numpy()
        if not np.isfinite(w).all():
            raise ValueError("non-finite actor")
        row = dict(
            update=step,
            steps=steps,
            successes=sum(t[3]["success"] for t in trajectories),
            mean_reward=np.mean([t[2].sum() for t in trajectories]),
            critic_mse=mse,
            kl=kl,
            validation="",
        )
        if step % 8 == 0:
            check = pool.map(
                episode, [(case, "torque", w, False) for case in cases(VALID, 2)], chunksize=1
            )
            write_csv(OUT / f"validation_{step:02}.csv", check)
            row["validation"] = sum(r["success"] for r in check)
        history.append(row)
        np.save(OUT / f"actor_{step:02}.npy", w)
        print(row, flush=True)
        write_csv(OUT / "training.csv", history)
    torch.save(value.state_dict(), OUT / "critic_final.pt")
    np.save(MODEL, actor.detach().numpy())


def load_response(rows):
    """Use only matched layouts where both weights reached the held-home checkpoint."""
    by_case = {(int(r["seed"]), r["method"], float(r["load"])): r for r in rows}
    paired = []
    for mode in ("prior", "torque"):
        for j in range(1, 7):
            field = f"held_tau{j}_nm"
            comparisons = []
            for seed in sorted({k[0] for k in by_case}):
                a, b = (by_case[seed, mode, factor][field] for factor in (1.0, 1.5))
                if a != "" and b != "":
                    comparisons.append((abs(float(a)), abs(float(b))))
            if not comparisons:
                continue
            normal, heavy = np.array(comparisons).T
            paired.append(
                dict(
                    method=mode,
                    joint=j,
                    pairs=len(normal),
                    normal_abs_nm=normal.mean(),
                    heavy_abs_nm=heavy.mean(),
                    increase_count=int((heavy > normal).sum()),
                )
            )
    if paired:
        write_csv(OUT / "load_response.csv", paired)


def evaluate(pool):

    weights = {"pd": None, "pd_g": None, "prior": prior_weights(), "torque": np.load(MODEL)}
    jobs = [(case, mode, weights[mode], False) for case in cases(TEST, 12) for mode in MODES]
    rows = []
    for row in pool.imap(episode, jobs, chunksize=1):
        rows.append(row)
        if len(rows) % len(MODES) == 0:
            group = rows[-len(MODES) :]
            if len({r["initial_sha256"] for r in group}) != 1:
                raise RuntimeError("Initial states differ across controllers")
        if len(rows) % 24 == 0:
            print("paired evaluation", len(rows), "/", len(jobs), flush=True)
    write_csv(OUT / "cases.csv", rows)
    load_response(rows)
    stats = []
    for kind in KINDS:
        for factor in (1.0, 1.5, None):
            for mode in MODES:
                subset = [
                    r
                    for r in rows
                    if r["task"] == kind
                    and r["method"] == mode
                    and (factor is None or r["load"] == factor)
                ]
                count = sum(r["success"] for r in subset)
                stats.append(
                    dict(
                        task=kind,
                        load=factor or "all",
                        method=mode,
                        success=count,
                        total=len(subset),
                        rate=count / len(subset),
                        failures=json.dumps(
                            Counter(r["failure"] for r in subset if not r["success"])
                        ),
                    )
                )
                if factor is None:
                    print(stats[-1])
    write_csv(OUT / "summary.csv", stats)
    hashes = {
        str(path.relative_to(ARTIFACTS)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (UPPER, UPPER.with_name("config.yaml"), PRIOR, MODEL)
    }
    (OUT / "evaluation.json").write_text(
        json.dumps(
            dict(
                sha256=hashes,
                torch=torch.__version__,
                mujoco=mj.__version__,
                numpy=np.__version__,
                test_start=TEST,
                train_start=110000,
                validation_start=VALID,
                physics_dt=0.002,
                policy_dt=0.05,
            ),
            indent=2,
        )
    )
    from experiments.plot_grasp_torque import plot

    plot(OUT, OUT / "12_grasp_task_success.png")


def main():
    global upper
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["train", "test", "all"], default="test")
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    for path in (UPPER, PRIOR, MODEL) if args.stage == "test" else (UPPER, PRIOR):
        if not path.is_file():
            parser.error(f"Missing checkpoint {path}")
    if mj.__version__ != "3.3.1":
        parser.error("Use MuJoCo 3.3.1")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    upper = PPO.load(UPPER, device="cpu")
    with mp.get_context("fork").Pool(args.workers, initializer=init_worker) as pool:
        if args.stage in ("train", "all"):
            fit(pool)
        if args.stage in ("test", "all"):
            evaluate(pool)


if __name__ == "__main__":
    main()
