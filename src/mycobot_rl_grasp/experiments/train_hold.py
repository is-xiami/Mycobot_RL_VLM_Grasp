"""PPO fine tuning of the torque actor's slow, loaded holding response."""

import csv

import mujoco as mj
import numpy as np
import torch

from experiments.loaded_motion import STATE, reference, transfer
from experiments.train_torque_motion import GAMMA, discount, fit_value, ppo_update
from mycobot_rl_grasp.control.torque import HOLD, OUT
from mycobot_rl_grasp.env.curriculum import OBJECTS, Phase, Task
from mycobot_rl_grasp.task_commands import policy_steps

SIGMA = 0.22


def capture(env, upper, i):
    # Actual grasp, then stop at the start of the one-second hold.
    env.servo.hold = None
    task = Task(OBJECTS[i % len(OBJECTS)])
    obs, _ = env.reset(seed=710000 + i, options={"task": task})
    for done, info in policy_steps(env, upper, obs):
        if done and not info["success"]:
            return None
    path, pos, rot = reference(env, 10000 + i)
    row, _ = transfer(env, tuple(x[:1000] for x in path), pos, rot)
    if not row["held"]:
        return None
    m, d = env.mj.model, env.mj.data
    state = np.empty(mj.mj_stateSize(m, STATE))
    mj.mj_getState(m, d, state, STATE)
    return (
        state,
        task,
        env.grip_command,
        env.static_contacts,
        env.servo.prev.copy(),
        env.servo.avg.copy(),
        path[0][-1],
        pos.copy(),
    )


def rollout(env, job):
    (state, task, grip, contacts, prev, avg, goal, pos), w, seed = job
    servo = env.servo
    m, d = env.mj.model, env.mj.data
    env.task, env.target_geom, env.static_contacts = task, env.object_geoms[task.pick], contacts
    env.grip_command, env.collision = grip, False
    env.phase = Phase.HELD_RETURN
    servo.hold = w
    servo.begin(env.physics_steps)
    mj.mj_setState(m, d, state, STATE)
    mj.mj_fwdPosition(m, d)
    servo.prev[:], servo.avg[:] = prev, avg
    refs = np.tile(goal, (env.physics_steps, 1))
    zeros = np.zeros_like(refs)
    noise = np.zeros(20) if seed is None else np.random.default_rng(seed).normal(0, SIGMA, 20)
    states, actions, rewards, errors = [], [], [], []
    failed = False
    for eps in noise:
        x = servo.hold_state(goal)
        action = (x @ w).item() + eps
        states.append(x)
        actions.append([action])
        servo.track(env, grip, refs, zeros, zeros, action)
        mj.mj_forward(m, d)
        err = 1000 * np.linalg.norm(env.mj.tcp_pose()[:3, 3] - pos)
        errors.append(err)
        cost = 10 * err + 100 * np.linalg.norm(servo.q - goal) + 0.5 * np.linalg.norm(servo.v)
        rewards.append(-min(cost, 10.0))
        if env.collision or not env.bilateral_contact():
            failed = True
            rewards[-1] -= 20.0
            break
    return (
        np.array(states),
        np.array(actions),
        np.array(rewards),
        10.0 if failed else np.mean(errors[-10:]),
    )


def train(pool, worker):
    torch.manual_seed(817)
    rng = np.random.default_rng(817)
    snapshots = pool.map(worker, range(64), chunksize=1)
    train_set = [s for s in snapshots[:48] if s]
    val = [s for s in snapshots[48:] if s]
    if not train_set or not val:
        raise RuntimeError("No usable training or validation grasps")
    print("Training / validation holds", len(train_set), len(val), flush=True)
    actor = torch.nn.Parameter(torch.zeros((3, 1), dtype=torch.double))
    critic = torch.nn.Sequential(
        torch.nn.Linear(3, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
    ).double()
    opt = torch.optim.Adam([actor], lr=0.009)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=0.02)
    best = np.inf
    with (OUT / "hold_training.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["update", "validation_mm", "bias", "error", "integral", "critic_mse", "kl"]
        )
        for k in range(41):
            w = actor.detach().numpy()  # shared storage, reflects the update before validation
            jobs = [(s, w, int(rng.integers(2**32))) for s in train_set]
            data = pool.map(worker, jobs, chunksize=1)
            if k == 0:
                x = torch.from_numpy(np.vstack([t[0] for t in data]))
                returns = torch.from_numpy(np.concatenate([discount(t[2], GAMMA) for t in data]))
                mse = fit_value(critic, critic_opt, x, returns, 40)
                kl = 0.0
            else:
                _, mse, kl = ppo_update(
                    data, actor, opt, torch.tensor(SIGMA, dtype=torch.double), critic, critic_opt
                )
            if k % 4 == 0:
                check = pool.map(worker, [(s, w, None) for s in val])
                score = np.mean([r[-1] for r in check])
                if k == 0:
                    baseline = score
                if score < best:
                    best = score
                    best_w = w.copy()
                print(k, score, w.ravel(), flush=True)
            writer.writerow([k, score if k % 4 == 0 else "", *w.ravel(), mse, kl])
            f.flush()
    if best < baseline:
        np.save(HOLD, best_w)
    else:
        raise RuntimeError("Holding validation failed")
