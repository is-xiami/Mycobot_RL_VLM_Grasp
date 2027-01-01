"""Train a motion-only six-axis torque policy and run a held-out comparison."""

import argparse
import multiprocessing as mp

import numpy as np
import torch
from torch import nn

from experiments import torque_motion as tm
from experiments import write_csv

GAMMA = 0.97
LAMBDA = 0.95
UPDATES = 32
BATCH = 12
OUT = tm.OUT


def batches(n):
    return torch.randperm(n).split(1024)


def discount(rewards, factor):
    total = 0.0
    out = np.empty_like(rewards)
    for i in reversed(range(len(rewards))):
        total = total * factor + rewards[i]
        out[i] = total
    return out


def sample(pool, w, first):
    return pool.map(
        tm.rollout, [(seed, w, True) for seed in range(first, first + BATCH)], chunksize=1
    )


def fit_value(net, opt, x, targets, epochs):
    for _ in range(epochs):
        for idx in batches(len(x)):
            loss = (net(x[idx]).flatten() - targets[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    with torch.no_grad():
        return float((net(x).flatten() - targets).square().mean())


def ppo_update(trajectories, actor, opt, scale, value, critic_opt):
    """One on-policy update shared by the free-space and complete grasp tasks."""
    x = torch.from_numpy(np.vstack([t[0] for t in trajectories]))
    actions = torch.from_numpy(np.vstack([t[1] for t in trajectories]))
    with torch.no_grad():
        old_mean = x @ actor
        old_logp = -0.5 * ((actions - old_mean) / scale).square().sum(1)
        baseline = value(x).flatten()
    # Never bootstrap across episode boundaries.
    gae = []
    offset = 0
    for _, _, reward, _ in trajectories:
        pred = baseline[offset : offset + len(reward)].numpy()
        delta = reward + GAMMA * np.append(pred[1:], 0.0) - pred
        gae.append(discount(delta, GAMMA * LAMBDA))
        offset += len(pred)
    advantage = torch.from_numpy(np.concatenate(gae))
    mse = fit_value(value, critic_opt, x, baseline + advantage, 4)
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1.0e-8)
    for _ in range(4):
        for idx in batches(len(x)):
            logp = -0.5 * ((actions[idx] - x[idx] @ actor) / scale).square().sum(1)
            ratio = (logp - old_logp[idx]).exp()
            loss = -torch.minimum(
                ratio * advantage[idx], ratio.clamp(0.8, 1.2) * advantage[idx]
            ).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([actor], 1.0)
            opt.step()
        with torch.no_grad():
            kl = float(0.5 * ((x @ actor - old_mean) / scale).square().sum(1).mean())
        if kl > 0.015:
            break
    return len(x), mse, kl


def fit(pool, w):
    torch.manual_seed(631)
    actor = nn.Parameter(torch.from_numpy(w.copy()))
    opt = torch.optim.Adam([actor], lr=1.0e-5)
    scale = torch.as_tensor(tm.STD)
    value = nn.Sequential(
        nn.Linear(len(w), 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)
    ).double()
    critic_opt = torch.optim.Adam(value.parameters(), lr=0.002)
    trajectories = sample(pool, w, 70001)
    x = torch.from_numpy(np.vstack([t[0] for t in trajectories]))
    returns = torch.from_numpy(np.concatenate([discount(t[2], GAMMA) for t in trajectories]))
    mse = fit_value(value, critic_opt, x, returns, 25)
    torch.save(value.state_dict(), OUT / "critic.pt")
    print("initial critic MSE", mse, flush=True)
    history = []
    for step in range(1, UPDATES + 1):
        trajectories = sample(pool, actor.detach().numpy(), 80001 + (step - 1) * BATCH)
        steps, mse, kl = ppo_update(trajectories, actor, opt, scale, value, critic_opt)
        row = dict(
            update=step,
            steps=steps,
            mean_reward=float(np.mean([t[2].sum() for t in trajectories])),
            collisions=sum(int(t[3]) for t in trajectories),
            critic_mse=mse,
            kl=kl,
        )
        if step % 8 == 0 or step == 1:
            check = pool.map(tm.rollout, [(s, actor.detach().numpy(), False) for s in tm.VALID])
            row["validation_reward"] = np.mean([t[2].sum() for t in check])
            np.save(OUT / f"actor_{step:02}.npy", actor.detach().numpy())
        history.append(row)
        print(row, flush=True)
        write_csv(OUT / "training.csv", history)
    torch.save(value.state_dict(), OUT / "ppo_critic.pt")
    np.save(OUT / "ppo_actor.npy", actor.detach().numpy())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=["data", "train", "test", "all"], default="all")
    args = cli.parse_args()
    if tm.mj.__version__ != "3.3.1":
        cli.error("Select the project environment with MuJoCo 3.3.1")
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(6, initializer=tm.init_worker) as pool:
        if args.stage in ("all", "data"):
            tm.collect(pool)
        if args.stage in ("all", "train"):
            fit(pool, tm.behavior_clone())
        if args.stage in ("all", "test"):
            tm.test(pool)
    if args.stage in ("all", "test"):
        from experiments.torque_plots import plot

        plot()
