"""Policy construction, rollout evaluation and supervised fitting shared by the training stages."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from stable_baselines3 import PPO
import torch
from torch.nn import functional as F

from . import ARTIFACTS
from .collect_demonstrations import SPLITS, save_json
from .env.curriculum import GAMMA


def run_output(stage, requested):
    return (requested or ARTIFACTS / stage).expanduser().resolve()


def save_checkpoint(model, path):
    # Replace the directory entry instead of writing through a checkpoint symlink.
    with TemporaryDirectory(dir=path.parent, prefix=".checkpoint-") as directory:
        pending = Path(directory) / path.name
        model.save(pending)
        pending.replace(path)


ARM_STD = 0.03
GRIPPER_STD = 0.10


def set_action_std(policy, arm=None, gripper=None):
    """统一设置探索标准差；加载示教权重后必须再调用，否则会被 checkpoint 里的值覆盖。"""
    with torch.no_grad():
        policy.log_std[:6].fill_(math.log(ARM_STD if arm is None else arm))
        policy.log_std[6].fill_(math.log(GRIPPER_STD if gripper is None else gripper))


def make_model(env, seed, *, learning_rate=0.00015, update_epochs=4, policy="MlpPolicy", policy_options=None):
    model = PPO(policy, env, gamma=env.gamma, n_steps=128, batch_size=64,
                n_epochs=update_epochs, learning_rate=learning_rate, target_kl=0.025,
                ent_coef=0.002, clip_range=0.15, seed=seed, device="cpu",
                policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}, **(policy_options or {})})
    with torch.no_grad():
        model.policy.action_net.weight[-1].zero_()
        model.policy.action_net.bias[-1].zero_()
    set_action_std(model.policy)
    return model


def reward_to_go(arrays, gamma=GAMMA):
    targets = np.empty(len(arrays["reward"]), np.float32)
    total = 0.
    for i in range(len(targets) - 1, -1, -1):
        if arrays["terminated"][i] or arrays["truncated"][i]:
            total = 0.
        total = arrays["reward"][i] + gamma * total
        targets[i] = total
    return targets.reshape(-1, 1)


def evaluate_episode(env, layout, actor, task=None, *, record=False):
    obs, reset = env.reset(seed=layout, options={"task": task})
    initial = {key: reset[key] for key in ("observed_positions", "initial_q_rad", "initial_qvel_rad_s")}
    states, rewards = [], []
    while True:
        if record:
            states.append(obs)
        obs, reward, done, timeout, info = env.step(actor(obs))
        rewards.append(reward)
        if done or timeout:
            return ({**info, "seed": layout, "return": sum(rewards), "length": len(rewards), "initial": initial},
                    states, rewards)


def fit(model, arrays, splits, out, epochs, seed, *, value=False, patience=0, min_delta=0., learning_rate=None):
    policy = model.policy
    prefix = ("mlp_extractor.value_net", "value_net") if value else ("mlp_extractor.policy_net", "action_net")
    keep, fitted = {}, []
    for key, param in policy.named_parameters():
        param.requires_grad_(key.startswith(prefix))
        if param.requires_grad:
            fitted.append(param)
        else:
            keep[key] = param.detach().clone()
    x = torch.from_numpy(arrays["obs"])
    y = torch.from_numpy(reward_to_go(arrays, model.gamma) if value else arrays["action"])
    opt = torch.optim.Adam(fitted, lr=learning_rate or (0.001 if value else 0.0007))
    rng = torch.Generator().manual_seed(seed)

    def loss(i):
        return (F.mse_loss(policy.predict_values(x[i]), y[i]) if value else
                F.smooth_l1_loss(policy.get_distribution(x[i]).distribution.mean[:, :y.shape[1]], y[i], beta=0.1))

    train = torch.from_numpy(splits["train"])
    rows = []
    best = None
    reference = float("inf")
    last_improvement = 0
    stop_reason = "epoch_budget"
    for epoch in range(epochs + 1):
        if epoch:
            for indices in train[torch.randperm(len(train), generator=rng)].split(256):
                opt.zero_grad(set_to_none=True)
                loss(indices).backward()
                opt.step()
        with torch.no_grad():
            row = {"epoch": epoch, **{k: float(loss(splits[k])) for k in SPLITS[:2]}}
        if not all(np.isfinite(row[k]) for k in SPLITS[:2]):
            raise RuntimeError(f"Nonfinite loss at epoch {epoch}")
        rows.append(row)
        if best is None or row["validation"] < best["validation"]:
            best = row
            weights = [p.detach().clone() for p in fitted]
        if row["validation"] < reference - min_delta:
            reference, last_improvement = row["validation"], epoch
        if epoch % 10 == 0:
            print(f"[第 {epoch} 轮] 训练损失 {row['train']:.6f}  验证损失 {row['validation']:.6f}", flush=True)
        if patience and epoch - last_improvement >= patience:
            stop_reason = "validation_loss_plateau"
            break
    with torch.no_grad():
        for param, weight in zip(fitted, weights):
            param.copy_(weight)
        test = float(loss(splits["test"]))
    for key, param in policy.named_parameters():
        if key in keep:
            torch.testing.assert_close(param, keep[key], rtol=0, atol=0)
        param.requires_grad_(True)
    save_checkpoint(model, out / "checkpoint.zip")
    save_json(out / "training_metrics.json", {"epochs": rows, "selected": best, "test_loss": test,
        "stop_reason": stop_reason, "completed_epochs": rows[-1]["epoch"],
        "frozen_parameters_verified": True, "objective": "return MSE" if value else "seven-dim action Smooth L1"})
    save_loss_plot(out, rows, best, test, value=value)
    print(f"[结束] {rows[-1]['epoch']} 轮 ({stop_reason})，最佳第 {best['epoch']} 轮，"
          f"验证损失 {best['validation']:.6f}，测试损失 {test:.6f}\n[权重] {out / 'checkpoint.zip'}", flush=True)


def save_loss_plot(out, rows, best, test, *, value=False):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle("Frozen-Actor Critic Loss" if value else "Behavior Cloning Loss")
    for ax in axes:
        for split in SPLITS[:2]:
            ax.plot([r["epoch"] for r in rows], [r[split] for r in rows], label=split.capitalize())
        ax.scatter(best["epoch"], test, marker="D", label="Held-out test")
        ax.set(xlabel="Epoch", ylabel="Return MSE" if value else "Seven-dim action Smooth L1")
        ax.grid(alpha=0.25)
    axes[1].set_yscale("log")
    axes[0].legend()
    fig.savefig(out / "loss.png", dpi=150)
    plt.close(fig)
