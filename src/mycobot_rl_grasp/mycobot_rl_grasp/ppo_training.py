"""Run exactly one complete randomized scenario before each PPO update."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import FloatSchedule
import torch
from stable_baselines3 import PPO
import yaml

from . import ARTIFACTS, load_config
from .training_common import evaluate_episode, make_model, run_output, save_checkpoint, set_action_std
from .collect_demonstrations import save_json, seeds
from .env.curriculum import COURSES, OBJECTS, STACK_CASES, CurriculumEnv, Task
from .placement_policy import PlacementPolicy, ResidualPlacementPolicy
from .residual_actor import ResidualActorPolicy

EPISODE_FIELDS = ("episode", "iteration", "step", "return", "success", "length", "failure",
                  "task", "object", "destination", "stage", "layout_seed", "initial", "reward_terms")
REWARD_WINDOW = 5
COURSE_TITLES = {"grasp": "Grasp and Return", "place": "Place and Stack"}


@contextmanager
def gripper_warmup(policy, enabled):
    """During warmup retain the learned arm mean and optimize only the gripper and value branches."""
    if not enabled:
        yield
        return
    trunk = list(policy.mlp_extractor.policy_net.parameters())

    def gripper_gradient(grad):
        grad = grad.clone()
        grad[:6].zero_()
        return grad

    hooks = [param.register_hook(gripper_gradient) for param in
             (policy.action_net.weight, policy.action_net.bias, policy.log_std)]
    for param in trunk:
        param.requires_grad_(False)
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()
        for param in trunk:
            param.requires_grad_(True)


def optimize_episode(model, env, layout, previous_task=None, *, warmup=False, near_grasp=False):
    """Collect a variable-length on-policy buffer, then call SB3's PPO optimizer once."""
    obs, reset = env.reset(seed=layout, options={"exclude_task": previous_task, "near_grasp": near_grasp})
    model.policy.set_training_mode(False)
    transitions, total = [], 0.
    reward_terms = Counter()
    while True:
        with torch.no_grad():
            obs_tensor, _ = model.policy.obs_to_tensor(obs)
            raw, value, log_prob = model.policy(obs_tensor)
        action = raw.cpu().numpy()
        next_obs, reward, done, timeout, info = env.step(np.clip(action[0], -1., 1.))
        transitions.append((obs[None], action, np.array([reward], dtype=np.float32),
                            np.array([len(transitions) == 0]), value, log_prob))
        total += reward
        reward_terms.update(info["reward_terms"])
        obs = next_obs
        if done or timeout:
            break

    size = len(transitions)
    buffer = RolloutBuffer(size, model.observation_space, model.action_space, device=model.device,
                           gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=1)
    for row in transitions:
        buffer.add(*row)
    # Curriculum deadlines are finite task failures and have no continuation value.
    buffer.compute_returns_and_advantage(torch.zeros(1), np.array([True]))
    model.rollout_buffer = buffer
    model.num_timesteps += size
    with gripper_warmup(model.policy, warmup):
        model.train()
    initial = {key: reset[key] for key in ("observed_positions", "initial_q_rad", "initial_qvel_rad_s", "near_grasp_start")}
    return {**info, "length": size, "return": total, "layout_seed": layout, "initial": initial,
            "reward_terms": dict(reward_terms)}


def evaluate(env, course, model, seed, split, count, batch=0, *, deterministic=True):
    course_id = COURSES.index(course)
    rng = np.random.default_rng(seeds(batch, seed, 20_000 + course_id, split))
    if course == "grasp":
        roster = [Task(name) for name in OBJECTS]
    else:
        roster = [Task(*pair) for pair in STACK_CASES] + [Task(name, "blue_zone") for name in OBJECTS]
    tasks = [roster[int(i)] for i in rng.permutation(np.resize(np.arange(len(roster)), max(count, len(roster))))[:count]]
    outcomes = []
    for i, task in enumerate(tasks):
        layout = seeds(batch * count + i, seed, 21_000 + course_id, split)
        info, _, _ = evaluate_episode(env, layout, lambda obs: model.predict(obs, deterministic=deterministic)[0], task)
        outcomes.append(info)
    return {"mean_return": float(np.mean([r["return"] for r in outcomes])),
            "success_rate": float(np.mean([r["success"] for r in outcomes])),
            "by_task": {kind: {"episodes": sum(r["task"] == kind for r in outcomes),
                               "success": sum(r["task"] == kind and r["success"] for r in outcomes)}
                        for kind in sorted({r["task"] for r in outcomes})},
            "failures": dict(Counter(r["failure"] for r in outcomes if not r["success"])),
            "episodes": outcomes}


def save_ppo_plot(destination, course, history, training):
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    if training:
        x = np.asarray([row["episode"] for row in training])
        returns = np.asarray([row["return"] for row in training])
        ax.plot(x, returns, linewidth=0.95, color="#32679c", label="Raw training episode return")
        if len(x) >= REWARD_WINDOW:
            rolling = np.convolve(returns, np.ones(REWARD_WINDOW) / REWARD_WINDOW, "valid")
            ax.plot(x[REWARD_WINDOW - 1:], rolling, linewidth=1.8, color="#e58932",
                    label=f"Trailing mean ({REWARD_WINDOW} episodes)")
        ax.legend()
    ax.set(title=f"PPO Training Rewards — {COURSE_TITLES[course]}", xlabel="Completed training episodes",
           ylabel="Undiscounted episode return")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.25)
    fig.savefig(destination / "training_rewards.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
    axes[0].plot([r["iteration"] for r in history], [r["mean_return"] for r in history], "o-")
    axes[1].plot([r["iteration"] for r in history], [r["success_rate"] for r in history], "o-", label="Overall")
    if course == "place":
        for task in ("zone", "stack"):
            rows = [r for r in history if task in r["by_task"]]
            rates = [r["by_task"][task]["success"] / r["by_task"][task]["episodes"] for r in rows]
            axes[1].plot([r["iteration"] for r in rows], rates, "o--", label=task.capitalize())
        axes[1].legend()
    axes[0].set(ylabel="Mean raw return", title=f"PPO Validation — {COURSE_TITLES[course]}")
    axes[1].set(ylabel="Success rate", xlabel="PPO update", ylim=(-0.02, 1.02))
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.savefig(destination / "validation.png", dpi=150)
    plt.close(fig)


def reward_spread(history):
    trained = [row["mean_return"] for row in history if row["iteration"] > 0]
    return float(np.ptp(trained[-REWARD_WINDOW:])) if len(trained) >= REWARD_WINDOW else None


def meets_success_target(score, course):
    if course == "place" and any(
        name not in score["by_task"] or score["by_task"][name]["success"] / score["by_task"][name]["episodes"] < 0.8
        for name in ("zone", "stack")
    ):
        return False
    return score["success_rate"] >= 0.8


def validation_plateau(history, course, tolerance):
    spread = reward_spread(history)
    if tolerance is None or spread is None or spread > tolerance:
        return False
    return course != "grasp" or all(meets_success_target(row, course) for row in history[-REWARD_WINDOW:])


def checkpoint_rank(score, course):
    overall = (score["success_rate"], score["mean_return"])
    if course == "place":
        groups = score["by_task"]
        weakest = min(groups[k]["success"] / groups[k]["episodes"] if k in groups else 0.
                      for k in ("zone", "stack"))
        return (weakest, *overall)
    return overall


def train(args):
    adjacent = args.init.with_name("config.yaml")
    cfg = load_config(args.config or (adjacent if adjacent.is_file() else None))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = CurriculumEnv(cfg, course=args.course)
    probe = CurriculumEnv(cfg, course=args.course)
    training, history = [], []
    best_key = selected = None
    stop_reason = "episode_budget"
    checkpoint = args.out / "checkpoint.zip"
    last_checkpoint = args.out / "last_checkpoint.zip"
    candidates = TemporaryDirectory(dir=args.out, prefix=".ppo-training-")
    candidate = Path(candidates.name) / checkpoint.name
    refinement_iteration = None
    try:
        protected = args.course == "place"
        initial = PPO.load(args.init, device="cpu")
        policy = type(initial.policy)
        if protected:
            policy = ResidualPlacementPolicy if isinstance(initial.policy, ResidualActorPolicy) else PlacementPolicy
        support_conditioned = protected and (args.support_conditioned_gripper or
                                              getattr(initial.policy, "support_conditioned_gripper", False))
        options = dict(initial.policy_kwargs)
        if protected:
            options["support_conditioned_gripper"] = support_conditioned
        model = make_model(env, args.seed, learning_rate=args.learning_rate, update_epochs=args.update_epochs,
                           policy=policy, policy_options=options)
        transfer_grasp = False
        if protected:
            state = initial.policy.state_dict()
            missing, unexpected = model.policy.load_state_dict(state, strict=False)
            if unexpected or any(not name.startswith("placement_") for name in missing):
                raise ValueError("Incompatible checkpoint for unified placement")
            transfer_grasp = bool(missing) or args.transfer_grasp
        else:
            if isinstance(initial.policy, PlacementPolicy):
                raise ValueError("抓取 PPO 需要 BC、Critic 或抓取权重")
            model.policy.load_state_dict(initial.policy.state_dict())
        del initial
        with torch.no_grad():
            if protected:
                if args.arm_std is not None:
                    model.policy.placement_log_std[:6].fill_(math.log(args.arm_std))
                if args.gripper_std is not None:
                    model.policy.placement_log_std[6].fill_(math.log(args.gripper_std))
                if transfer_grasp:
                    model.policy.log_std[:6].fill_(math.log(0.016))
                    model.policy.log_std[6].fill_(math.log(0.10))
            else:
                # 加载示教权重会带回 checkpoint 里的探索方差，这里按当前配方重新设置。
                set_action_std(model.policy, args.arm_std, args.gripper_std)
        # 抓取阶段固定使用 256 宽残差 actor 与残差 critic，避免静默退回 128 MLP。
        if not protected and (not isinstance(model.policy, ResidualActorPolicy)
                              or not getattr(model.policy, "residual_critic", False)
                              or model.policy.action_net.in_features != 256
                              or model.policy.value_net.in_features != 256):
            raise ValueError("抓取 PPO 要求 256 宽残差 actor 与 critic，请用 train_bc.py / train_critic.py 重新生成起始权重")
        # PPO 构造时的参数初始化会消耗全局随机流；复位后同一个 --seed 才能复现已验收的配方。
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model.set_logger(configure(format_strings=[]))
        save_json(args.out / "run.json", {
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "initial_checkpoint_sha256": hashlib.sha256(args.init.read_bytes()).hexdigest() if args.init else None,
            "scenarios_per_iteration": 1, "optimizer_calls_per_iteration": 1, "gamma": model.gamma,
            "consecutive_training_targets": "pick_and_destination_change",
            "reward_average_window": REWARD_WINDOW,
            "plateau_evaluation_batches": REWARD_WINDOW,
            "action_std": model.policy.log_std.exp().detach().tolist(), "target_kl": model.target_kl,
            "clip_range": model.clip_range(1), "protected_grasp_actor": protected,
            "support_conditioned_gripper": support_conditioned,
            "transferred_grasp_actor": transfer_grasp,
            "optimizer_reinitialized": True,
            "policy": type(model.policy).__name__,
            "actor_width": model.policy.action_net.in_features,
            "critic_width": model.policy.value_net.in_features,
            "placement_action_std": (
                model.policy.placement_log_std.exp().detach().tolist() if protected else None
            ),
        })
        with (args.out / "training_episodes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=EPISODE_FIELDS)
            writer.writeheader()
            previous_task = None
            warmup_updates = args.gripper_warmup
            if warmup_updates is None:
                warmup_updates = 0
            for iteration in range(args.episodes + 1):
                if iteration:
                    layout = seeds(iteration - 1, args.seed, 10_000 + COURSES.index(args.course), "train")
                    result = optimize_episode(model, env, layout, previous_task,
                                              warmup=not protected and iteration <= warmup_updates,
                                              near_grasp=(args.course == "grasp" and iteration <= args.near_grasp_episodes
                                                          and iteration % 2 == 0))
                    previous_task = env.task
                    row = {k: result[k] for k in EPISODE_FIELDS if k in result}
                    row.update(episode=iteration, iteration=iteration, step=model.num_timesteps)
                    training.append(row)
                    writer.writerow({**row, "initial": json.dumps(row["initial"]),
                                     "reward_terms": json.dumps(row["reward_terms"])})
                    stream.flush()
                if iteration % args.eval_every == 0 or iteration == args.episodes:
                    score = evaluate(probe, args.course, model, args.seed, "validation", args.evaluation,
                                     batch=0 if args.paired_validation else len(history))
                    history.append({"iteration": iteration, "step": model.num_timesteps, **score})
                    if (args.refine_after_success is not None and refinement_iteration is None
                            and score["success_rate"] >= args.refine_after_success):
                        refinement_iteration = iteration
                        model.learning_rate = min(args.learning_rate, 0.000035)
                        model.lr_schedule = FloatSchedule(model.learning_rate)
                        with torch.no_grad():
                            model.policy.log_std[:6].clamp_(max=math.log(0.028))
                            model.policy.log_std[6].clamp_(max=math.log(0.25))
                        print(f"[精调] 第 {iteration} 轮后，学习率 {model.learning_rate:g}，"
                              "探索标准差上限 0.028 / 0.25", flush=True)
                    key = checkpoint_rank(score, args.course)
                    if best_key is None or key > best_key:
                        best_key, selected = key, iteration
                        save_checkpoint(model, candidate)
                    if iteration:
                        save_checkpoint(model, last_checkpoint)
                    print(f"{args.course} iteration {iteration}: "
                          f"validation {score['success_rate']:.0%}, return {score['mean_return']:.3f}", flush=True)
                    save_json(args.out / "validation_metrics.json", history)
                    save_ppo_plot(args.out, args.course, history, training)
                    if iteration >= args.min_episodes and validation_plateau(
                        history, args.course, args.plateau_tolerance
                    ):
                        stop_reason = "validation_reward_plateau"
                        break
        model.set_parameters(candidate)
        test = evaluate(probe, args.course, model, args.seed, "test", args.evaluation)
        validation_batches = history[:1] if args.paired_validation else history
        all_seeds = [r["layout_seed"] for r in training] + [
            r["seed"] for batch in [*validation_batches, test] for r in batch["episodes"]]
        if len(all_seeds) != len(set(all_seeds)):
            raise RuntimeError("Reused episode seed")
        target_met = meets_success_target(test, args.course)
        publish = args.course != "grasp" or target_met
        save_json(args.out / "test_results.json", {"selected_iteration": selected,
                  "completed_training_episodes": len(training), "unique_layout_seeds": len(all_seeds),
                  "stop_reason": stop_reason, "reward_plateau": stop_reason == "validation_reward_plateau",
                  "last_validation_return_spread": reward_spread(history),
                  "refinement_iteration": refinement_iteration,
                  "test_success_target_met": target_met, "checkpoint_published": publish,
                  "converged": stop_reason == "validation_reward_plateau" and target_met,
                  "test": test})
        print(f"[结束] {len(training)} 轮 ({stop_reason})，最佳第 {selected} 轮，"
              f"独立测试成功率 {test['success_rate']:.0%}", flush=True)
        if publish:
            candidate.replace(checkpoint)
            print(f"[最佳权重] {checkpoint}", flush=True)
        else:
            if args.retain_candidate:
                candidate.replace(args.out / "candidate_checkpoint.zip")
            print("[权重] 抓取独立测试未达到 80%，保留已有正式权重。", flush=True)
        print(f"[最近验证点权重] {last_checkpoint}", flush=True)
    finally:
        candidates.cleanup()
        probe.close()
        env.close()
    return 0


def run_course(course, description, argv=None, *, defaults):
    p = argparse.ArgumentParser(description=description)
    p.set_defaults(course=course, transfer_grasp=False, support_conditioned_gripper=False,
                   gripper_warmup=None, near_grasp_episodes=120, refine_after_success=None)
    p.add_argument("--out", type=Path, help="产物目录，默认覆盖对应阶段的同名训练文件")
    p.add_argument("--config", type=Path)
    initial_stage = "critic" if course == "grasp" else "ppo_grasp"
    p.add_argument("--init", type=Path, default=ARTIFACTS / initial_stage / "checkpoint.zip")
    if course == "place":
        p.add_argument("--transfer-grasp", action="store_true",
                       help="Reduce grasp exploration when transferring a grasp PPO actor")
        p.add_argument("--support-conditioned-gripper", action="store_true",
                       help="Reduce placement gripper action amplitude off the support")
    else:
        p.add_argument("--gripper-warmup", type=int, help="Warmup updates for the gripper and critic (default: 70)")
        p.add_argument("--near-grasp-episodes", type=int, help="Interleave near-grasp resets during warmup")
        p.add_argument("--refine-after-success", type=float, help="达到验证成功率后降低学习率及探索噪声")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--learning-rate", type=float, default=0.00015)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--arm-std", type=float, help="Initial Gaussian exploration scale for the six arm actions")
    p.add_argument("--gripper-std", type=float, help="Initial Gaussian exploration scale for the gripper")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--evaluation", type=int, default=16)
    p.add_argument("--plateau-tolerance", type=float, default=2.,
                   help="Maximum range of the last five trained validation returns for early stopping")
    p.add_argument("--min-episodes", type=int, default=150, help="Earliest update allowed to stop for a plateau")
    p.add_argument("--fixed-budget", action=argparse.BooleanOptionalAction, default=False,
                   help="跑满训练预算，关闭奖励平台早停")
    p.add_argument("--dry-run", action="store_true", help="只显示本次训练参数")
    p.add_argument("--paired-validation", action="store_true", help="各轮复用同一批随机抽取的验证场景")
    p.add_argument("--retain-candidate", action="store_true", help="另外保留未通过独立验收的实验候选")
    p.set_defaults(**defaults)
    args = p.parse_args(argv)
    if min(args.episodes, args.update_epochs, args.eval_every, args.evaluation) < 1:
        p.error("Training and evaluation budgets must be positive")
    if args.min_episodes < 1 or not math.isfinite(args.plateau_tolerance) or args.plateau_tolerance < 0:
        p.error("Plateau tolerance must be finite and nonnegative, and the minimum episode count must be positive")
    if args.fixed_budget:
        args.plateau_tolerance = None
    if args.near_grasp_episodes < 0 or (args.gripper_warmup is not None and args.gripper_warmup < 0):
        p.error("Warmup episode counts must be nonnegative")
    if any(std is not None and not 0 < std <= 1 for std in (args.arm_std, args.gripper_std)):
        p.error("Exploration standard deviations must be in (0, 1]")
    if not 0 < args.learning_rate <= 1:
        p.error("Learning rate must be in (0, 1]")
    if args.refine_after_success is not None and not 0 < args.refine_after_success <= 1:
        p.error("精调的验证成功率门槛必须在 (0, 1] 内")
    args.init = Path(args.init).expanduser().resolve()
    args.out = run_output(f"ppo_{course}", Path(args.out) if args.out else None)
    if not args.init.is_file():
        p.error(f"找不到起始权重 {args.init}")
    if args.out.exists() and not args.out.is_dir():
        p.error(f"输出路径不是目录 {args.out}")
    if args.seed is None:
        args.seed = int(np.random.SeedSequence().generate_state(1)[0])
    elif args.seed < 0:
        p.error("随机种子必须为非负整数")
    stop = ("跑满训练预算" if args.fixed_budget else f"至少 {args.min_episodes} 轮后，"
            f"最近 {REWARD_WINDOW} 批验证平均回报极差不超过 {args.plateau_tolerance:g} 时停止")
    if course == "grasp" and not args.fixed_budget:
        stop += "，且五批成功率各至少 80%"
    print(f"[PPO {COURSE_TITLES[course]}] 最多 {args.episodes} 轮，每 {args.eval_every} 轮验证 "
          f"{args.evaluation} 个场景，种子 {args.seed}\n[停止条件] {stop}"
          f"\n[起始权重] {args.init}\n[输出] {args.out}", flush=True)
    if args.dry_run:
        return 0
    torch.set_num_threads(1)
    return train(args)
