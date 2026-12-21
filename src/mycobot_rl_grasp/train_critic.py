"""冻结 BC 策略，采集随机抓取回合并拟合价值网络。"""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from mycobot_rl_grasp import ARTIFACTS, load_config
from mycobot_rl_grasp.collect_demonstrations import SPLITS, save_json, seeds
from mycobot_rl_grasp.env.curriculum import CurriculumEnv
from mycobot_rl_grasp.residual_actor import ResidualActorPolicy
from mycobot_rl_grasp.training_common import evaluate_episode, fit, make_model, run_output, set_action_std
from stable_baselines3 import PPO


# 初训从 BC 开始。续训时改成 artifacts/critic 或某次 critic 训练下的 checkpoint.zip。
INITIAL_CHECKPOINT = ARTIFACTS / "bc/checkpoint.zip"
OUTPUT_DIR = ARTIFACTS / "critic"  # 每次运行覆盖该目录下同名训练文件。
MAX_EPOCHS = 200
EARLY_STOP_PATIENCE = 20   # 验证损失连续多少轮无明显改善时停止。0 表示跑满 MAX_EPOCHS。
MIN_VALIDATION_IMPROVEMENT = 0.001
LEARNING_RATE = 0.001
TRAIN_ROLLOUTS = 48
EVAL_ROLLOUTS_PER_SPLIT = 9  # 验证集和测试集各多少个随机回合。
SEED = 41


def collect_value_targets(cfg, model, seed, counts, out):
    env = CurriculumEnv(cfg, course="grasp")
    rows, attempts, groups = [], [], {}
    try:
        for split, count in zip(SPLITS, counts):
            groups[split] = []
            for i in range(count):
                layout = seeds(i, seed, 615, split)
                info, states, rewards = evaluate_episode(
                    env, layout, lambda obs: model.predict(obs, deterministic=False)[0], record=True)
                episode = len(attempts)
                attempts.append(info)
                groups[split].append(episode)
                rows.extend((x, r, j == len(rewards) - 1, False, episode)
                            for j, (x, r) in enumerate(zip(states, rewards)))
            print(f"critic {split}: {count} frozen-policy episodes", flush=True)
    finally:
        env.close()
    arrays = {k: np.asarray(col) for k, col in
              zip(("obs", "reward", "terminated", "truncated", "episode"), zip(*rows))}
    np.savez_compressed(out / "rollouts.npz", **arrays)
    save_json(out / "manifest.json", {"splits": groups, "attempts": attempts})
    splits = {key: np.flatnonzero(np.isin(arrays["episode"], ids)) for key, ids in groups.items()}
    return arrays, splits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=INITIAL_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    parser.add_argument("--min-delta", type=float, default=MIN_VALIDATION_IMPROVEMENT)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--rollouts", type=int, default=TRAIN_ROLLOUTS, help="随机训练回合数")
    parser.add_argument("--evaluation", type=int, default=EVAL_ROLLOUTS_PER_SPLIT, help="验证集和测试集各自的回合数")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true", help="只显示本次训练参数")
    args = parser.parse_args(argv)
    holdout = args.evaluation if args.evaluation is not None else max(4, args.rollouts // 5)
    if min(args.epochs, args.rollouts, holdout) < 1:
        parser.error("训练轮数及各数据集回合数必须为正数")
    if args.patience < 0 or not 0 <= args.min_delta < math.inf or not 0 < args.learning_rate < math.inf:
        parser.error("检查 patience、min-delta 和 learning-rate 的取值")
    args.init = Path(args.init).expanduser().resolve()
    args.out = run_output("critic", Path(args.out) if args.out else None)
    if not args.init.is_file():
        parser.error(f"找不到 BC 或 Critic 起始权重 {args.init}")
    if args.out.exists() and not args.out.is_dir():
        parser.error(f"输出路径不是目录 {args.out}")
    print(f"[Critic] 最多 {args.epochs} 轮，早停耐心 {args.patience}，最小改善 {args.min_delta:g}"
          f"\n[采样] 训练 {args.rollouts}，验证 {holdout}，测试 {holdout}"
          f"\n[起始权重] {args.init}\n[输出] {args.out}", flush=True)
    if args.dry_run:
        return 0
    initial_sha = hashlib.sha256(args.init.read_bytes()).hexdigest()
    torch.set_num_threads(1)
    adjacent = args.init.with_name("config.yaml")
    if not adjacent.is_file():
        adjacent = args.init.parent / "demonstrations/config.yaml"
    cfg = load_config(args.config or (adjacent if adjacent.is_file() else None))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = CurriculumEnv(cfg)
    try:
        initial = PPO.load(args.init, device="cpu")
        model = make_model(env, args.seed, policy=type(initial.policy), policy_options=initial.policy_kwargs)
        model.policy.load_state_dict(initial.policy.state_dict())
        set_action_std(model.policy)
        # 价值网络必须是 256 宽残差 critic，与后续抓取 PPO 的结构要求保持一致。
        if (not isinstance(model.policy, ResidualActorPolicy)
                or not getattr(model.policy, "residual_critic", False)
                or model.policy.value_net.in_features != 256):
            raise ValueError("Critic 阶段要求 256 宽残差 actor 与 critic，请用 train_bc.py（默认配置）重新生成 BC 权重")
        arrays, splits = collect_value_targets(cfg, model, args.seed, (args.rollouts, holdout, holdout), args.out)
        fit(model, arrays, splits, args.out, args.epochs, args.seed, value=True,
            patience=args.patience, min_delta=args.min_delta, learning_rate=args.learning_rate)
        save_json(args.out / "run.json", {"stage": "critic", "seed": args.seed, "epochs": args.epochs,
                  "policy": type(model.policy).__name__, "critic_width": model.policy.value_net.in_features,
                  "rollouts": args.rollouts,
                  "evaluation": holdout, "initial_checkpoint": str(args.init),
                  "patience": args.patience, "min_delta": args.min_delta, "learning_rate": args.learning_rate,
                  "initial_sha256": initial_sha})
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
