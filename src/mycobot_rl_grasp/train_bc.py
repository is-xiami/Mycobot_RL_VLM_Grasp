"""训练 BC，只学习空载六轴移动和姿态调整。"""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from mycobot_rl_grasp import ARTIFACTS, load_config
from mycobot_rl_grasp.collect_demonstrations import load_dataset, observation, reset_reaching, save_json, seeds
from mycobot_rl_grasp.env.curriculum import CurriculumEnv
from mycobot_rl_grasp.env.reach_pose import ReachPoseEnv
from mycobot_rl_grasp.residual_actor import ResidualActorPolicy
from mycobot_rl_grasp.training_common import fit, make_model, run_output
from stable_baselines3 import PPO


# 直接点运行时使用这里的参数。命令行参数可以临时覆盖它们。
DEMONSTRATIONS = ARTIFACTS / "bc/demonstrations"
INITIAL_CHECKPOINT = None  # 从头训练。续训可改成 ARTIFACTS / "bc/checkpoint.zip" 或某次训练的 checkpoint.zip。
OUTPUT_DIR = ARTIFACTS / "bc"  # 每次运行覆盖该目录下同名训练文件，保留 demonstrations/。
MAX_EPOCHS = 200
RESIDUAL_ACTOR = True      # 从头训练时使用 256 宽残差 Actor。续训沿用权重中的结构。
RESIDUAL_CRITIC = True     # 默认同时创建 256 宽残差 Critic，后续由 train_critic.py 拟合。
EARLY_STOP_PATIENCE = 20   # 验证损失连续多少轮无明显改善时停止。0 表示跑满 MAX_EPOCHS。
MIN_VALIDATION_IMPROVEMENT = 0.00001
LEARNING_RATE = 0.0007
TEST_ROLLOUTS = 24
SEED = 41


def evaluate_reaching(cfg, data, model, seed, count):
    rng = np.random.default_rng(seeds(0, seed, 911, "test"))
    env = ReachPoseEnv(cfg, data / "empty_scene.xml")
    results = []
    try:
        for _ in range(count):
            obs, feasible, _ = reset_reaching(env, rng)
            if feasible:
                while True:
                    action = model.predict(obs, deterministic=True)[0]
                    raw, done, info = env.step(action)
                    if done:
                        break
                    obs = observation(raw, env.steps)
            else:
                info = {"success": False, "failure": "unreachable"}
            results.append(info)
    finally:
        env.close()
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEMONSTRATIONS)
    parser.add_argument("--init", type=Path, default=INITIAL_CHECKPOINT, help="从此 BC 权重继续训练")
    architecture = parser.add_mutually_exclusive_group()
    architecture.add_argument("--residual-actor", action=argparse.BooleanOptionalAction, default=RESIDUAL_ACTOR,
                              help="新建带残差连接的 256 宽 Actor")
    architecture.add_argument("--wide-actor", action="store_true", help="新建普通 256 宽 Actor，用于对照")
    parser.add_argument("--residual-critic", action=argparse.BooleanOptionalAction, default=RESIDUAL_CRITIC,
                        help="新建残差 Actor 时，也创建 256 宽残差 Critic")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    parser.add_argument("--min-delta", type=float, default=MIN_VALIDATION_IMPROVEMENT)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--evaluation", type=int, default=TEST_ROLLOUTS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true", help="只显示本次训练参数")
    args = parser.parse_args(argv)
    if min(args.epochs, args.evaluation) < 1:
        parser.error("训练轮数和评估回合数必须为正数")
    if args.patience < 0 or not 0 <= args.min_delta < math.inf or not 0 < args.learning_rate < math.inf:
        parser.error("检查 patience、min-delta 和 learning-rate 的取值")
    args.data = Path(args.data).expanduser().resolve()
    args.init = Path(args.init).expanduser().resolve() if args.init else None
    args.out = run_output("bc", Path(args.out) if args.out else None)
    if not (args.data / "trajectories.npz").is_file():
        parser.error(f"找不到示教数据 {args.data / 'trajectories.npz'}")
    if args.init is not None and not args.init.is_file():
        parser.error(f"找不到 BC 权重 {args.init}")
    if args.init is not None and args.wide_actor:
        parser.error("续训时自动沿用起始权重的网络结构，请省略 --wide-actor")
    if args.out.exists() and not args.out.is_dir():
        parser.error(f"输出路径不是目录 {args.out}")
    print(f"[BC] 最多 {args.epochs} 轮，早停耐心 {args.patience}，最小改善 {args.min_delta:g}"
          f"\n[示教] {args.data}\n[起始权重] {args.init or '从头训练'}\n[输出] {args.out}", flush=True)
    if args.dry_run:
        return 0
    initial_sha = hashlib.sha256(args.init.read_bytes()).hexdigest() if args.init else None
    torch.set_num_threads(1)
    cfg = load_config(args.config or args.data / "config.yaml")
    arrays, splits = load_dataset(args.data, "reach")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = CurriculumEnv(cfg)
    try:
        initial = PPO.load(args.init, device="cpu") if args.init else None
        policy = type(initial.policy) if initial else (ResidualActorPolicy if args.residual_actor else "MlpPolicy")
        options = initial.policy_kwargs if initial else {}
        if initial is None and args.residual_actor:
            options = {"residual_critic": args.residual_critic}
        if args.wide_actor:
            policy = "MlpPolicy"
            options = {"net_arch": {"pi": [256, 256], "vf": [128, 128]}}
        model = make_model(env, args.seed, policy=policy, policy_options=options)
        if initial is None and args.residual_actor and not args.residual_critic:
            print("[结构] 警告：本次新建的是 128 MLP critic 兼容结构，后续抓取训练会拒绝加载", flush=True)
        if initial:
            model.policy.load_state_dict(initial.policy.state_dict())
        fit(model, arrays, splits, args.out, args.epochs, args.seed,
            patience=args.patience, min_delta=args.min_delta, learning_rate=args.learning_rate)
        save_json(args.out / "closed_loop_test.json",
                  evaluate_reaching(cfg, args.data, model, args.seed, args.evaluation))
        save_json(args.out / "run.json", {"stage": "bc", "seed": args.seed, "epochs": args.epochs,
                  "patience": args.patience, "min_delta": args.min_delta, "learning_rate": args.learning_rate,
                  "policy": type(model.policy).__name__, "actor_width": model.policy.action_net.in_features,
                  "critic_width": model.policy.value_net.in_features,
                  "data": str(args.data),
                  "initial_checkpoint": str(args.init) if args.init else None,
                  "initial_sha256": initial_sha})
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
