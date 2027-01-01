"""训练 PPO 抓取、抬升并持物回位。"""

from mycobot_rl_grasp import ARTIFACTS
from mycobot_rl_grasp.ppo_training import run_course


# 默认从 Critic 阶段的权重开始。续训抓取时可改为 ppo_grasp/checkpoint.zip，并将两个预热参数设为 0。
SETTINGS = dict(
    init=ARTIFACTS / "critic/checkpoint.zip",
    out=ARTIFACTS / "ppo_grasp",  # 覆盖该目录的同名训练文件
    episodes=300,
    min_episodes=50,            # 至少训练多少轮才检查奖励平台
    eval_every=20,              # 每隔多少训练回合做一次验证
    evaluation=20,              # 单批验证以及最后独立测试的回合数
    plateau_tolerance=0.5,      # 最近五批验证平均回报的最大允许极差
    fixed_budget=False,         # True 表示跑满 episodes
    learning_rate=0.00015,      # 起步的探索阶段。已有抓取能力后可用较小学习率精调。
    refine_after_success=0.8,   # 验证达到 80% 后降低学习率和探索噪声。
    paired_validation=False,    # True 时复用随机抽取的验证布局，便于比较不同轮的表现。
    gripper_warmup=0,           # 0 表示从第一轮就联合训练七维动作
    near_grasp_episodes=120,    # 前 120 轮交替采样近目标初态
    seed=1212121005,            # residual256/ppo_grasp 对照实验使用的 PPO 种子
)


def main(argv=None):
    return run_course("grasp", __doc__, argv, defaults=SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
