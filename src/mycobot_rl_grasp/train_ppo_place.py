"""训练统一放置 PPO，蓝区和方块顶面共用一个策略。"""

from mycobot_rl_grasp import ARTIFACTS
from mycobot_rl_grasp.ppo_training import run_course


# 默认从已训练的抓取 PPO 权重开始。续训放置时可改为 ppo_place/checkpoint.zip。
SETTINGS = dict(
    init=ARTIFACTS / "ppo_grasp/checkpoint.zip",
    out=ARTIFACTS / "ppo_place",        # 覆盖该目录的同名训练文件
    episodes=300,
    min_episodes=50,                    # 至少训练多少轮才检查奖励平台
    eval_every=20,                      # 每隔多少训练回合做一次验证
    evaluation=20,                      # 单批验证以及最后独立测试的回合数
    plateau_tolerance=0.5,              # 最近五批验证平均回报的最大允许极差
    fixed_budget=False,                 # True 表示跑满 episodes
    learning_rate=0.00010,
    support_conditioned_gripper=True,
    seed=None,                          # 自动生成并记录；填整数可以复现
)


def main(argv=None):
    return run_course("place", __doc__, argv, defaults=SETTINGS)


if __name__ == "__main__":
    raise SystemExit(main())
