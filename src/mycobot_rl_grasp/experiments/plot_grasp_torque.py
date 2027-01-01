"""Plot paired full-task results, without counting a successful lift as a placement."""

import matplotlib
import numpy as np

from experiments import read_csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {
    "pd": "原 PD",
    "pd_g": "PD + 重力补偿",
    "prior": "空载力矩 PPO",
    "torque": "抓放微调力矩 PPO",
}
TASKS = {"grasp": "抓取并持物回位", "zone": "蓝区放置", "stack": "方块叠放"}
COLORS = ["#516986", "#198277", "#9471B9", "#CD571F"]
INK = "#172F48"


def plot(folder, image):
    rows = read_csv(folder / "summary.csv")
    stats = {(r["task"], r["method"], r["load"]): r for r in rows}
    totals = {int(r["total"]) for r in rows if r["load"] == "all"}
    if totals != {24}:
        raise ValueError("Expected 12 layouts at two masses per task")
    with plt.rc_context({"font.family": ["DejaVu Sans", "Droid Sans Fallback"], "font.size": 12}):
        fig, ax = plt.subplots(figsize=(14.5, 7.6))
        fig.subplots_adjust(left=0.073, right=0.975, bottom=0.215, top=0.74)
        fig.text(
            0.052,
            0.90,
            "myCobot   /   抓取、放置与叠放成功率",
            fontsize=22,
            color=INK,
            weight="bold",
        )
        fig.text(
            0.052,
            0.835,
            "MuJoCo    ·    同一上层抓放策略    ·    每项任务 12 个布局 × 原质量与 1.5 倍质量    ·    每种控制方式共 72 回合",
            color="#516986",
        )
        x = np.arange(len(TASKS))
        for i, (mode, label) in enumerate(NAMES.items()):
            counts = np.array([int(stats[t, mode, "all"]["success"]) for t in TASKS])
            bars = ax.bar(
                x + (i - 1.5) * 0.205, counts / 24 * 100, width=0.183, color=COLORS[i], label=label
            )
            for b, k in zip(bars, counts):
                p = b.get_x() + b.get_width() / 2
                ax.text(
                    p,
                    b.get_height() + 2,
                    f"{k/24:.1%}",
                    ha="center",
                    fontsize=11.5,
                    color=COLORS[i],
                    weight="bold",
                )
                if k:
                    ax.text(
                        p,
                        b.get_height() - 4,
                        f"{k}/24",
                        va="center",
                        ha="center",
                        color="white",
                        fontsize=10,
                    )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D9E4ED")
        ax.set(
            xticks=x,
            xticklabels=TASKS.values(),
            yticks=range(0, 101, 20),
            yticklabels=[str(k) + "%" for k in range(0, 101, 20)],
            ylim=(0, 113),
            xlim=(-0.525, 2.525),
        )
        ax.tick_params(length=0, pad=8, colors=INK)
        ax.spines[:].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.125), frameon=False, ncol=4)
        fig.text(
            0.052,
            0.096,
            "放置与叠放均需从抓取开始，完成持物搬运、释放、撤手和空爪回位。碰撞、掉落和超时均计失败。",
            color=INK,
            fontsize=11,
        )
        fig.text(
            0.052,
            0.05,
            "两组 PD 使用原线性插值。两组力矩 PPO 共用五次平滑参考，直接比较这两组可评估抓放微调的影响。",
            color="#516986",
            fontsize=11,
        )
        image.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(image, dpi=165)
        plt.close(fig)


if __name__ == "__main__":
    from mycobot_rl_grasp.control.torque import OUT

    plot(OUT, OUT / "12_grasp_task_success.png")
