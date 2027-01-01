"""Generate the endpoint and training figures from the saved torque benchmark."""

import matplotlib
import numpy as np

from experiments import read_csv

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from experiments.torque_motion import IMAGES, MODES, OUT

COLORS = ["#355D9D", "#007F77", "#C6531E"]
NAMES = ["原 PD", "PD + 重力补偿", "独立 PPO 力矩控制"]
INK = "#17324D"
GREY = "#48647C"


def canvas(title, note, cols=1):
    fig, axes = plt.subplots(1, cols, figsize=(13, 6.4), squeeze=False)
    fig.subplots_adjust(left=0.077, right=0.966, bottom=0.205, top=0.735, wspace=0.23)
    fig.text(0.055, 0.896, title, color=INK, weight="bold", fontsize=22)
    fig.text(0.055, 0.823, note, color=GREY, fontsize=12)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=GREY)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE9EE")
    return fig, axes[0]


def endpoint(rows):
    failed = {r["seed"] for r in rows if int(r["collision"])}
    valid = [r for r in rows if r["seed"] not in failed]
    values = [np.array([float(r["tcp_mm"]) for r in valid if r["method"] == m]) for m in MODES]
    if not len(values[0]):
        raise ValueError("No completed paired trials")
    fig, (a, b) = canvas(
        "末端位置误差   /   预抓取保持阶段",
        f"myCobot 280 M5    ·    {len(values[0])} 组完整配对    ·    每次取最后 10 个采样点到目标位置的平均距离    ·    单位 mm",
        2,
    )
    a.set_title("每个圆点代表一个目标，横线为均值", loc="left")
    b.set_title("累计分布    误差不超过横轴数值的比例", loc="left")
    top = max(map(max, values))
    for i, v in enumerate(values):
        color = COLORS[i]
        a.scatter(
            i + np.random.default_rng(631).uniform(-0.2, 0.2, len(v)),
            v,
            s=26,
            color=color,
            alpha=0.48,
            edgecolors="none",
        )
        a.hlines(v.mean(), i - 0.28, i + 0.28, color=color, lw=3)
        a.text(
            i, max(v) + 0.05 * top, f"{v.mean():.3f} mm", color=color, weight="bold", ha="center"
        )
        b.step(
            np.r_[0, np.sort(v), top * 1.06],
            np.r_[np.arange(len(v) + 1) / len(v) * 100, 100],
            where="post",
            color=color,
            lw=2.4,
            label=NAMES[i],
            ls=["-", "-", "--"][i],
        )
    a.set(
        xticks=range(3),
        xticklabels=NAMES,
        xlim=(-0.5, 2.5),
        ylim=(0, top * 1.17),
        ylabel="末端位置误差  (mm)",
    )
    b.set(
        ylim=(-2, 104),
        xlim=(0, top * 1.06),
        yticks=range(0, 101, 20),
        yticklabels=[f"{v}%" for v in range(0, 101, 20)],
        xlabel="末端位置误差  (mm)",
    )
    b.legend(loc="lower right", frameon=False)
    fig.text(
        0.055,
        0.05,
        "误差以期望的工具中心点位置为基准，包含逆运动学残差。独立 PPO 在推理时直接输出六轴力矩。",
        color=GREY,
    )
    fig.savefig(IMAGES / "11_motion_tcp_error.png", dpi=180)
    plt.close(fig)


def training():
    rows = read_csv(OUT / "training.csv")
    fig, (a, b) = canvas(
        "PPO 训练记录   /   六轴力矩控制",
        "左图为带探索的训练回报与无探索的验证回报，右图为价值网络拟合误差。",
        2,
    )
    x = [int(r["update"]) for r in rows]
    a.plot(x, [float(r["mean_reward"]) for r in rows], label="训练", color=COLORS[0])
    val = [r for r in rows if r["validation_reward"]]
    a.plot(
        [int(r["update"]) for r in val],
        [float(r["validation_reward"]) for r in val],
        "o-",
        label="验证",
        color=COLORS[1],
    )
    a.legend(frameon=False)
    b.plot(x, [float(r["critic_mse"]) for r in rows], color=COLORS[2])
    a.set(xlabel="PPO 更新轮次", ylabel="平均回合回报")
    b.set(xlabel="PPO 更新轮次", ylabel="Critic MSE")
    fig.savefig(OUT / "training.png", dpi=150)
    plt.close(fig)


def plot():
    IMAGES.mkdir(exist_ok=True)
    with plt.rc_context(
        {
            "font.family": ["DejaVu Sans", "Droid Sans Fallback"],
            "font.size": 11,
            "axes.titlepad": 13,
            "axes.titlecolor": INK,
            "axes.labelcolor": GREY,
        }
    ):
        endpoint(read_csv(OUT / "cases.csv"))
        training()
    print("Presentation charts:", IMAGES)


if __name__ == "__main__":
    plot()
