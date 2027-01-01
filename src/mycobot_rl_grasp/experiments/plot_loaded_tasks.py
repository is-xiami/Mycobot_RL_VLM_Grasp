"""Presentation plots for the loaded motion and final-policy task evaluations."""

import matplotlib

from experiments import read_csv

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from experiments.loaded_motion import METHODS, matched
from mycobot_rl_grasp import PKG_ROOT

IMAGES = PKG_ROOT / "images"
INK, MUTED, LIGHT = "#11314A", "#45637B", "#E9F0F5"
PALETTE = ("#42689E", "#138477", "#CC5A25")
LABELS = ("原 PD", "PD + 重力补偿", "力矩 PPO")
OBJECTS = {"apple": "苹果", "cube_red": "红方块", "cube_green": "绿方块", "cube_blue": "蓝方块"}
TASKS = {
    "home_apple": "苹果 · 抓取并持物回位",
    "home_cube": "方块 · 抓取并持物回位",
    "zone_apple": "苹果 · 放入蓝区并回位",
    "zone_cube": "方块 · 放入蓝区并回位",
    "stack": "方块 · 叠放并回位",
}


def canvas(title, subtitle, height=7):
    fig = plt.figure(figsize=(13, height))
    fig.text(0.05, 0.898, title, color=INK, fontsize=23, weight="bold")
    fig.text(0.05, 0.831, subtitle, color=MUTED, fontsize=12.5)
    return fig


def finish(fig, file, note):
    fig.text(0.05, 0.052, note, fontsize=11.5, color=MUTED)
    fig.savefig(IMAGES / file, dpi=165)
    plt.close(fig)


def tasks(rows):
    for r in rows:
        if int(r["approach_steps"]) < 1:
            raise ValueError(f"Missing initial approach at seed {r['seed']}")
        if int(r["success"]):
            terminal = "held_return" if r["group"].startswith("home_") else "empty_return"
            if r["stage"] != terminal or not int(r[terminal + "_steps"]):
                raise ValueError(f"Missing return at seed {r['seed']}")
    fig = canvas(
        "从出发到回位的完整任务成功率",
        "最终双层 PPO    /    初始位空爪出发，接近、夹取、抬升和后续动作全部计入",
    )
    ax = fig.add_axes([0.245, 0.18, 0.635, 0.57])
    ax.set(xlim=(0, 100), ylim=(-0.6, 4.95), xticks=np.arange(0, 101, 20))
    ax.set_xticklabels([f"{v}%" for v in range(0, 101, 20)], color=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LIGHT)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=12, labelsize=12)
    yy = [4.4, 3.45, 2.2, 1.25, 0]
    ax.set_yticks(yy, list(TASKS.values()), color=INK, fontsize=13)
    for y, key in zip(yy, TASKS):
        group = [r for r in rows if r["group"] == key]
        k = sum(int(r["success"]) for r in group)
        rate = 100 * k / len(group)
        ax.barh(y, 100, height=0.62, color=LIGHT)
        ax.barh(y, rate, height=0.62, color=PALETTE[1])
        ax.text(
            rate - 1.6,
            y,
            f"{rate:.1f}%",
            va="center",
            ha="right",
            color="white",
            weight="bold",
            fontsize=13,
        )
        ax.text(102, y, f"{k} / {len(group)}", va="center", color=INK, fontsize=13, weight="bold")
    finish(
        fig,
        "12_grasp_task_success.png",
        "持物回位要求夹稳目标。蓝区放置和叠放还需放稳、松爪、撤离并空爪回位。方块统计合并红、绿、蓝三色。",
    )


def endpoint(rows, paired):
    fig = canvas(
        "持物到位后的 TCP 位置误差  ·  MuJoCo 仿真",
        "取最后 0.5 秒的平均距离。纵轴为毫米（对数刻度），圆点为单次结果，横线和标注为各组均值。",
    )
    ax = fig.add_axes([0.077, 0.19, 0.88, 0.535])
    x = np.arange(len(OBJECTS))
    labels = []
    ymin, ymax = np.inf, 0
    for i, (obj, label) in enumerate(OBJECTS.items()):
        group = [r for r in rows if r["pick"] == obj and r["seed"] in paired]
        labels.append(f"{label}   n = {len(group)//len(METHODS)}")
        for j, mode in enumerate(METHODS):
            errors = np.array([float(r["tcp_mm"]) for r in group if r["method"] == mode])
            center = i + (j - 1) * 0.242
            mean = errors.mean()
            peak = max(errors)
            ymin, ymax = min(ymin, min(errors)), max(ymax, peak)
            ax.hlines(mean, center - 0.103, center + 0.103, color=PALETTE[j], lw=3.2, zorder=4)
            ax.scatter(
                center + np.linspace(-0.075, 0.075, len(errors)),
                errors,
                s=24,
                alpha=0.65,
                color=PALETTE[j],
                edgecolor="white",
                lw=0.5,
                zorder=3,
            )
            ax.annotate(
                f"{mean:.4f}",
                (center, peak),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                weight="bold",
                color=PALETTE[j],
                fontsize=11.5,
            )
    ax.set_yscale("log")
    ax.set(xlim=(-0.52, 3.52), ylim=(max(1.0e-8, ymin * 0.65), ymax * 1.9))
    ticks = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xticks(x, labels, fontsize=12, color=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LIGHT)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, labelsize=12)
    fig.legend(
        handles=[Patch(fc=c, label=name) for c, name in zip(PALETTE, LABELS)],
        loc="center",
        bbox_to_anchor=(0.5, 0.77),
        ncol=3,
        frameon=False,
        fontsize=12,
    )
    finish(
        fig,
        "11_motion_tcp_error.png",
        f"仅统计三种控制方式都完成持物运动的 {len(paired)} 组配对样本。碰撞或掉落不参与误差统计。数值越小，定位越准。",
    )


def plot(folder):
    IMAGES.mkdir(exist_ok=True)
    rows = read_csv(folder / "motion.csv")
    sources = read_csv(folder / "sources.csv")
    paired = matched(sources, rows)
    with plt.rc_context(
        {
            "font.family": ["DejaVu Sans", "Droid Sans Fallback"],
            "font.size": 11,
            "text.color": INK,
            "ytick.color": MUTED,
        }
    ):
        endpoint(rows, paired)
        tasks(read_csv(folder / "tasks.csv"))
