"""Rebuild charts and paired summaries from a compare_motion.py output folder."""

import json
from pathlib import Path

import matplotlib

from experiments import read_csv, write_csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"pd": "PD", "pd_g": "PD + G", "ppo_pd": "PPO + PD"}
COLORS = ["#395D9F", "#008577", "#CD5B20"]
INK = "#152F48"
GREY = "#50677F"
FIELDS = ("j2_mae_deg", "joint_rmse_deg", "tcp_mm", "rotation_deg", "peak_speed_deg_s", "settle_s")


def summarize(rows):
    summaries = []
    groups = {}
    for task in dict.fromkeys(r["task"] for r in rows):
        batch = [r for r in rows if r["task"] == task]
        seeds = sorted({r["seed"] for r in batch})
        runs = {(r["seed"], r["method"]): r for r in batch}
        if len(runs) != len(batch) or len(batch) != len(seeds) * len(NAMES):
            raise ValueError("Incomplete or duplicated trial set")
        completed = [s for s in seeds if all(runs[s, m]["collision"] == "0" for m in NAMES)]
        settled = [s for s in completed if all(runs[s, m]["settled"] == "1" for m in NAMES)]
        for m in NAMES:
            stats = dict(
                task=task,
                method=m,
                n=len(seeds),
                collisions=sum(int(runs[s, m]["collision"]) for s in seeds),
                settled=sum(int(runs[s, m]["settled"]) for s in seeds),
                n_paired=len(completed),
                n_paired_settled=len(settled),
            )
            for cutoff in (1, 2):
                stats[f"settled_{cutoff}mm"] = sum(
                    runs[s, m]["settled"] == "1" and runs[s, m]["tail_max_mm"] <= cutoff
                    for s in seeds
                )
            for field in FIELDS:
                sample = settled if field == "settle_s" else completed
                values = np.array([float(runs[s, m][field]) for s in sample])
                groups[task, m, field] = values
                stats["mean_" + field] = values.mean() if len(values) else ""
                stats["sd_" + field] = values.std(ddof=1) if len(values) > 1 else ""
            summaries.append(stats)
    return summaries, groups


def canvas(title, note, panels):
    fig, axes = plt.subplots(1, panels, figsize=(14, 5.85))
    fig.subplots_adjust(left=0.063, right=0.975, wspace=0.26, bottom=0.21, top=0.725)
    fig.text(0.05, 0.893, title, fontsize=21, color=INK, weight="bold")
    fig.text(0.05, 0.818, note, color=GREY, fontsize=12)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DBE5EB", lw=1.0)
        ax.tick_params(length=0, pad=7, colors=GREY)
    return fig, axes


def example(out, traces):
    fig, (a, b) = canvas(
        "第二关节到 30°   /   实际角度与到位偏差",
        "myCobot 280 M5    ·    其他五轴保持原目标    ·    PD 两组使用 2 s 五次轨迹    ·    PPO 使用现有抓取权重",
        2,
    )
    a.set_title("全程角度  (°)", loc="left")
    b.set_title("局部放大    实际角度 − 30°  (°)", loc="left")
    a.axhline(30, color=GREY, lw=1.3, ls=":")
    b.axhline(0, color=GREY, lw=1.3, ls=":")
    for i, (m, name) in enumerate(NAMES.items()):
        x = traces["example_31201_" + m]
        q = np.rad2deg(x[:, 2])
        style = dict(color=COLORS[i], lw=2.5, ls=["-", "--", "-"][i])
        a.plot(x[:, 0], q, label=name, **style)
        b.plot(x[:, 0], q - 30, **style)
        if x[-1, 0] >= 3:
            b.scatter(3, q[-1] - 30, s=32, color=COLORS[i])
            b.text(
                3.035,
                q[-1] - 30,
                bbox=dict(facecolor="white", edgecolor="none", pad=1),
                s=f"{q[-1]:.4f}°",
                va="center",
                color=COLORS[i],
                weight="bold",
            )
    a.set(xlim=(0, 3), ylim=(29, 39.5), xlabel="时间  (s)")
    a.legend(frameon=False, loc="upper right")
    b.set(
        xlim=(1.8, 3.34), xticks=np.arange(1.8, 3.05, 0.2), ylim=(-0.25, 0.19), xlabel="时间  (s)"
    )
    fig.text(
        0.05,
        0.042,
        "单次仿真示例    ·    右图标注 3 s 时的实际角度    ·    PD + G 为重力前馈补偿，PPO + PD 由策略给出关节增量",
        color=GREY,
    )
    fig.savefig(out / "01_joint_30deg.png", dpi=165)
    plt.close(fig)


def distributions(out, groups, count):
    fig, axes = canvas(
        "运动控制对照   /   定角精度与预抓取到位表现",
        f"每项 {count} 组配对初态    ·    圆点为单次结果，横线和数字为均值    ·    三组均使用同一套底层 PD 伺服",
        3,
    )
    metrics = [
        ("j2", "j2_mae_deg", "J2 定角绝对误差  (°)", 4),
        ("approach", "tcp_mm", "预抓取末端位置误差  (mm)", 3),
        ("approach_rate", "settle_s", "按指令速度上限规划的到位时间  (s)", 4),
    ]
    for ax, (task, field, title, digits) in zip(axes, metrics):
        ax.set_title(title, loc="left", fontsize=12)
        top = (
            max(
                (v.max() for (t, m, f), v in groups.items() if t == task and f == field and len(v)),
                default=1,
            )
            or 1
        )
        for i, m in enumerate(NAMES):
            v = groups[task, m, field]
            if len(v):
                ax.scatter(
                    i + np.random.default_rng(7).uniform(-0.14, 0.14, len(v)),
                    v,
                    color=COLORS[i],
                    alpha=0.54,
                    s=28,
                    edgecolor="none",
                )
                ax.hlines(v.mean(), i - 0.24, i + 0.24, color=COLORS[i], lw=3)
                ax.text(
                    i,
                    v.max() + 0.055 * top,
                    f"{v.mean():.{digits}f}",
                    ha="center",
                    color=COLORS[i],
                    weight="bold",
                )
            else:
                ax.text(i, 0.4 * top, "无配对", ha="center")
        ax.set(
            xticks=range(3),
            xticklabels=NAMES.values(),
            xlim=(-0.48, 2.48),
            ylim=(-0.035 * top, 1.23 * top),
        )
        ax.text(
            0.5,
            -0.215,
            f"有效配对  {len(v)} / {count}",
            ha="center",
            transform=ax.transAxes,
            color=GREY,
            fontsize=10,
        )
    fig.text(
        0.05,
        0.04,
        "前两图取末 10 个采样点，PD 轨迹时长 2 s。右图按 2 rad/s 规划五次轨迹，到位要求位置、姿态、关节速度同时达标并保持。",
        color=GREY,
    )
    fig.savefig(out / "02_motion_comparison.png", dpi=165)
    plt.close(fig)


def report(out):
    params = json.loads((out / "run.json").read_text())
    rows = read_csv(out / "cases.csv")
    if len(rows) != 3 * (1 + 3 * params["count"]):
        raise ValueError("Run incomplete. Wait for compare_motion.py to finish.")
    with np.load(out / "traces.npz") as traces:
        for r in rows:
            trace = traces[f"{r['task']}_{r['seed']}_{r['method']}"]
            r["tail_max_mm"] = trace[-params["tail_samples"] :, 19].max()
    summary, groups = summarize(rows)
    write_csv(out / "summary.csv", summary)
    with plt.rc_context(
        {
            "font.family": ["DejaVu Sans", "Droid Sans Fallback"],
            "font.size": 11,
            "axes.titlepad": 12,
            "axes.titlecolor": INK,
            "axes.labelcolor": GREY,
        }
    ):
        with np.load(out / "traces.npz") as traces:
            example(out, traces)
        distributions(out, groups, params["count"])
    print("Results saved to", out)


if __name__ == "__main__":
    import sys

    report(Path(sys.argv[1]))
