"""Figures for the paired regression experiments. Called by momentum_steps.py."""
import csv
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from course_evidence import export, style, write_table, FIG, RESULT, TEAL, BLUE, RUST, GRAY, INK

CONDITIONS = (1, 16, 64)
RATES = (.03, .1, .3)


def trial_plot(trials):
    # Trials at neighboring updates share a trajectory. Each plotted point is one seed.
    # One common weight-decayed origin Z is used for each pair of line searches.
    gains = defaultdict(list)
    with (RESULT / "direction_linesearch_steps.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["step"]) >= 33:
                gain = (float(row["momentum_best_loss"]) - float(row["batch_best_loss"]))
                gains[int(row["condition"]), int(row["seed"])].append(
                    gain / float(row["loss_at_shrunken_weights"]))
    with (RESULT / "reverse_path_seeds.csv").open(newline="") as stream:
        reverse = {(int(r["condition"]), int(r["seed"])): float(r["relative_excess_mean"])
                   for r in csv.DictReader(stream)}
    assert gains.keys() == reverse.keys()
    wins = defaultdict(list)
    for row in trials:
        phase = "early" if int(row["step"]) <= 32 else "late"
        wins[int(row["condition"]), int(row["seed"]), phase].append(int(row["momentum_better"]))

    fig, (left, right) = plt.subplots(1, 2, figsize=(6.22, 2.73))
    fig.subplots_adjust(left=.108, right=.98, bottom=.22, top=.75, wspace=.44)
    fig.text(.105, .945, "a   等长试走时，动量赢了几步？", fontsize=9.5, va="center")
    fig.text(.624, .945, "b   各取最佳步长后的损失差", fontsize=9.5, va="center")
    left.set_ylabel("动量胜出步数（%）")
    right.set_ylabel("损失差 / 起点损失（%）")
    left.axhline(50, lw=.8, ls="--", color=GRAY)
    for ax in (left, right):
        ax.set_xticks(range(3), [str(k) for k in CONDITIONS])
        ax.set(xlim=(-.48, 2.48), xlabel="输入协方差条件数")
        ax.grid(axis="y", color="#E4E8E9", lw=.55)
    left.set(ylim=(-3, 56), yticks=[0, 10, 20, 30, 40, 50])
    right.set(ylim=(-1.6, 26.8), yticks=[0, 5, 10, 15, 20, 25])
    right.axhline(0, lw=.65, color=GRAY)
    output = []
    for i, k in enumerate(CONDITIONS):
        seeds = sorted(seed for condition, seed in gains if condition == k)
        assert len(seeds) == 12
        relative = []
        for seed in seeds:
            early = wins[k, seed, "early"]
            late = wins[k, seed, "late"]
            assert len(early) == 31 and len(late) == len(gains[k, seed]) == 64
            relative.append(np.mean(gains[k, seed]) * 100)
            output.append(dict(condition=k, seed=seed, early_wins=sum(early),
                               late_wins=sum(late), late_steps=len(late),
                               late_mean_relative_loss_gap=relative[-1] / 100))
        for phase, offset, color, marker in (("early", -.16, BLUE, "o"),
                                              ("late", .16, RUST, "s")):
            rates = [100 * np.mean(wins[k, seed, phase]) for seed in seeds]
            x = i + offset
            left.scatter(x + np.linspace(-.08, .08, len(seeds)), rates, s=12,
                         marker=marker, facecolors="white", edgecolors=color, lw=.7, zorder=3)
            left.plot([x-.10, x+.10], [np.median(rates)]*2, color=color, lw=2, zorder=4)
        for values, offset, color, marker in (
            (relative, -.16, TEAL, "o"),
            ([reverse[k,seed] * 100 for seed in seeds], .16, GRAY, "^"),
        ):
            x = i + offset
            right.scatter(x + np.linspace(-.085, .085, len(seeds)), values, s=13,
                          marker=marker, facecolors="white", edgecolors=color, lw=.75, zorder=3)
            right.plot([x-.12, x+.12], [np.median(values)]*2, color=color, lw=2, zorder=4)
    for start, groups in (
        (.105, (("o", BLUE, "第 2–32 步"), ("s", RUST, "第 33–96 步"))),
        (.624, (("o", TEAL, "有动量轨迹"), ("^", GRAY, "无动量轨迹"))),
    ):
        handles = [Line2D([], [], marker=m, linestyle="", markerfacecolor="white",
                          markeredgecolor=c, markersize=4, label=label)
                   for m, c, label in groups]
        fig.legend(handles=handles, loc="center left", fontsize=7.6, frameon=False,
                   bbox_to_anchor=(start,.837), ncol=2, handlelength=.85, borderaxespad=0,
                   columnspacing=.85, handletextpad=.3)
    write_table("direction_linesearch_seeds.csv", output)
    export(fig, "momentum_trials")


def endpoint_plot(ends):
    fig, axes = plt.subplots(1, 3, figsize=(158/25.4, 56/25.4), sharey=True)
    fig.subplots_adjust(left=.108, right=.985, bottom=.264, top=.835, wspace=.17)
    ticks = [.5, 1, 2, 4, 8, 16]
    for ax, condition in zip(axes, CONDITIONS):
        ax.set_title(f"条件数 {condition}", loc="left", fontsize=9.4, pad=6, color=INK)
        ax.set_yscale("log", base=2)
        ax.set_ylim(.415, 23.5)
        ax.set_yticks(ticks, ["0.5", "1", "2", "4", "8", "16"])
        ax.minorticks_off()
        ax.set(xlim=(-.48, 2.48), xticks=range(3), xticklabels=["0.03", "0.1", "0.3"])
        ax.tick_params(labelsize=8.5, length=2.4)
        ax.grid(axis="y", color="#E0E6E8", lw=.55)
        ax.axhline(1, color=GRAY, lw=.9, ls=(0, (4, 2)), zorder=2)
        for i, rate in enumerate(RATES):
            group = sorted((r for r in ends if int(r["condition"]) == condition
                            and float(r["rate"]) == rate), key=lambda r: int(r["seed"]))
            assert len({int(r["seed"]) for r in group}) == len(group) == 12
            ratios = np.array([float(r["paired_ratio"]) for r in group])
            risks = np.array([[float(r["risk_momentum"]), float(r["risk_batch"])] for r in group])
            np.testing.assert_allclose(ratios, risks[:, 0] / risks[:, 1])
            # Spread seeds laterally in their original order. The vertical position is exact.
            ax.scatter(i + np.linspace(-.22, .22, len(group)), ratios, s=10.5,
                       facecolors="white", edgecolors=TEAL, lw=.7, zorder=3)
            median = np.median(ratios)
            ax.plot([i-.25, i+.25], [median, median], color=INK,
                    lw=1.8, solid_capstyle="butt", zorder=4)
    axes[0].set_ylabel("终点超额风险比", fontsize=9)
    fig.supxlabel("峰值学习率", y=.035, fontsize=9)
    export(fig, "momentum_endpoints")


def figures(trials, ends):
    style()
    trial_plot(trials)
    endpoint_plot(ends)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    with (RESULT / "momentum_trials.csv").open(newline="") as source:
        trials = list(csv.DictReader(source))
    with (RESULT / "momentum_endpoints.csv").open(newline="") as source:
        endpoints = list(csv.DictReader(source))
    figures(trials, endpoints)
