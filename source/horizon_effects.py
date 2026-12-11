"""Recompute how the effect of halving Muon's rate changes across three budgets.

The 3,600- and 20,000-update experiments each give both rates the same batches.
The 10-second experiment times both rates on the same five confirmation seeds.
Intervals describe variation across paired training seeds on the fixed test set.
"""
import argparse
from pathlib import Path

import numpy as np

from plot_results import TEAL, COPPER, NAVY, GRAY, RULE, mean_and_interval, plt, style
from summarize_paired_time_rates import index, paired_records, read, save_csv, ROOT

BUDGETS = ("3600", "20000", "time")
LABELS = ("3 600 步", "20 000 步", "10 秒")
TASKS = {"mnist": "MNIST", "fashion": "Fashion-MNIST"}


def combine(ds, historical, timed, extended):
    short_path = historical / f"image_boundary_{ds}_steps_confirm.csv"
    short = index(read(short_path), ds, "steps")
    long = index(read(extended / f"long_step_rates_{ds}.csv"), ds, "steps")
    if short.keys() != long.keys():
        raise ValueError(f"Different seed/rate combinations for {ds}")
    rows = []
    for pair in paired_records(ds, historical, timed):
        seed = pair["seed"]
        sm, lg = long[seed, .00125], long[seed, .0025]
        for attr in ("initial_hash", "first_batch_hash"):
            if len({short[seed, .00125][attr], sm[attr], lg[attr]}) != 1:
                raise ValueError(f"Inconsistent {attr} for {ds}/{seed}")
        if {int(r["steps"]) for r in (sm, lg)} != {20000} or sm["batch_hash"] != lg["batch_hash"]:
            raise ValueError(f"Inconsistent long-horizon updates for {ds}/{seed}")
        rows.append(dict(dataset=ds, seed=seed, delta_3600=pair["fixed_delta"],
                         delta_20000=float(sm["test_ce"])-float(lg["test_ce"]),
                         delta_time=pair["timed_delta"]))
    return rows


def summarize(ds, rows):
    data = {k: np.array([r["delta_"+k] for r in rows]) for k in BUDGETS}
    effects = {**data, "20000_minus_3600": data["20000"]-data["3600"],
               "time_minus_3600": data["time"]-data["3600"],
               "time_minus_20000": data["time"]-data["20000"]}
    summary = []
    for contrast, values in effects.items():
        center, half = mean_and_interval(values)
        summary.append(dict(dataset=ds, contrast=contrast, n=len(values),
                            mean=float(center), lower95=float(center-half),
                            upper95=float(center+half), negative_pairs=int(sum(values < 0))))
    return summary


def plot(by_task, folder):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(158/25.4, 62/25.4), sharey=True)
    fig.subplots_adjust(left=.12, right=.98, bottom=.22, top=.78, wspace=.15)
    offsets = np.linspace(-.23, .08, 5)
    for ax, (ds, rows), color in zip(axes, by_task.items(), (TEAL, COPPER)):
        for j, key in enumerate(BUDGETS):
            values = np.array([r["delta_"+key] for r in rows])
            center, half = mean_and_interval(values)
            ax.scatter(j+offsets, values, s=16, fc="white", ec=color, lw=.8, zorder=3)
            ax.errorbar(j + .21, center, yerr=half, fmt="D", color=NAVY, ms=4, capsize=3.0,
                        capthick=1.05, elinewidth=1.05, zorder=4)
        ax.set_xlim(-.43, 2.43)
        ax.set_xticks(range(3), LABELS)
        ax.axhline(0, lw=.85, ls=(0,(3,2)), color=GRAY, zorder=2)
        ax.grid(axis="y", color=RULE, linewidth=.5)
        ax.set_axisbelow(True)
        ax.set_title(TASKS[ds], loc="left", color=NAVY, fontweight="bold", fontsize=10)
    axes[0].set_ylabel("测试交叉熵差（纳特/图）", fontsize=8.4)
    fig.text(.025, .96, "交叉熵差 = 0.00125 档 − 0.0025 档",
             ha="left", va="top", fontsize=8.1, color=NAVY)
    fig.text(.98, .96, "空心点为种子，菱形与竖线为均值及 95% 区间",
             ha="right", va="top", fontsize=8.1, color=NAVY)
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(folder / f"horizon_effects.{ext}", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("historical", "timed", "extended", "output"):
        parser.add_argument("--"+name, type=Path, default=ROOT/"results")
    parser.add_argument("--figures", type=Path, default=ROOT/"figures")
    args = parser.parse_args()
    dataset_rows = {ds: combine(ds, args.historical, args.timed, args.extended) for ds in TASKS}
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output/"horizon_effects_by_seed.csv", [r for rows in dataset_rows.values() for r in rows])
    save_csv(args.output/"horizon_effects_summary.csv", [r for ds, rows in dataset_rows.items()
                                                       for r in summarize(ds, rows)])
    plot(dataset_rows, args.figures)
