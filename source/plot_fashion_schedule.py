"""Plot the initial paired learning curves and the held-out endpoints by schedule."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from plot_results import COPPER, GRAY, NAVY, RULE, TEAL, mean_and_interval, plt, style


ROOT = Path(__file__).resolve().parents[1]
STEPS = (0, 1000, 2000, 3600, 6000, 10000, 15000, 20000)
SEEDS = tuple(range(412201, 412206))
RATES = (.00125, .0025)
SCHEDULES = (3600, 20000)


def read_paired_differences(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    values = {(int(r["schedule_steps"]), float(r["lr"]), int(r["step"]), int(r["seed"])):
              float(r["validation_ce"]) for r in rows}
    if len(values) != len(rows) or set(values) != set(product(SCHEDULES, RATES, STEPS, SEEDS)):
        raise ValueError("Expected the two schedules and rates at all eight checkpoints for five paired seeds.")
    return {h: np.array([[values[h, RATES[0], t, s] - values[h, RATES[1], t, s]
                          for s in SEEDS] for t in STEPS]) for h in SCHEDULES}


def heldout_endpoints(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    seeds = tuple(range(621201, 621207))
    keys = {(int(r["seed"]), float(r["lr"]), int(r["schedule_steps"])):
            float(r["validation_ce"]) for r in rows}
    if (len(keys) != len(rows) or keys.keys() != set(product(seeds, RATES, SCHEDULES))
            or any(int(r["step"]) != 20000 for r in rows)):
        raise ValueError("Expected exactly four 20,000-step endpoints for each of six fresh seeds.")
    return {lr: np.array([[keys[seed, lr, h] for seed in seeds] for h in SCHEDULES])
            for lr in RATES}


def heldout_schedule_changes(path):
    return {lr: long - short for lr, (short, long) in heldout_endpoints(path).items()}


def plot(path, heldout_path, folder):
    differences = read_paired_differences(path)
    endpoints = heldout_endpoints(heldout_path)
    style()
    # Two equal-height panels answer different questions. Panel a uses the
    # first five seeds. Each thin line in panel b pairs two endpoints from one
    # new seed at fixed peak; connecting them does not imply a time trajectory.
    fig = plt.figure(figsize=(158/25.4, 65/25.4))
    trajectory = fig.add_axes([.104, .216, .345, .621])
    endpoint = fig.add_axes([.583, .216, .390, .621])
    x = np.asarray(STEPS)/1000
    styles = ((3600, TEAL, "-", "o", "短日程"), (20000, COPPER, "--", "s", "长日程"))
    for horizon, color, line, marker, label in styles:
        center, half = mean_and_interval(differences[horizon])
        trajectory.fill_between(x, center-half, center+half, fc=color, lw=0, alpha=.13)
        trajectory.plot(x, center, line, color=color, marker=marker, ms=3, mfc="white",
                        mec=color, mew=.7, lw=1.25, zorder=3, label=label)
    # The short schedule finishes annealing at 3,600 steps. Both runs continue.
    trajectory.axvline(SCHEDULES[0]/1000, color=GRAY, ls=(0, (2.3, 2.3)), lw=.70, zorder=1)
    trajectory.axhline(0, color=GRAY, lw=.7, zorder=1)
    trajectory.set(xlim=(-.40, 20.55), xticks=[0, 3.6, 10, 15, 20],
                   xticklabels=["0", "3.6", "10", "15", "20"],
                   ylim=(-.112, .108), yticks=[-.10, -.05, 0, .05, .10],
                   xlabel="更新步数（千步）", ylabel="交叉熵差（纳特/图）")
    trajectory.legend(loc="upper right", frameon=False, fontsize=7.7,
                      borderaxespad=.16, labelspacing=.22, handlelength=1.8)
    trajectory.set_title("a   训练中的损失差（小峰值减大峰值）", loc="left",
                         color=NAVY, fontsize=8.65, weight="bold", pad=8)

    pos = np.asarray([0., 1.])
    for lr, label in zip(RATES, ("小峰值", "大峰值")):
        pairs = endpoints[lr]
        offset = np.linspace(-.035, .035, pairs.shape[1])
        # Preserve the correspondence and ordering of seeds. Slight horizontal
        # separation keeps repeated observations legible at both ends.
        for shift, values in zip(offset, pairs.T):
            endpoint.plot(pos + shift, values, color="#9AA8AB",
                          lw=.67, marker="o", ms=2.75, mfc="white",
                          mec="#829196", mew=.57, zorder=2)
        means = np.mean(pairs, axis=1)
        endpoint.plot(pos, means, color=NAVY, lw=1.25, marker="o", ms=3.0,
                      mec=NAVY, mew=.60, zorder=3)
        endpoint.annotate(f"{means[0]:.3f}", (pos[0], means[0]), xytext=(-6.1,0),
                          textcoords="offset points", ha="right", va="center",
                          fontsize=7.5, color=NAVY)
        # Keep each peak label above its bundle of paired observations.
        mid = .46
        endpoint.annotate(label, (mid, means[0] + mid*(means[1]-means[0])),
                          xytext=(0, 10.5 if lr == RATES[1] else 8.5), textcoords="offset points",
                          ha="center", va="bottom", fontsize=7.65, color=NAVY)
        endpoint.annotate(f"{means[1]:.3f}", (pos[1], means[1]), xytext=(6.1,0),
                          textcoords="offset points", ha="left", va="center",
                          fontsize=7.65, color=NAVY)
    endpoint.set(xlim=(-.34, 1.34), ylim=(.262,.411), yticks=[.28,.32,.36,.40],
                 xticks=pos, xticklabels=["短日程","长日程"],
                 ylabel="验证交叉熵（纳特/图）")
    endpoint.tick_params(axis="x", length=0, pad=5)
    endpoint.set_title("b   同样训练两万步后的损失", loc="left",
                       color=NAVY, fontsize=8.65, weight="bold", pad=8)
    for ax in (trajectory, endpoint):
        ax.grid(axis="y", color=RULE, lw=.43)
        ax.set_axisbelow(True)
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(folder/f"fashion_schedule_paths.{extension}", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/fashion_schedule_trajectory.csv")
    parser.add_argument("--confirmation", type=Path,
                        default=ROOT / "results/fashion_schedule_confirm_runs.csv")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    plot(args.input, args.confirmation, args.figures)
