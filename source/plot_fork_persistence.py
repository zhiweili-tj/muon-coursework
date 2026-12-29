# coding: utf-8
"""Plot a single direction replacement at matched delays and at training step 96.

The source CSV averages nine paired relative differences within each seed at
each observation time. The terminal observation has three different delays.
An unbinned dot plot retains all 108 terminal relative differences at step 96.
Only the vertical position of each point is adjusted for legibility.
"""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from plot_results import COPPER, GRAY, NAVY, RULE, TEAL, plt, style

ROOT = Path(__file__).resolve().parents[1]
DELAYS = (1, 4, 16, 32)
CHECKPOINTS = tuple(str(h) for h in DELAYS) + ("final",)
SEEDS = tuple(range(392001, 392013))


def read_effects(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["stratum"] == "all" and r["level"] == "all"]
    gains = {(r["metric"], r["checkpoint"], int(r["seed"])): float(r["paired_gain_pct"])
             for r in rows}
    expected = set(product(("loss", "risk"), CHECKPOINTS, SEEDS))
    if (len(rows) != len(gains) or set(gains) != expected
            or any(int(r["n_forks"]) != 9 for r in rows)
            or not np.isfinite(list(gains.values())).all()):
        raise ValueError("Expected one finite, nine-fork mean per seed, time and metric.")
    return {metric: {ck: np.array([gains[metric, ck, s] for s in SEEDS]) for ck in CHECKPOINTS}
            for metric in ("loss", "risk")}


def terminal_differences(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["step"]) == 96]
    keys = [(int(r["seed"]), int(r["condition"]), int(r["fork"])) for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != set(product(SEEDS, (1, 16, 64), (33, 49, 65))):
        raise ValueError("Expected one terminal observation per seed, condition, and fork.")
    diff = np.array([float(r["loss_reference"])-float(r["loss_branch"]) for r in rows])
    if not np.all(np.isfinite(diff)):
        raise ValueError("Expected finite terminal losses.")
    refs = np.array([float(r["loss_reference"]) for r in rows])
    if np.any(refs <= 0):
        raise ValueError("Positive contemporaneous reference losses required.")
    return 100 * diff / refs


def pack_points(x, ax, spacing=4.55):
    """Keep measured x fixed. Find a free y for each symbol, in display points."""
    xpt = np.array(x) * ax.figure.get_figwidth() * ax.get_position().width * 72 / np.diff(ax.get_xlim())[0]
    packed = np.zeros(len(x))
    placed = []
    for i in np.argsort(xpt, kind="stable"):
        close = [j for j in placed if xpt[i]-xpt[j]<spacing]
        # Start at zero. Where it overlaps an existing circle, try tangencies.
        candidates = [0.]
        for j in close:
            dy = np.sqrt(max(0., spacing**2 - (xpt[i]-xpt[j])**2))
            candidates.extend([packed[j]-dy, packed[j]+dy])
        for y in sorted(candidates, key=lambda v:(abs(v),v)):
            if all((y-packed[j])**2 + (xpt[i]-xpt[j])**2 >= spacing**2-1e-7 for j in close):
                packed[i]=y
                break
        else:
            raise RuntimeError("Could not place terminal dot.")
        placed.append(i)
    return packed


def plot(path, folder, forks=None):
    effects = read_effects(path)
    raw = terminal_differences(forks or path.with_name("one_step_followup_forks.csv"))
    style()
    plt.rcParams.update({"pdf.fonttype":3, "svg.fonttype":"none", "svg.hashsalt":"muon-fork-v3"})
    fig=plt.figure(figsize=(158/25.4, 66/25.4))
    # The last column is a calendar endpoint with different delays since replacement.
    # It deliberately has no line or shared time axis with the left-hand series.
    left=fig.add_axes([.084,.245,.266,.546])
    end=fig.add_axes([.383,.245,.080,.546],sharey=left)
    right=fig.add_axes([.555,.245,.420,.546])
    for ax in (left,end):
        ax.set_ylim(-1.7,19.4)
        ax.grid(axis="y", color=RULE, linewidth=.52)
        ax.set_axisbelow(True)
        ax.axhline(0,color="#819296",lw=.7)
    gains=np.stack([effects["loss"][str(k)] for k in DELAYS])
    q1, med, q3=np.quantile(gains,[.25,.5,.75],axis=1)
    left.fill_between(DELAYS,q1,q3,fc=TEAL,alpha=.16,lw=0)
    for path0 in gains.T:
        left.plot(DELAYS,path0,color="#889DA0",lw=.6,alpha=.60)
    left.plot(DELAYS,med,color=TEAL,lw=1.7,marker="D",ms=3.8)
    left.set(xlim=(-.9,33.3),xticks=DELAYS,yticks=[0,5,10,15],xlabel="替换后的相对步数",ylabel="两组训练损失相对差（%）")
    last=effects["loss"]["final"]
    center=np.median(last)
    end.spines["left"].set_visible(False)
    end.tick_params(axis="y",left=False,labelleft=False)
    end.set(xlim=(0,1),xticks=[.5],xticklabels=["第 96 步"])
    end.set_xlabel("训练终点")
    lo,hi=np.quantile(last,[.25,.75])
    end.vlines(.50,lo,hi,colors=TEAL,lw=2.4,zorder=4)
    end.hlines([lo,hi],.36,.64,colors=TEAL,lw=1,zorder=4)
    end.plot(.50,center,marker="D",ms=4.7,color=TEAL,zorder=5)
    end.annotate(f"{center:.2f}%",(.50,center),xytext=(0,10),textcoords="offset points",
                 ha="center",va="bottom",size=9,weight="bold",color=TEAL)
    fig.text(.084,.917,"a   一步的领先能保留多久",fontsize=9.3,weight="bold")
    fig.text(.555,.917,"b   第 96 步哪组损失更低？",fontsize=9.3,weight="bold")
    right.set_xlim(-5.1,8.65)
    right.axvline(0,color=GRAY,lw=.85,ls=(0,(3,2)),zorder=1)
    y=pack_points(raw,right,4.75)
    # y units are typographical points; all plotted circles are equally sized.
    total_height=right.get_position().height*fig.get_figheight()*72
    right.set_ylim(-total_height/2,total_height/2)
    if np.max(np.abs(y)) > total_height/2-4:
        raise ValueError("Insufficient room for terminal observations.")
    for mask,color,fill,marker in ((raw<0,COPPER,"white","o"),(raw>0,TEAL,TEAL,"o"),(raw==0,GRAY,"white","s")):
        if np.any(mask):
            marks=right.scatter(raw[mask],y[mask],s=15.6,facecolors=fill,edgecolors=color,linewidths=.70,marker=marker,zorder=3)
            marks.set_gid("fork-reference-lower" if color==COPPER else "fork-branch-lower" if color==TEAL else "fork-tied")
    if np.any(raw==0): raise ValueError("Update directional labels to also name ties.")
    for x,align,color,mask,label in [(-4.95,"left",COPPER,raw<0,"始终用动量"),(8.4,"right",TEAL,raw>0,"只换一步方向")]:
        right.text(x,.94,label+" "+str(mask.sum())+" 对",transform=right.get_xaxis_transform(),ha=align,va="top",fontsize=7.85,color=color)
    right.set(yticks=[],xticks=[-4,-2,0,2,4,6,8],xlabel="两组训练损失相对差（%）")
    right.spines["left"].set_visible(False)
    # Compare the displayed seed summary to the unaggregated terminal observations.
    # The two units of observation intentionally receive different panels.
    with (forks or path.with_name("one_step_followup_forks.csv")).open(encoding="utf-8-sig", newline="") as f:
        records=[r for r in csv.DictReader(f) if int(r['step'])==96]
    reconstructed=[np.mean([100*(float(r['loss_reference'])-float(r['loss_branch']))/float(r['loss_reference']) for r in records if int(r['seed'])==s]) for s in SEEDS]
    np.testing.assert_allclose(reconstructed,last)
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(folder / f"fork_persistence.{ext}", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/fork_effect_scales_seeds.csv")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    parser.add_argument("--forks", type=Path, help="Raw paired trajectories (default: sibling of --input).")
    args = parser.parse_args()
    plot(args.input, args.figures, args.forks)
