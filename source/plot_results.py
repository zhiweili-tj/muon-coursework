"""Rebuild the budget comparisons, check timing and game figures from archived paired runs.

Run from any directory with Python, NumPy and Matplotlib installed.
Each individual dot represents a paired difference within a training seed.
"""
import argparse
import csv
import json
import io
from zipfile import ZipFile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.tri import Triangulation
import numpy as np

REPORT = Path(__file__).resolve().parents[1]
# The layout source bundle keeps these inputs beside report/. The simulation
# unpack and the standalone report use the same paths inside simulation.zip.
PREP = REPORT / "preparation"
if not PREP.is_dir() and (REPORT.parent / "preparation").is_dir():
    PREP = REPORT.parent / "preparation"
PAPER = PREP / "paper_figures_20261122"
BASELINE = PREP / "supplement_plan_20261115/figures/source_data/figS1_selected_cross_dataset"
PHASE = PREP / "phase_budget_20261122"
GAME = PREP / "budget_game_20261122/results"

NAVY = "#253747"
TEAL = "#176A6B"
COPPER = "#AF593D"
GRAY = "#63747A"
RULE = "#D6DEDE"
GROUPS = (("mnist", "MNIST", TEAL), ("fashion", "Fashion-MNIST", COPPER))
FIGSIZE = (158 / 25.4, 70 / 25.4)


def source_text(path):
    if path.is_file():
        return path.read_text(encoding="utf-8-sig")
    with ZipFile(REPORT / "simulation.zip") as archive:
        name = (Path("preparation") / path.relative_to(PREP)).as_posix()
        return archive.read(name).decode("utf-8-sig")


def read(path):
    return list(csv.DictReader(io.StringIO(source_text(path))))


def paired_series(path):
    values = {(r["policy"],int(r["seed"]),int(r["step"])): float(r["validation_ce"])
              for r in read(path) if r["method"]=="muon" and r["policy"] in ("early","uniform")}
    seeds = sorted({seed for _,seed,_ in values})
    steps = np.array(sorted({step for _,_,step in values}))
    assert len(values) == len(seeds) * len(steps) * 2
    diff = [[values["early",s,k]-values["uniform",s,k] for s in seeds] for k in steps]
    return seeds, steps, np.array(diff)


def style():
    names = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next((font for font in ("Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                                   "PingFang SC", "WenQuanYi Micro Hei", "SimHei") if font in names), None)
    if not cjk:
        raise RuntimeError("绘制中文标签需要 Microsoft YaHei 或 Noto Sans CJK SC 等中文字体。")
    plt.rcParams.update({
        "font.family": [cjk, "DejaVu Sans"], "font.size": 8.2,
        "axes.labelsize": 8.3, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "text.color": NAVY, "axes.labelcolor": NAVY, "axes.edgecolor": GRAY,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
        "xtick.color": GRAY, "ytick.color": GRAY, "xtick.major.width": .6,
        "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "mathtext.fontset": "dejavusans", "svg.fonttype": "none",
        "savefig.facecolor": "white", "axes.unicode_minus": True})


def panel_title(fig, x, letter, title):
    fig.text(x, .947, letter, va="center", weight="bold", size=10)
    fig.text(x + .032, .947, title, va="center", weight="bold", size=8.7)


def mean_and_interval(values):
    n = values.shape[-1]
    average = np.mean(values, axis=-1)
    # All original plots use exactly five or six paired training seeds.
    t975 = {5: 2.7764451051977996, 6: 2.570581835636305}[n]
    half = t975 * values.std(axis=-1, ddof=1) / np.sqrt(n)
    return average, half


def forest_point(ax, data, ypos, color):
    center, half = mean_and_interval(data)
    offsets = np.linspace(-.055, .055, len(data))
    ax.scatter(data, ypos + .10 + offsets, facecolors="white", edgecolors=color,
               s=10, linewidths=.65, zorder=3)
    ax.errorbar(center, ypos - .13, xerr=half, fmt="D", color=color, markersize=3.5,
                capsize=2.4, capthick=.70, elinewidth=1.05, zorder=4)
    return center, half


def forest_layout(fig, ax, label_x, xticks, limits, units):
    ax.set(xlim=limits, ylim=(-.43, 4.10), yticks=[], xticks=xticks, xlabel=units)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color="#829197", linewidth=.75, linestyle=(0,(2,2)), zorder=1)
    for label, y in (("MNIST", 3.93), ("Fashion-MNIST", 1.55)):
        panel_coords = ax.transAxes.inverted().transform(ax.transData.transform((0, y)))
        fig.text(label_x, ax.get_position().y0 + ax.get_position().height * panel_coords[1],
                 label, color=NAVY, size=8, va="center", weight="bold")
    ax.axhline(1.85, color=RULE, lw=.55, zorder=0)


def add_row_name(fig, ax, label_x, y, label):
    y_fig = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
    fig.text(label_x, y_fig, label, va="center", size=8)


def comparison():
    fig = plt.figure(figsize=(FIGSIZE[0], 3.02))
    panel_title(fig, .011, "a", "两种预算下的测试损失")
    panel_title(fig, .56, "b", "Muon 早期检查与均匀检查的差距")
    ax = fig.add_axes([.12, .282, .337, .55])
    forest_layout(fig, ax, .026, [-30,-20,-10,0], (-33.5,2),
                  r"Muon 减 AdamW（$\times\,10^{-3}$ CE）")
    raw, summaries = read(BASELINE/"paired_seed_differences.csv"), read(BASELINE/"paired_effects.csv")
    for (_, name, color), positions in zip(GROUPS, [(3.16,2.37),(.82,.05)]):
        for budget, budget_name, y in zip(("steps","time"),("3600 步","10 秒"),positions):
            values = np.array([float(r["value"]) for r in raw if
                               (r["dataset"],r["budget"],r["metric"]) == (name,budget,"test_ce")])
            assert len(values)==5
            add_row_name(fig, ax, .036, y, budget_name)
            avg, half = forest_point(ax, values*1000, y, color)
            check = next(r for r in summaries if (r["dataset"],r["budget"])==(name,budget))
            np.testing.assert_allclose((avg-half,avg+half),
                                       [float(check[k])*1000 for k in ("ci95_low","ci95_high")])
    # The confidence intervals are per comparison. The six-test Holm result
    # below uses the planned family reported in the archived MNIST analysis.
    fig.text(.025, .065, "a 面板的横线为未经校正的逐项 95% 区间。"
             "六项比较经 Holm 校正后，MNIST 限时 10 秒的 p 值为 0.1488。",
             fontsize=7.3, color=NAVY, va="center")
    ax = fig.add_axes([.624, .282, .356, .55])
    ax.set(xlim=(-10,1210), ylim=(-.315,.024), xticks=(0,400,800,1200),
           yticks=(-.3,-.2,-.1,0), xlabel="参数更新步数", ylabel="早期减均匀（验证 CE）")
    ax.axhline(0, ls=(0,(2,2)), color="#829197", lw=.7)
    for index,(ds,name,color) in enumerate(GROUPS):
        seeds, steps, delta = paired_series(PHASE/ds/"curves.csv")
        assert len(seeds)==5 and steps.tolist()==list(range(0,1201,100))
        means, half = mean_and_interval(delta)
        ax.fill_between(steps, means-half, means+half, lw=0, color=color, alpha=.14)
        ax.plot(steps, means, color=color, lw=1.4, ls="-" if index==0 else (0,(4,2)))
        at = np.argmin(means)
        ax.annotate(name, xy=(steps[at], means[at]), xytext=(388,means[at]), size=8,
                    va="center", color=color,
                    arrowprops={"arrowstyle":"-","lw":.6,"color":color,"shrinkA":2,"shrinkB":4})
    return fig


def budget_comparison():
    """Compare the two selected optimizers at the two original budgets."""
    fig = plt.figure(figsize=(158 / 25.4, 52 / 25.4))
    ax = fig.add_axes([.30, .29, .39, .55])
    ax.set(xlim=(-.034, .0028), ylim=(-.44, 3.65),
           xticks=[-.03, -.02, -.01, 0], yticks=[],
           xlabel="测试交叉熵差（Muon 减 AdamW）")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.2f}".replace("-", "−") if x else "0")
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#A6B1B4")
    ax.axvline(0, color=GRAY, linestyle=(0, (2, 2)), linewidth=.85, zorder=1)
    ax.grid(axis="x", color=RULE, linewidth=.45)
    ax.set_axisbelow(True)

    # Align the row headers, forest estimates and text column in figure coordinates.
    header_y = .914
    for x, title in ((.018, "数据集"), (.202, "训练预算"), (.704, "均差与 95% 区间")):
        fig.text(x, header_y, title, va="center", fontsize=8.8, fontweight="bold")
    raw = read(BASELINE / "paired_seed_differences.csv")
    archived = read(BASELINE / "paired_effects.csv")
    for (_, dataset, color), rows in zip(GROUPS, ((3.07, 2.13), (1.06, .12))):
        for y, (budget, label) in zip(rows, (("steps", "3 600 步"), ("time", "10 秒"))):
            pairs = [r for r in raw if r["dataset"] == dataset
                     and r["budget"] == budget and r["metric"] == "test_ce"]
            assert len(pairs) == len({r["seed"] for r in pairs}) == 5
            deltas = np.array([float(r["value"]) for r in pairs])
            center, half = mean_and_interval(deltas)
            expected = next(r for r in archived if (r["dataset"], r["budget"], r["metric"])
                            == (dataset, budget, "test_ce"))
            np.testing.assert_allclose([center, center-half, center+half],
                                       [float(expected[k]) for k in ("mean", "ci95_low", "ci95_high")])
            # Separate the seed row from its estimated mean and interval.
            ax.scatter(deltas, y + .19 + np.linspace(-.065, .065, len(pairs)),
                       facecolors="white", edgecolors=color, linewidth=.85, s=13, zorder=4)
            ax.errorbar(center, y-.12, xerr=half, fmt="D", color=color, markersize=4.1,
                        capsize=2.6, elinewidth=1.3, capthick=.85, zorder=3)
            fy = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
            if budget == "steps":
                fig.text(.018, fy, dataset, va="center", fontsize=8.8, color=color, fontweight="bold")
            fig.text(.202, fy, label, va="center", fontsize=8.6)
            estimate = f"{center:.4f}  [{center-half:.4f}, {center+half:.4f}]".replace("-", "−")
            fig.text(.704, fy, estimate, va="center", fontsize=8.3, fontfamily="DejaVu Sans")

    middle = fig.transFigure.inverted().transform(ax.transData.transform((0, 1.6)))[1]
    for y in (.855, middle):
        fig.add_artist(plt.Line2D([.016, .984], [y, y], transform=fig.transFigure,
                                   linewidth=.65, color=RULE))
    return fig


def check_timing():
    """Show checkpoint-to-checkpoint changes and the smaller late differences."""
    fig, (full, late) = plt.subplots(1, 2, figsize=(158 / 25.4, 59 / 25.4),
                                     gridspec_kw={"width_ratios": (1.15, 1)})
    fig.subplots_adjust(left=.106, right=.979, bottom=.27, top=.79, wspace=.31)
    for ax, letter, title in ((full, "a", "全程"), (late, "b", "后半程放大")):
        ax.set_title(f"{letter}   {title}", loc="left", fontsize=9, fontweight="bold", pad=5)
        ax.axhline(0, color=GRAY, linestyle=(0, (2, 2)), linewidth=.82, zorder=1)
        ax.grid(axis="y", color=RULE, linewidth=.45)
        ax.set_axisbelow(True)
        ax.set_xlabel("参数更新步数", labelpad=3)
    full.set(xlim=(-30, 1230), xticks=[0, 300, 600, 900, 1200],
             ylim=(-.31, .03), yticks=[-.3, -.2, -.1, 0], ylabel="验证交叉熵差（早期减均匀）")
    late.set(xlim=(583, 1217), xticks=[600, 800, 1000, 1200],
             ylim=(-.027, .013), yticks=[-.02, -.01, 0, .01])
    handles = []
    for (dataset, name, color), marker, line in zip(GROUPS, ("o", "s"), ("-", (0, (4, 2)))):
        seeds, steps, deltas = paired_series(PHASE / dataset / "curves.csv")
        assert len(seeds) == 5 and steps.tolist() == list(range(0, 1201, 100))
        mean, half = mean_and_interval(deltas)
        for ax, mask in ((full, steps >= 0), (late, steps >= 600)):
            data = ax.errorbar(steps[mask], mean[mask], yerr=half[mask], fmt=marker, ls=line,
                               color=color, markersize=3.3, markeredgewidth=.8,
                               markerfacecolor="white" if marker == "s" else color,
                               linewidth=1.2, elinewidth=.75, capsize=1.8, capthick=.75,
                               zorder=3 if marker == "s" else 2, label=name)
            if ax is full:
                handles.append(data.lines[0])
    fig.legend(handles=handles, labels=[row[1] for row in GROUPS], loc="upper right",
               bbox_to_anchor=(.985, .999), frameon=False, ncol=2, fontsize=8.5,
               borderaxespad=0, columnspacing=1.15, handlelength=2.1, handletextpad=.55)
    return fig


def simplex(fig):
    ax = fig.add_axes([.047, .268, .347, .553])
    actions = ("early","middle","late")
    scenarios = ("mnist_adamw","mnist_muon","fashion_adamw","fashion_muon")
    rows = {(r["policy"],r["scenario"]):float(r["regret"])*1000 for r in read(GAME/"payoff.csv")}
    matrix = np.array([[rows[a,s] for s in scenarios] for a in actions])
    n = 90
    p = np.array([(i/n,j/n,(n-i-j)/n) for i in range(n+1) for j in range(n+1-i)])
    corners = np.array([[0,0],[.5,np.sqrt(3)/2],[1,0]])
    x, y = (p@corners).T
    mesh = Triangulation(x,y)
    worst = (p@matrix).max(axis=1)
    cmap = LinearSegmentedColormap.from_list("loss",["#16595F","#518E85","#91B7A8","#C7DBCA","#F1F3E9"])
    norm = Normalize(2.5,10.5)
    ax.tricontourf(mesh,worst,levels=np.linspace(2.5,10.5,49),cmap=cmap,norm=norm)
    ax.tricontour(mesh,worst,levels=[3,4,5,6,7,8,9,10],colors="white",alpha=.65,linewidths=.42)
    ax.plot(*np.vstack([corners,corners[0]]).T,color="#718684",lw=.65)
    probs = json.loads(source_text(PAPER/"fresh/frozen_policies.json"))["weights"]["minimax_mixed"]
    w = np.array([probs[a] for a in actions])
    value = next(float(r["worst_regret"]) for r in read(GAME/"model_scores.csv")
                 if r["model"]=="minimax_mixed")
    np.testing.assert_allclose([w.sum(),max(w@matrix)],[1,value*1000],atol=1e-12)
    point=w@corners
    ax.scatter(*point, marker="D", s=25, fc="white", ec=NAVY, lw=.85, zorder=4)
    ax.annotate("均衡",point,(.78,.67),size=8,va="center",
                arrowprops={"arrowstyle":"-","color":NAVY,"lw":.65,"shrinkB":3})
    ax.text(.5,corners[1,1]+.045,"中期",ha="center",va="bottom",size=8)
    for xx, label in ((0,"早期"),(1,"晚期")):
        ax.text(xx,-.043,label,ha="center",va="top",size=8)
    ax.set(aspect="equal",xlim=(-.12,1.12),ylim=(-.09,.99))
    ax.set_axis_off()
    bar_ax=fig.add_axes([.080,.177,.277,.031])
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=bar_ax,
                     orientation="horizontal",ticks=(3,5,7,9))
    bar.outline.set_visible(False)
    bar_ax.tick_params(length=1.8,pad=1,labelsize=8)
    bar.set_label(r"最坏遗憾（$\times\,10^{-3}$ CE）",fontsize=8,labelpad=1)


def game():
    fig = plt.figure(figsize=FIGSIZE)
    panel_title(fig,.011,"a","三种搜索时机的混合概率")
    panel_title(fig,.463,"b","固定策略在新种子上的损失差")
    simplex(fig)
    ax = fig.add_axes([.578,.23,.388,.608])
    forest_layout(fig,ax,.481,[-8,-4,0,4],(-9,6),
                  r"混合策略 − 固定中期（$\times\,10^{-3}$ CE）")
    rows = read(PAPER/"analysis/per_seed_ce.csv")
    checks = read(PAPER/"analysis/paired_ce.csv")
    for (ds,_,color), positions in zip(GROUPS,[(3.16,2.37),(.82,.05)]):
        for optimizer, display, y in zip(("adamw","muon"),("AdamW","Muon"),positions):
            group = [r for r in rows if (r["dataset"],r["optimizer"])==(ds,optimizer)]
            assert len({r["seed"] for r in group})==len(group)==6
            add_row_name(fig,ax,.490,y,display)
            avg,half = forest_point(ax,np.array([float(r["ce_delta"])*1000 for r in group]),y,color)
            check = next(r for r in checks if (r["dataset"],r["optimizer"])==(ds,optimizer))
            np.testing.assert_allclose([avg,avg-half,avg+half],
                                       [float(check[k])*1000 for k in ("mean_delta","ci_low","ci_high")])
    return fig


if __name__=="__main__":
    style()
    out = REPORT / "figures"
    out.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--comparison-only", action="store_true",
                         help="Rebuild the archived combined comparison figure.")
    targets.add_argument("--budget-figures", action="store_true",
                         help="Rebuild the separate original-budget and check-timing figures.")
    args = parser.parse_args()
    budget_figures = [("budget_comparison", budget_comparison), ("check_timing", check_timing)]
    if args.budget_figures:
        figures = budget_figures
    elif args.comparison_only:
        figures = [("final_comparison", comparison)]
    else:
        figures = [("final_comparison", comparison), ("final_game", game), *budget_figures]
    for name, draw in figures:
        figure = draw()
        for ext in ("pdf", "svg", "png"):
            figure.savefig(out / f"{name}.{ext}", dpi=600)
        plt.close(figure)
