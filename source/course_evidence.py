"""Run the controlled polar-factor experiment and redraw the paired warmup results.

Requires numpy and matplotlib. Run from the report folder or the extracted simulation
package: python source/course_evidence.py. Outputs are in figures/ and results/.
"""
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RESULT = ROOT / "results"
TEAL, BLUE, RUST, GRAY, INK = "#006D70", "#345888", "#A64A29", "#596875", "#1F3141"
STEPS = np.arange(50, 1201, 50)
TASKS = (("mnist", "手写数字"), ("fashion", "服饰分类"))


def write_table(name, rows):
    with (RESULT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_records(name):
    path = Path("拓展实验_矩阵与预算") / name
    if (ROOT / path).exists():
        text = (ROOT / path).read_text(encoding="utf-8-sig")
    else:
        with ZipFile(ROOT / "simulation.zip") as archive:
            text = archive.read(path.as_posix()).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def polar_experiment():
    # On a diagonal gradient this is exactly the full matrix computation in its
    # singular basis. A common Frobenius norm fixes the scale for every condition.
    rows = []
    for condition in (1, 10, 100, 1000):
        spectrum = np.geomspace(1, 1 / condition, 8)
        gradient = np.diag(spectrum / np.linalg.norm(spectrum))
        polar = np.eye(8)
        nuclear = np.trace(gradient)
        for iterations in (1, 3, 5, "exact"):
            q = polar.copy()
            if iterations != "exact":
                q = gradient / (np.linalg.norm(gradient) + 1e-7)
                for _ in range(iterations):
                    gram = q @ q.T
                    q = 3.4445*q + (-4.7750*gram + 2.0315*(gram @ gram)) @ q
            delta = np.linalg.norm(q - polar, ord=2)
            gain = np.sum(gradient*q) / nuclear
            eta = 0.05
            drop = (np.linalg.norm(gradient)**2 - np.linalg.norm(gradient - eta*q)**2) / 2
            # L = 8 for f(W) = ||W||_F^2 / 2 in the operator/nuclear norm pair.
            lower_drop = eta*(1-delta)*nuclear - 4*eta**2*(1+delta)**2
            assert gain >= 1-delta-1e-12 and drop >= lower_drop-1e-12
            rows.append(dict(condition=condition, iterations=iterations, delta=delta,
                             gain=gain, lower_gain=1-delta, eta=eta,
                             objective_drop=drop, guaranteed_drop=lower_drop))
    write_table("polar_accuracy.csv", rows)
    return rows


def warmup_pairs():
    raw = {}
    for row in read_records("warmup/curves.csv"):
        key = (row["dataset"], int(row["seed"]), int(row["warmup"]), int(row["step"]), row["method"])
        if key in raw:
            raise ValueError(f"Duplicate checkpoint: {key}")
        raw[key] = float(row["ce"])
    assert len(raw) == 1152
    rows = []
    for task, _ in TASKS:
        seeds = sorted({seed for ds, seed, *_ in raw if ds == task})
        assert len(seeds) == 6
        for seed in seeds:
            for warm in (360, 60):
                dif = np.array([raw[task, seed, warm, s, "muon"] - raw[task, seed, warm, s, "adamw"] for s in STEPS])
                hits = np.flatnonzero(dif <= 0)
                first = int(STEPS[hits[0]]) if hits.size else None
                behind_again = bool(np.any(dif[hits[0]+1:] > 0)) if hits.size else None
                rows.append(dict(task=task, seed=seed, warmup=warm, first_step=first,
                                 behind_again=behind_again, mean_difference=dif.mean()))
    write_table("warmup_crossings.csv", rows)
    return rows


def style():
    names = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next(n for n in ("Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC") if n in names)
    plt.rcParams.update({"font.family": [cjk, "DejaVu Sans"], "font.size": 9,
                         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRAY,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
                         "xtick.color": GRAY, "ytick.color": GRAY, "xtick.major.size": 3,
                         "ytick.major.size": 3, "axes.axisbelow": True, "svg.fonttype": "none",
                         "pdf.fonttype": 3, "savefig.facecolor": "white"})


def export(fig, stem):
    for extension in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"{stem}.{extension}", dpi=450)
    plt.close(fig)


def polar_plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.9))
    fig.subplots_adjust(left=.092, right=.985, bottom=.22, top=.81, wspace=.33)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
        ax.minorticks_off()
        ax.set_xlabel("梯度矩阵的条件数")
        ax.grid(axis="y", color="#DFE5E6", lw=.6)
    axes[0].set_title("a   与精确极因子相差多少", loc="left", pad=9, fontsize=11)
    for count, color, marker, ls in [(1, GRAY, "s", ":"), (3, BLUE, "^", "--"), (5, TEAL, "o", "-")]:
        sub = [r for r in rows if r["iterations"] == count]
        axes[0].plot([r["condition"] for r in sub], [r["delta"] for r in sub],
                     ls, marker=marker, color=color, ms=4, lw=1.4, label=f"{count} 次")
    axes[0].set(ylabel="谱范数误差 δ", ylim=(-.04, 1.07), yticks=[0, .25, .5, .75, 1])
    axes[0].legend(loc="upper left", ncol=1, frameon=False, fontsize=8, handlelength=1.9)
    sub = [r for r in rows if r["iterations"] == 5]
    x = [r["condition"] for r in sub]
    axes[1].set_title("b   五次迭代保留的下降量", loc="left", pad=9, fontsize=11)
    axes[1].axhline(1, color="#A2AFB5", lw=.8, ls=":")
    for key, col, mark, ls, label in [("gain", TEAL, "o", "-", "实测"), ("lower_gain", RUST, "s", "--", "证明下限")]:
        axes[1].plot(x, [r[key] for r in sub], ls, color=col, marker=mark, ms=4, lw=1.5, label=label)
    axes[1].set(ylabel="一阶下降量 / 精确方向的一阶下降量", ylim=(0,1.2), yticks=[0,.25,.5,.75,1])
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    export(fig, "polar_accuracy")


def warmup_plot(rows):
    fig, axes = plt.subplots(2, 2, figsize=(158/25.4, 98/25.4))
    fig.subplots_adjust(left=.104, right=.982, top=.901, bottom=.210,
                        hspace=.99, wspace=.365)
    schedule, losses = axes[0]
    for ax in axes.flat:
        ax.tick_params(labelsize=8.4, length=2.4)
    for ax, title in zip(axes.flat, ("a   学习率日程", "b   训练期间的平均损失差",
                                     "c   手写数字首次领先", "d   服饰分类首次领先")):
        ax.set_title(title, loc="left", fontsize=9.6, color=INK, pad=6)
    sched = read_records("warmup/schedule.csv")
    steps = [int(r["step"]) for r in sched]
    # Over the common tail, the long-warmup dashes overlay the short-warmup solid line.
    schedule.plot(steps, [float(r["short"]) for r in sched], color=TEAL, lw=1.5)
    schedule.plot(steps, [float(r["original"]) for r in sched], color=BLUE,
                  lw=1.25, ls=(0,(4,2.5)))
    schedule.set(xlim=(-20,1220), ylim=(-.035,1.08), xticks=[0,400,800,1200], yticks=[0,.5,1],
                 xlabel="训练步数", ylabel="学习率 / 峰值")
    schedule.grid(axis="y", color="#E0E6E8", lw=.55)
    losses.set(xlim=(-.45,1.45), xticks=[0,1], xticklabels=["手写数字","服饰分类"],
               ylabel="验证交叉熵差", ylim=(-.015,.172), yticks=[0,.05,.10,.15])
    losses.grid(axis="y", color="#E0E6E8", lw=.55)
    losses.axhline(0, color=GRAY, lw=.75, ls=":")
    for j, (task, _) in enumerate(TASKS):
        sub = {(r["seed"],r["warmup"]): r for r in rows if r["task"] == task}
        seeds = sorted({seed for seed, _ in sub})
        assert len(seeds) == 6 and len(sub) == 12
        long = np.array([sub[seed,360]["mean_difference"] for seed in seeds])
        short = np.array([sub[seed,60]["mean_difference"] for seed in seeds])
        offsets = np.linspace(-.043,.043,len(seeds))
        for offset, before, after in zip(offsets, long, short):
            losses.plot([j-.19+offset,j+.19+offset], [before,after],
                        color="#A6B2B8", lw=.68, zorder=2)
        losses.scatter(j-.19+offsets, long, s=13, marker="s", fc="white", ec=BLUE, lw=.8, zorder=3)
        losses.scatter(j+.19+offsets, short, s=12, marker="o", fc=TEAL, ec=TEAL, lw=.75, zorder=3)
        # Put the aggregate beside the raw marks to keep the six observations visible.
        losses.scatter([j-.30,j+.30], [long.mean(),short.mean()], marker="D",
                       s=17, fc=INK, ec="white", lw=.4, zorder=4)
        ax = axes[1,j]
        for index, seed in enumerate(seeds, start=1):
            original = sub[seed,360]["first_step"]
            shortened = sub[seed,60]["first_step"]
            ax.plot([shortened,original], [index,index], color="#95A9AE", lw=1.05)
            ax.scatter(original, index, s=24, marker="s", fc="white", ec=BLUE, lw=1.0, zorder=3)
            ax.scatter(shortened, index, s=22, marker="o", fc=TEAL, ec=TEAL, lw=.65, zorder=3)
        ax.set(yticks=range(1,7), xticks=[150,200,250,300,350,400],
               ylim=(6.55,.45), xlim=(136,414), xlabel="训练步数")
        ax.grid(axis="x", color="#DEE5E7", lw=.55)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[1,0].set_ylabel("种子编号")
    handles = [Line2D([],[],color=BLUE,ls=(0,(4,2.5)),marker="s",mfc="white",
                      ms=4.2,lw=1.2,label="原预热（360 步）"),
               Line2D([],[],color=TEAL,marker="o",ms=4.1,lw=1.2,label="短预热（60 步）"),
               Line2D([],[],color=INK,ls="",marker="D",ms=3.7,label="六个种子的均值（b）")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52,.014), ncol=3,
               frameon=False, fontsize=8.3, columnspacing=1.25, handlelength=1.6, handletextpad=.45)
    export(fig,"warmup")


def anytime_plot():
    raw = {}
    for r in read_records("anytime/records/curves.csv"):
        key = (r["dataset"], r["seed"], r["method"], int(r["step"]))
        assert key not in raw
        raw[key] = float(r["ce"])
    assert len(raw) == 576
    fig, axes = plt.subplots(2, 2, figsize=(6.22, 3.60), sharey="row",
                             gridspec_kw={"height_ratios": [1.22, 1]})
    fig.subplots_adjust(left=.105, right=.98, top=.902, bottom=.205, hspace=.64, wspace=.16)
    for j, (task, label) in enumerate(TASKS):
        top, zoom = axes[:, j]
        seeds = sorted({seed for ds, seed, _, _ in raw if ds == task})
        assert len(seeds) == 6
        d = np.array([[raw[task,seed,"muon",t] - raw[task,seed,"adamw",t]
                       for t in STEPS] for seed in seeds])
        running = np.cumsum(d, axis=1) / np.arange(1, len(STEPS)+1)
        for values, color, line in ((d, TEAL, "-"), (running, BLUE, "--")):
            avg = values.mean(axis=0)
            half_ci = 2.570581835636305 * values.std(axis=0, ddof=1) / np.sqrt(6)
            top.fill_between(STEPS, avg-half_ci, avg+half_ci, color=color, alpha=.15, lw=0)
            top.plot(STEPS, avg, line, color=color, lw=1.45)
        top.set_title(f"{'ab'[j]}   {label} · 全程", loc="left", fontsize=9.7)
        top.set(xlim=(20,1220), xticks=[50,300,600,900,1200], ylim=(-.16,1.65),
                yticks=[0,.5,1,1.5])
        keep = (STEPS >= 250) & (STEPS <= 450)
        for per_seed in d:
            zoom.plot(STEPS[keep], per_seed[keep], color="#9BAEB2", lw=.8)
        zoom.plot(STEPS[keep], d[:,keep].mean(axis=0), color=TEAL, marker="o", ms=3, lw=1.45)
        zoom.set_title(f"{'cd'[j]}   {label} · 第 250–450 步", loc="left", fontsize=9.7)
        zoom.set(xlim=(242,458), xticks=[250,300,350,400,450], xlabel="训练步数")
        for ax in (top, zoom):
            ax.axhline(0, color=GRAY, ls=":", lw=.85)
            ax.grid(axis="y", color="#E2E7E8", lw=.55)
    for ax in axes[:,0]:
        ax.set_ylabel("验证交叉熵差")
    fig.legend(handles=[Line2D([],[],color=TEAL,label="当步损失差"),
                        Line2D([],[],color=BLUE,ls="--",label="此前评估的平均差"),
                        Line2D([],[],color="#9BAEB2",lw=1,label="单个种子（局部图）")],
               loc="lower center", bbox_to_anchor=(.52,.002), ncol=3, frameon=False,
               fontsize=7.7, columnspacing=1.35, handlelength=2, handletextpad=.45)
    export(fig, "anytime")
    # The appendix reports the four paired Brier estimates per task as a table.
    brier = [r for r in read_records("anytime/records/estimates.csv") if r["metric"] == "brier"]
    assert len(brier) == 8
    write_table("anytime_brier.csv", brier)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    RESULT.mkdir(exist_ok=True)
    style()
    polar_plot(polar_experiment())
    warmup_plot(warmup_pairs())
    anytime_plot()
