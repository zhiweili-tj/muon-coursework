"""Draw the paired local-gain and full-training comparisons from the original experiment."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_results import (
    GROUPS, NAVY, GRAY, RULE, PHASE, REPORT, add_row_name,
    forest_point, panel_title, read, style,
)


def signal_figure():
    replay = read(PHASE / "replay/per_seed.csv")
    expectation = read(PHASE / "replay/clock_expectation.csv")
    fig = plt.figure(figsize=(158/25.4, 62/25.4))
    panel_title(fig, .011, "a", "同一训练状态下的单次收益")
    panel_title(fig, .555, "b", "重新训练后的验证损失")
    local = fig.add_axes([.190, .229, .294, .530])
    trained = fig.add_axes([.571, .229, .406, .530])
    for ax in (local, trained):
        ax.spines["left"].set_visible(False)
        ax.set(yticks=[], ylim=(-.34, 4.13))
        ax.axhline(1.74, lw=.55, color=RULE, zorder=0)
    local.set(xlim=(45,76), xticks=(45,55,65,75), xlabel="占组内最佳收益的比例（%）")
    trained.set(xlim=(-23,23), xticks=(-20,-10,0,10,20),
                xlabel=r"高分位 − 随机（$\times\,10^{-3}$ CE）")
    trained.axvline(0, lw=.75, color="#829197", ls=(0,(2,2)), zorder=1)
    legend = [Line2D([], [], ls="", marker="o", markersize=4, markerfacecolor="white",
                     markeredgecolor=GRAY, label="随机时钟"),
              Line2D([], [], ls="", marker="D", markersize=3.6, color=NAVY,
                     label="高分位规则")]
    local.legend(handles=legend, loc="lower left", bbox_to_anchor=(-.03,.995),
                 ncol=2, frameon=False, fontsize=7.8, handletextpad=.35,
                 columnspacing=.95, handlelength=.8, borderaxespad=0)
    for (dataset, name, color), y_group, positions in zip(
            GROUPS, (4.00,1.49), ((3.12,2.32),(.78,.01))):
        add_row_name(fig, local, .015, y_group, name)
        runs = read(PHASE / dataset / "runs.csv")
        checks = read(PHASE / dataset / "effects.csv")
        for method, label, y in zip(("adamw","muon"),("AdamW","Muon"),positions):
            add_row_name(fig, local, .045, y, label)
            high = {int(r["seed"]):r for r in replay
                    if (r["dataset"],r["method"],r["policy"])==(dataset,method,"rank_high")}
            clock = {int(r["seed"]):float(r["expected_random_clock_reward"])
                     for r in expectation if (r["dataset"],r["method"])==(dataset,method)}
            seeds = sorted(high)
            assert len(seeds)==5 and set(seeds)==clock.keys()
            denominator = np.mean([float(high[s]["oracle_reward"]) for s in seeds])
            high_fraction = 100*np.mean([float(high[s]["mean_reward"]) for s in seeds])/denominator
            clock_fraction = 100*np.mean([clock[s] for s in seeds])/denominator
            if (dataset,method)==("fashion","adamw"):
                np.testing.assert_allclose([clock_fraction,high_fraction],[51.5,68.3],atol=.05)
            local.plot([clock_fraction,high_fraction],[y,y],color="#A3AEAF",lw=1.25,zorder=2)
            local.scatter(clock_fraction,y,fc="white",ec=GRAY,s=21,lw=.95,zorder=3)
            local.scatter(high_fraction,y,marker="D",fc=color,ec="white",s=22,lw=.5,zorder=4)
            ce = {(r["policy"],int(r["seed"])):float(r["validation_ce"]) for r in runs
                  if r["method"]==method}
            differences = np.array([ce["rank_high",s]-ce["random_clock",s] for s in seeds])
            avg, half = forest_point(trained, differences*1000, y, color)
            ref = next(r for r in checks if (r["method"],r["family"])==(method,"adaptive"))
            np.testing.assert_allclose([avg,avg-half,avg+half],
                                       1000*np.array([float(ref[k]) for k in ("mean","ci95_low","ci95_high")]))
    return fig


if __name__=="__main__":
    style()
    figure=signal_figure()
    for extension in ("svg","png"):
        figure.savefig(REPORT/"figures"/f"final_signal.{extension}", dpi=600)
    plt.close(figure)
