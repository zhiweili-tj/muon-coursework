"""Draw the fixed-target context ablation from saved per-seed evaluations."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
import numpy as np

HERE = Path(__file__).resolve().parent
LENGTHS = (1, 4, 16, 64)
TEAL, BROWN, INK = "#176a6b", "#af593d", "#243747"


def main():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next(f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in installed)
    plt.rcParams.update({"font.family": [cjk, "DejaVu Sans"], "font.size": 8, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#798989",
                         "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .65,
                         "svg.fonttype": "none", "savefig.facecolor": "white"})
    with (HERE/"results.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    def values(name, length, group):
        return np.array([float(r["ce"]) for r in sorted(rows, key=lambda a: int(a["seed"]))
                         if r["method"] == name and int(r["length"]) == length and r["group"] == group])
    fig = plt.figure(figsize=(158/25.4, 73/25.4))
    ax = fig.add_axes([.102, .235, .328, .49])
    hm = fig.add_axes([.618, .234, .353, .49])
    for x, tag, title in [(.028, "a", "保留多少上文有帮助？"), (.523, "b", "按字符频率比较优化器")]:
        fig.text(x, .924, tag, weight="bold", fontsize=10.5)
        fig.text(x+.034, .924, title, weight="bold", fontsize=9.1)
    for name, color, marker in [("AdamW", BROWN, "s"), ("Muon", TEAL, "o")]:
        ys = np.array([values(name, l, "all") for l in LENGTHS])
        ax.plot(range(4), ys, lw=.55, color=color, alpha=.24, zorder=2)
        ax.plot(range(4), ys.mean(1), lw=1.65, color=color, marker=marker, ms=4.6,
                label=name, mfc="white" if name == "AdamW" else color, mew=1.3, zorder=4)
    ax.set_xticks(range(4), labels=LENGTHS)
    ax.set(xlim=(-.16,3.17), xlabel="可见上文长度（字符）", ylabel="每字符交叉熵（nat）")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(color="#dde4e4", lw=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(-.055, 1.03), ncol=2, frameon=False,
              handlelength=1.7, handletextpad=.45, columnspacing=1.15, fontsize=7.5, borderaxespad=0)
    groups = ["low","mid","high"]
    matrix = np.array([[(values("Muon",l,g) - values("AdamW",l,g)).mean() for l in LENGTHS] for g in groups])
    bound = max(.01, np.max(np.abs(matrix)))
    cmp = colors.LinearSegmentedColormap.from_list("paired", ["#176a6b","#faf9f6","#ad5b40"])
    hm.imshow(matrix, cmap=cmp, vmin=-bound, vmax=bound, aspect="auto")
    hm.set_xticks(range(4), labels=LENGTHS)
    hm.set_yticks(range(3), labels=["低频","中频","高频"])
    hm.tick_params(axis="both", length=0, pad=4)
    for spine in hm.spines.values():
        spine.set_visible(False)
    for i in range(3):
        for j in range(4):
            val = matrix[i,j]
            hm.text(j,i,f"{val:+.2f}".replace("-","−"), ha="center", va="center", fontsize=8,
                    color="white" if abs(val)/bound > .66 else INK)
    for x in (.5,1.5,2.5):
        hm.axvline(x, color="white", lw=1.35)
    for y in (.5,1.5):
        hm.axhline(y,color="white",lw=1.35)
    hm.set_xlabel("可见上文长度（字符）")
    fig.text(.605,.793,"交叉熵差  ·  Muon 减 AdamW",size=7.6)
    for ext in ("png","svg"):
        fig.savefig(HERE/f"context.{ext}", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
