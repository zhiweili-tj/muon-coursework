"""Draw two exact line searches on f(W)=||W||_F^2/2 for diagonal W.

Run python source/plot_local_descent.py to regenerate the PDF, SVG and PNG.
The two directions have unit operator norm. Their lengths on the page differ
because the segments end at the minimizer along each ray.
"""
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from plot_results import COPPER, NAVY, RULE, TEAL, panel_title, plt, style


def main():
    style()
    fig = plt.figure(figsize=(158 / 25.4, 72 / 25.4))
    panel_title(fig, .015, "a", "权重的更新路径")
    panel_title(fig, .523, "b", "沿路径的损失")

    plane = fig.add_axes([.078, .30, .372, .53], aspect="equal")
    x, y = np.meshgrid(np.linspace(-1.25, 3.65, 240), np.linspace(-1.50, 1.65, 200))
    plane.contour(x, y, (x**2 + y**2) / 2, levels=[.25, .5, 1, 2, 3.5, 5],
                  colors=RULE, linewidths=.7)
    plane.set(xlim=(-1.25, 3.65), ylim=(-1.50, 1.65),
              xticks=[-1, 0, 1, 2, 3], yticks=[-1, 0, 1],
              xlabel=r"对角元素 $x$", ylabel=r"对角元素 $y$")

    loss = fig.add_axes([.593, .30, .373, .53])
    loss.set(xlim=(-.10, 3.65), ylim=(-.22, 5.4), xticks=[0, 1, 2, 3],
             yticks=[0, 1, 2, 3, 4, 5], xlabel=r"步长 $s$",
             ylabel=r"损失 $f(W_0+sD)$")
    loss.set_axisbelow(True)
    loss.grid(axis="y", color=RULE, linewidth=.45)

    start = np.array([3., 1.])
    steps = np.linspace(0, 3.65, 321)
    legend = []
    for direction, color, mark, line, label, point, offset, minimum_offset in [
        ([-1., -1.], TEAL, "D", "-", r"负极因子",
         r"$(1,-1)$", (-3, -7), (2, 13)),
        ([-1., -1./3], COPPER, "o", (0, (4, 2)), r"归一化负梯度",
         r"$(0,0)$", (-3, 7), (0, 10)),
    ]:
        d = np.array(direction)
        # For diagonal matrices the operator norm is max(abs(diagonal)).
        assert np.max(np.abs(d)) == 1.
        best = -np.dot(start, d) / np.dot(d, d)
        end = start + best*d
        value = np.dot(end, end)/2
        plane.plot([start[0], end[0]], [start[1], end[1]], color=color, ls=line, lw=1.5)
        plane.scatter(*end, s=19, color=color, marker=mark, zorder=4)
        plane.annotate(point, end, xytext=offset, textcoords="offset points",
                       ha="right", va="top" if offset[1] < 0 else "bottom",
                       color=color, size=8)
        losses = .5*np.sum((start[None, :] + steps[:, None]*d)**2, axis=1)
        loss.plot(steps, losses, color=color, ls=line, lw=1.5)
        loss.scatter(best, value, s=19, color=color, marker=mark, zorder=4)
        loss.annotate(fr"$s={best:.0f},\ f={value:.0f}$", (best, value),
                      xytext=minimum_offset, textcoords="offset points", ha="center",
                      va="bottom", size=8, color=color,
                      bbox={"fc":"white", "ec":"none", "pad":.35})
        legend.append(Line2D([0], [0], lw=1.5, color=color, ls=line, marker=mark,
                             markersize=3.8, label=label))
    plane.scatter(*start, s=17, color=NAVY, zorder=5)
    plane.annotate(r"起点 $(3,1)$", start, xytext=(-2, 5), textcoords="offset points",
                   ha="right", va="bottom", size=8, color=NAVY)
    loss.scatter(0, np.dot(start,start)/2, s=17, color=NAVY, zorder=5)
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.50, .015), ncol=2,
               frameon=False, fontsize=8.2, columnspacing=2.2, handlelength=2.55)

    out = Path(__file__).resolve().parents[1] / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"local_descent.{ext}", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    main()
