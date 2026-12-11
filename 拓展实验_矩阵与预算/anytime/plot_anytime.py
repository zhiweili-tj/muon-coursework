"""Summarize independent paired runs; plot the two stopping rules at a common horizon."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'records'
STAGES = {'early': (50, 400), 'uniform': (50, 1200), 'late': (850, 1200), 'fixed': (1200, 1200)}
GROUPS = {'mnist': ('MNIST', '#176A6B'), 'fashion': ('Fashion-MNIST', '#AF593D')}
NAVY, GRAY = '#253747', '#566C75'


def intervals(values):
    center = np.mean(values, axis=0)
    n = len(values)
    half = t.ppf(.975, n - 1) * np.std(values, ddof=1, axis=0) / np.sqrt(n)
    return center, center - half, center + half


def summarize(frame):
    pairs = []
    for stage, (start, end) in STAGES.items():
        selected = frame[frame.step.between(start, end)]
        for metric in ['ce', 'brier', 'accuracy']:
            avg = selected.groupby(['dataset', 'seed', 'method'])[metric].mean().unstack()
            avg['difference'] = avg.muon - avg.adamw
            pairs.append(avg.assign(stage=stage, metric=metric).reset_index())
    pairs = pd.concat(pairs, ignore_index=True)
    assert len(pairs) == 4 * 3 * 12
    pairs.to_csv(DATA / 'paired_scores.csv', index=False)
    estimates = []
    for (dataset, metric, stage), group in pairs.groupby(['dataset', 'metric', 'stage']):
        assert len(group) == 6
        mean, low, high = intervals(group.difference.to_numpy())
        estimates.append(dict(dataset=dataset, metric=metric, stage=stage, n=len(group),
                              adamw=group.adamw.mean(), muon=group.muon.mean(), difference=mean,
                              low=low, high=high, muon_lower=int((group.difference < 0).sum())))
    table = pd.DataFrame(estimates)
    table.to_csv(DATA / 'estimates.csv', index=False)
    return table


def style():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next(font for font in ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'PingFang SC'] if font in installed)
    plt.rcParams.update({'font.family': [cjk, 'DejaVu Sans'], 'font.size': 7.4,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .55,
                         'axes.edgecolor': GRAY, 'axes.labelcolor': NAVY, 'text.color': NAVY,
                         'xtick.color': GRAY, 'ytick.color': GRAY, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'xtick.major.width': .6, 'ytick.major.width': .6,
                         'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                         'svg.fonttype': 'none', 'savefig.facecolor': 'white'})


def draw(frame, summary):
    style()
    fig = plt.figure(figsize=(158 / 25.4, 71 / 25.4))
    fig.text(.012, .958, 'a', weight='bold', size=10, va='center')
    fig.text(.038, .958, '何时停止训练会影响损失吗？', weight='bold', size=8.6, va='center')
    fig.text(.67, .958, 'b', weight='bold', size=10, va='center')
    fig.text(.694, .958, '不同时段的概率预测误差', weight='bold', size=8.6, va='center')
    ranges = []
    axes = []
    for j, (dataset, (label, color)) in enumerate(GROUPS.items()):
        xleft = .087 + j * .283
        ax = fig.add_axes([xleft, .27, .252, .495]); axes.append(ax)
        sub = frame[frame.dataset == dataset].pivot(index='seed', columns=['method', 'step'], values='ce')
        paired = (sub.muon - sub.adamw).sort_index(axis=1)
        steps = paired.columns.to_numpy()
        exact = paired.to_numpy()
        random = exact.cumsum(1) / np.arange(1, len(steps) + 1)
        for values, fixed in [(exact, True), (random, False)]:
            mean, low, high = intervals(values)
            ranges.extend([min(low), max(high)])
            ax.fill_between(steps, low, high, color=color, alpha=.10 if fixed else .18, lw=0)
            ax.plot(steps, mean, linestyle=(0, (2.2, 2.0)) if fixed else '-', color=color,
                    lw=1.0 if fixed else 1.45, zorder=3)
            ax.scatter(steps[-1], mean[-1], s=16, marker='D' if fixed else 'o',
                       facecolor='white' if fixed else color, edgecolor=color, lw=.8, zorder=5)
        ax.axhline(0, color='#829196', lw=.7, zorder=1)
        ax.set(xlim=(25, 1255), xticks=[50, 600, 1200]); ax.grid(axis='y', color='#DDE4E6', lw=.5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_title(label, color=color, size=8, pad=4.5, weight='semibold')
        if j == 0:
            ax.set_ylabel('交叉熵差（Muon − AdamW）', fontsize=7.3, labelpad=1)
        else:
            ax.spines['left'].set_visible(False); ax.tick_params(axis='y', left=False, labelleft=False)
    for ax in axes:
        ax.set_ylim(min(-.12, min(ranges) * 1.12), max(ranges) * 1.06)
    fig.text(.355, .132, '最多训练多少步', ha='center', fontsize=7.5)
    handles = [Line2D([], [], color=NAVY, lw=1.4, marker='o', markersize=3, label='随机选一个检查点停止'),
               Line2D([], [], color=NAVY, lw=1.1, linestyle=(0, (2.2, 2.0)), marker='D',
                      markerfacecolor='white', markersize=3, label='在指定步数停止')]
    fig.legend(handles=handles, ncol=2, loc='center', bbox_to_anchor=(.35, .05), frameon=False,
               fontsize=7.1, columnspacing=1.4, handlelength=2.0, handletextpad=.45)
    brier = summary[summary.metric == 'brier'].pivot(index='stage', columns='dataset', values='difference')
    values = brier.loc[list(STAGES), list(GROUPS)].to_numpy() * 100
    axis = fig.add_axes([.758, .243, .225, .545]); axis.axis('off')
    # Use a common scale symmetric about zero; all cells also carry an exact signed value.
    edge = np.max(np.abs(values)); norm = TwoSlopeNorm(vmin=-edge, vcenter=0, vmax=edge)
    cmap = LinearSegmentedColormap.from_list('difference', ['#2F657A', '#F1F2EF', '#8E593B'])
    axis.imshow(values, cmap=cmap, norm=norm, aspect='auto', interpolation='nearest')
    for i, name in enumerate(['早期', '全程', '后期', '终点']):
        axis.text(-.61, i, name, ha='right', va='center', size=7.4, clip_on=False)
        for j in range(2):
            val = values[i, j]
            axis.text(j, i, f'{val:+.2f}'.replace('-', '−'), ha='center', va='center',
                      weight='semibold', size=8.3, color='white' if abs(val) > .68 * edge else NAVY)
    for i in [.5, 1.5, 2.5]: axis.axhline(i, color='white', lw=1.25)
    axis.axvline(.5, color='white', lw=1.25)
    for j, (_, (label, color)) in enumerate(GROUPS.items()):
        axis.text(j, -.68, label, ha='center', va='bottom', size=6.6, color=color, weight='semibold', clip_on=False)
    fig.text(.849, .135, 'Brier 分数差 × 100', ha='center', fontsize=7.6)
    fig.text(.849, .052, '正值表示 AdamW 分数更低', ha='center', fontsize=6.9, color=GRAY)
    fig.savefig(ROOT / 'anytime.png', dpi=600)
    fig.savefig(ROOT / 'anytime.svg')
    plt.close(fig)


if __name__ == '__main__':
    frame = pd.read_csv(DATA / 'curves.csv')
    assert len(frame) == 576 and not frame.duplicated(['dataset', 'seed', 'step', 'method']).any()
    assert set(frame.step) == set(range(50, 1201, 50))
    draw(frame, summarize(frame))
