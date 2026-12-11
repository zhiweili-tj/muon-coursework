"""Plot the exact noisy-domain game and the switch in its active constraint."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
TEAL, RUST, INK, MUTED, GRID = '#176A6B', '#AF593D', '#253747', '#596974', '#E5EAEB'


def read(name):
    with (ROOT / name).open(encoding='utf-8', newline='') as fp:
        return list(csv.DictReader(fp))


def main():
    plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans'],
                         'font.size':8.0, 'axes.labelsize':8.1, 'xtick.labelsize':7.3,
                         'ytick.labelsize':7.3, 'text.color':INK, 'axes.labelcolor':INK,
                         'ytick.color':MUTED, 'xtick.color':MUTED, 'axes.unicode_minus':False,
                         'svg.fonttype':'none', 'savefig.facecolor':'white'})
    fig = plt.figure(figsize=(158/25.4, 70/25.4))
    left, right = [fig.add_axes(bounds) for bounds in
                   [[.096,.237,.374,.575], [.551,.237,.329,.575]]]
    for panel, title, letter in [(left, '按提示的正确率选择策略', 'a'), (right, '同一策略在四种情景下的表现', 'b')]:
        panel.text(-.12,1.17,letter,transform=panel.transAxes,weight='bold',fontsize=12)
        panel.text(-.012,1.17,title,transform=panel.transAxes,weight='bold',fontsize=9.1)
        panel.spines[['top','right','left']].set_visible(False)
        panel.spines['bottom'].set_color('#A8B4BB')
        panel.tick_params(axis='y',length=0,pad=4)
        panel.tick_params(axis='x',length=2.5,pad=3,color='#A8B4BB')
        panel.set_axisbelow(True)
        panel.grid(axis='y',color=GRID,lw=.5)
        panel.set_xlim(.493,1.008)
        panel.set_ylim(-.15,5.85)
        panel.set_xticks([.5,.6,.7,.8,.9,1.],['50','60','70','80','90','100'])
        panel.set_yticks([0,1,2,3,4,5])
        panel.set_xlabel('实际提示正确率（%）',labelpad=5)
    left.set_ylabel(r'最坏遗憾（验证交叉熵 × $10^{-3}$）',labelpad=4)
    right.text(0,1.045,r'情景遗憾（验证交叉熵 × $10^{-3}$）', transform=right.transAxes,
               ha='left',color=MUTED,fontsize=7.25)
    diagonal = [r for r in read('scores.csv') if float(r['actual'])==float(r['assumed'])]
    x = np.array([float(r['actual']) for r in diagonal])
    fit = np.array([float(r['fit_worst'])*1000 for r in diagonal])
    fresh = np.array([float(r['new_worst'])*1000 for r in diagonal])
    left.axhline(fresh[0],ls=(0,(3,2)),color='#72838A',lw=.85)
    left.text(.76,fresh[0]+.13,'新种子检验（忽略提示）',color=MUTED,fontsize=7.4,ha='center')
    left.plot(x,fit,color=INK,lw=1.4)
    left.plot(x[1:],fresh[1:],color=TEAL,lw=1.8)
    left.plot(x[:2],fresh[:2],color=TEAL,lw=1,ls=':')
    left.plot(x[0],fresh[0],marker='o',ms=3.4,mfc='white',mec=TEAL)
    left.text(.80,4.28,'另用一批种子检验',color=TEAL,ha='center',fontsize=7.5)
    left.text(.74,1.87,'用来计算策略的种子',color=INK,ha='center',fontsize=7.5)
    for ys, col in [(fit,INK),(fresh,TEAL)]:
        left.plot([.8,1],ys[[30,50]],ls='none',marker='o',color=col,ms=3.3,clip_on=False)
    rows=read('fixed_rule_scenes.csv')
    specs=[('adamw','mnist',TEAL,'-','AdamW · 数字',0),
           ('adamw','fashion',TEAL,(0,(3,2)),'AdamW · 服饰',-.23),
           ('muon','mnist',RUST,'-','Muon · 数字',.21),
           ('muon','fashion',RUST,(0,(3,2)),'Muon · 服饰',0)]
    series={}
    for method,domain,color,ls,label,dy in specs:
        vals=np.array([float(r['new_regret'])*1000 for r in rows if
                       r['optimizer']==method and r['domain']==domain])
        right.plot(x, vals, color=color, ls=ls, lw=1.35)
        right.annotate(label, xy=(1,vals[-1]), xytext=(1.017, vals[-1]+dy),
                       annotation_clip=False, ha='left', va='center', color=color, fontsize=7,
                       arrowprops=dict(arrowstyle='-',color=color,lw=.65,shrinkA=0,shrinkB=1))
        series[method,domain]=vals
    first, second=series['adamw','mnist'],series['adamw','fashion']
    delta=first-second
    cross=np.interp(0,delta,x)
    height=np.interp(cross,x,first)
    right.plot(cross,height,'o',ms=4,mec=TEAL,mfc='white',mew=1,zorder=4)
    right.annotate('最不利的情景在此改变',xy=(cross,height),xytext=(.73,5.18),ha='center',
                   fontsize=7.5,color=INK,arrowprops=dict(arrowstyle='-',lw=.75,color=MUTED))
    right.text(.73,4.63,'≈ 73%',fontsize=7.0,ha='center',color=MUTED,
               bbox=dict(facecolor='white', edgecolor='none',pad=.6))
    fig.savefig(ROOT/'information.png',dpi=600)
    fig.savefig(ROOT/'information.svg')
    plt.close(fig)


if __name__=='__main__':
    main()

