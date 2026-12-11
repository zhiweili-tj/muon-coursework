"""Summarize per-seed interactions and plot the schedule intervention."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
INK, GRAY, TEAL, RUST = '#253747', '#5A7077', '#176A6B', '#AF593D'


def paired_effects(frame):
    rows, summary = [], []
    for horizon, sub in [('uniform', frame), ('fixed', frame[frame.step==1200])]:
        paired = sub.groupby(['dataset','seed','warmup','method']).ce.mean().unstack()
        paired['gap'] = paired.muon - paired.adamw
        g = paired.gap.unstack().rename(columns={60:'short',360:'original'})
        g['interaction'] = g.short - g.original
        g['horizon'] = horizon
        rows.append(g.reset_index())
        for dataset, sample in g.groupby(level='dataset'):
            assert len(sample)==6
            for contrast in ['original','short','interaction']:
                v = sample[contrast]
                half = t.ppf(.975,5)*v.std()/np.sqrt(6)
                summary.append(dict(dataset=dataset,horizon=horizon,contrast=contrast,
                                    mean=v.mean(),low=v.mean()-half,high=v.mean()+half,
                                    n_negative=int((v<0).sum()),n=len(v)))
    seeds=pd.concat(rows, ignore_index=True)
    seeds.to_csv(HERE/'paired.csv',index=False)
    pd.DataFrame(summary).to_csv(HERE/'effects.csv',index=False)
    return seeds


def draw(seeds, schedule):
    found = {f.name for f in font_manager.fontManager.ttflist}
    chinese = next(f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if f in found)
    plt.rcParams.update({'font.family':[chinese,'DejaVu Sans'],'font.size':8,
                         'text.color':INK,'axes.labelcolor':INK,'xtick.color':GRAY,'ytick.color':GRAY,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':GRAY,
                         'axes.linewidth':.65,'xtick.major.size':2.5,'ytick.major.size':2.5,
                         'svg.fonttype':'none','savefig.facecolor':'white'})
    fig = plt.figure(figsize=(158/25.4,70/25.4))
    for x,letter,title in [(.018,'a','学习率怎样升到峰值'),(.504,'b','随机停止时的平均损失差')]:
        fig.text(x,.925,letter,weight='bold',size=10.1)
        fig.text(x+.032,.925,title,weight='bold',size=8.6)
    ax=fig.add_axes([.095,.245,.347,.51])
    ax.fill_between(schedule.step.to_numpy(),schedule.original.to_numpy(),schedule.short.to_numpy(),
                    color='#dce9e8',zorder=0)
    ax.plot(schedule.step,schedule.original,color=GRAY,ls=(0,(3,2)),lw=1.5,label='约 360 步')
    ax.plot(schedule.step,schedule.short,color=TEAL,lw=1.45,label='60 步')
    ax.set(xlabel='训练步数',ylabel='学习率 / 峰值',xlim=(0,1200),ylim=(-.02,1.06))
    ax.set_xticks([0,360,800,1200])
    ax.set_yticks([0,.5,1.])
    ax.annotate('第 361 步起重合',xy=(840,schedule.original.iloc[839]),
                xytext=(745,.59),ha='center',fontsize=7,color=GRAY,
                arrowprops=dict(arrowstyle='-',lw=.65,color=GRAY))
    ax.legend(loc='upper left',bbox_to_anchor=(-.05,1.30),frameon=False,ncol=2,fontsize=7.2,
              handlelength=1.65,columnspacing=1.1,handletextpad=.35)
    bx=fig.add_axes([.592,.245,.377,.51])
    subset=seeds[seeds.horizon=='uniform']
    for i,(dataset,name,color) in enumerate([('mnist','MNIST',TEAL),('fashion','Fashion-MNIST',RUST)]):
        sample=subset[subset.dataset==dataset][['original','short']].to_numpy()
        x=np.array([0,1])+2.4*i
        for vals in sample:
            bx.plot(x,vals,color=color,lw=.55,alpha=.36,marker='o',ms=2.8,
                    markerfacecolor='white',markeredgewidth=.75,zorder=2)
        bx.plot(x,sample.mean(0),color=color,lw=1.8,marker='D',ms=4.0,zorder=3)
        bx.text(x.mean(),1.10,name,color=color,ha='center',weight='bold',fontsize=7.5,
                transform=bx.get_xaxis_transform())
    bx.axhline(0,color=GRAY,ls=(0,(2,2)),lw=.65,zorder=1)
    bx.set_xticks([0,1,2.4,3.4],labels=['360','60','360','60'])
    bx.set_xlabel('预热步数')
    bx.set_ylabel('交叉熵差（Muon − AdamW）')
    bx.set_xlim(-.25,3.65)
    bx.yaxis.set_major_locator(MaxNLocator(4))
    for panel in [ax,bx]:
        panel.grid(axis='y',color='#e3e8e8',lw=.55)
        panel.set_axisbelow(True)
    for ext in ['png','svg']:
        fig.savefig(HERE/('warmup.'+ext),dpi=600)
    plt.close(fig)


if __name__=='__main__':
    frame=pd.read_csv(HERE/'curves.csv')
    assert len(frame)==1152 and not frame.duplicated(['dataset','seed','method','warmup','step']).any()
    draw(paired_effects(frame),pd.read_csv(HERE/'schedule.csv'))
