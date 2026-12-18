"""Two-panel publication figure of path deviations and paired population risks."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parent
INK, FADE, TEAL, RUST = "#253747", "#647479", "#176A6B", "#AF593D"


def figure():
    with (ROOT/"endpoints.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    fonts={f.name for f in font_manager.fontManager.ttflist}
    cjk=next((f for f in ('Hiragino Sans GB', 'Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC', 'PingFang SC', 'WenQuanYi Micro Hei', 'SimHei') if f in fonts), None)
    if not cjk:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC and restart Matplotlib.")
    plt.rcParams.update({"font.family":[cjk,"DejaVu Sans"],"font.size":8.3,"axes.labelsize":8.5,
                         "text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":FADE,
                         "xtick.color":FADE,"ytick.color":FADE,"axes.linewidth":.65,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "xtick.major.size":2.6,"ytick.major.size":2.6,"xtick.major.pad":2.4,
                         "svg.fonttype":"none","mathtext.fontset":"dejavusans"})
    fig=plt.figure(figsize=(158/25.4,69/25.4))
    for xpos,letter,title in ((.01,"a","坐标变换与训练轨迹"),(.525,"b","旋转后的终点预测误差")):
        fig.text(xpos,.955,letter,fontsize=10,fontweight="bold",va="top")
        fig.text(xpos+.035,.955,title,fontsize=9,fontweight="bold",va="top")
    left=fig.add_axes([.10,.205,.382,.595])
    right=fig.add_axes([.611,.205,.356,.595])
    angles=[0,15,30,45,60,90]
    for method,colour,marker,line in (("AdamW",RUST,"o","-"),("Muon",TEAL,"D","--")):
        def values(k,a,item):
            selected=[float(r[item]) for r in rows if r["method"]==method
                      and int(r["condition"])==k and int(r["angle"])==a]
            assert len(selected)==12
            return np.array(selected)
        quart=np.array([np.quantile(100*values(64,a,"path_error"),[.25,.5,.75]) for a in angles])
        left.fill_between(angles,quart[:,0],quart[:,2],color=colour,linewidth=0,alpha=.14)
        left.plot(angles,quart[:,1],ls=line,marker=marker,markersize=3,lw=1.15,color=colour,label=method)
        # Jitter only the two negative-control marks to avoid overprinting.
        xperm=-20+(-1 if method=="AdamW" else 1)
        left.plot(xperm,np.median(100*values(64,-1,"path_error")),marker=marker,color=colour,
                  ms=3.8,markerfacecolor="white",mew=1)
        for i,k in enumerate((1,16,64)):
            data=values(k,90,"final_ratio")
            offset=-.12 if method=="AdamW" else .12
            x=i+offset
            jitter=np.linspace(-.060,.060,len(data))
            right.scatter(x+jitter,data,s=12,alpha=.65,facecolors="none",edgecolors=colour,
                          marker=marker,lw=.65,zorder=2)
            low,mid,high=np.quantile(data,[.25,.5,.75])
            right.plot([x,x],[low,high],color=colour,lw=1.5,zorder=3)
            right.scatter(x,mid,color=colour,marker=marker,s=18,edgecolors="white",lw=.45,zorder=4)
    left.axvline(-9,ls=(0,(2,3)),lw=.65,color="#BBC6C6")
    left.set(xlabel="换基角度（度）",ylabel="相对轨迹偏移（%）",ylim=(-2.5,44),
             xlim=(-27,95),yticks=[0,10,20,30,40],xticks=[-20,0,30,60,90],
             xticklabels=["置换","0","30","60","90"])
    left.legend(loc="center right",bbox_to_anchor=(1,.37),frameon=False,fontsize=8,
                handlelength=1.6,borderaxespad=0,labelspacing=.45)
    right.set(yscale="log",ylim=(.63,24),xlim=(-.42,2.42),
              xlabel=r"输入协方差条件数 $\kappa$",ylabel="终点风险比（换基 / 原基）",
              xticks=[0,1,2],xticklabels=["1","16","64"])
    right.set_yticks([1,2,4,8,16],labels=["1","2","4","8","16"])
    right.yaxis.set_minor_locator(NullLocator())
    right.axhline(1,zorder=0,lw=.7,ls=(0,(2,3)),color="#8D9D9E")
    for p in (left,right):
        p.spines["left"].set_bounds(*(p.get_yticks()[[0,-1]]))
    fig.savefig(ROOT/"rotation.png",dpi=600,facecolor="white")
    fig.savefig(ROOT/"rotation.svg",facecolor="white")
    fig.savefig(ROOT/"rotation.pdf",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    figure()

