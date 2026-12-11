"""Summarize category-specific classification errors for the original warmup."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import t

from plot_examples import LABELS, COLORS, TITLES, style, INK, MUTED

ROOT = Path(__file__).resolve().parent
GROUP = ["dataset","seed","method"]


def summarize():
    records = pd.read_csv(ROOT.parent/"warmup/confusion.csv")
    counts = records.loc[records.warmup == 360].copy()
    assert set(counts.method)=={"adamw","muon"} and set(counts.dataset)==set(LABELS)
    assert len(counts)==2400 and not counts.duplicated(GROUP+["true","pred"]).any()
    assert (counts.groupby(GROUP)["count"].sum()==6000).all()
    assert (counts.groupby(["dataset","method"]).seed.nunique()==6).all()
    assert set(counts.true) == set(counts.pred) == set(range(10))
    archived = pd.read_csv(ROOT.parent/"anytime/records/curves.csv")
    archived = archived[archived.step==1200].set_index(GROUP).accuracy.sort_index()
    observed = (counts[counts.true==counts.pred].groupby(GROUP)["count"].sum()/6000).sort_index()
    assert observed.index.equals(archived.index)
    np.testing.assert_allclose(observed,archived,rtol=0,atol=1e-12)
    per_class = GROUP+["true"]
    counts["n_examples"] = counts.groupby(per_class)["count"].transform("sum")
    assert (counts.groupby(["dataset","true"]).n_examples.nunique()==1).all()
    counts["percent"] = 100*counts["count"]/counts["n_examples"]
    rates = counts[counts.true!=counts.pred].copy()
    seed = rates.groupby(per_class).percent.sum().unstack("method").reset_index()
    seed["paired_difference_pp"] = seed.muon-seed.adamw
    denominators = counts.groupby(["dataset","true"]).n_examples.first()
    seed = seed.join(denominators,on=["dataset","true"])
    seed["true_name"] = [LABELS[d][i] for d,i in zip(seed.dataset,seed.true)]
    seed.to_csv(ROOT/"class_errors_by_seed.csv",index=False)
    summary = seed.groupby(["dataset","true","true_name"],sort=False).agg(
        n_examples=("n_examples","first"),n_seeds=("seed","nunique"),
        adamw=("adamw","mean"),muon=("muon","mean"),
        mean=("paired_difference_pp","mean"),sd=("paired_difference_pp","std")).reset_index()
    half = t.ppf(.975,5)*summary.sd/np.sqrt(summary.n_seeds)
    summary["low"] = summary["mean"]-half
    summary["high"] = summary["mean"]+half
    summary.to_csv(ROOT/"class_error_estimates.csv",index=False)
    directions = rates.groupby(["dataset","true","pred","method"]).percent.mean().unstack().reset_index()
    directions["pooled_mean"] = (directions.adamw+directions.muon)*.5
    directions["true_name"]=[LABELS[d][i] for d,i in zip(directions.dataset,directions.true)]
    directions["pred_name"]=[LABELS[d][i] for d,i in zip(directions.dataset,directions.pred)]
    directions=directions.sort_values(["dataset","pooled_mean","true","pred"],ascending=[True,False,True,True])
    directions["rank"]=directions.groupby("dataset").cumcount()+1
    directions.to_csv(ROOT/"directional_confusions.csv",index=False)
    return summary,directions


def draw(summary, directions):
    style()
    fig=plt.figure(figsize=(158/25.4,99/25.4))
    lo,hi=summary.low.min(),summary.high.max()
    pad=(hi-lo)*.06
    for j,dataset in enumerate(LABELS):
        group=summary[summary.dataset==dataset].sort_values("true")
        color=COLORS[dataset]
        left=.015+.503*j
        fig.text(left,.949,"ab"[j],size=10,weight="bold")
        fig.text(left+.032,.949,TITLES[dataset],size=9.1,color=color,weight="bold")
        ax=fig.add_axes([left+.087,.476,.365,.402])
        ax.spines[["left","right","top"]].set_visible(False)
        ax.axvline(0,color=MUTED,ls=(0,(2,2)),lw=.8)
        ax.set_axisbelow(True)
        ax.xaxis.grid(color="#E7ECEC",lw=.55)
        vals=group["mean"].to_numpy(); y=np.arange(10)
        ax.errorbar(vals,y,xerr=np.vstack([vals-group.low,group.high-vals]),
                    fmt="o",ms=3.2,color=color,lw=1,elinewidth=1,capsize=1.6,zorder=3)
        ax.set(ylim=(9.7,-.7),xlim=(lo-pad,hi+pad))
        ax.set_yticks(y,group.true_name,fontsize=6.7)
        ax.tick_params(axis="y",length=0,pad=2)
        ax.tick_params(axis="x",length=2,pad=1.7,labelsize=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
        ax.set_xlabel("类别错分率之差（Muon − AdamW，百分点）",size=6.95,labelpad=3)
        table=fig.add_axes([left+.005,.055,.457,.257]);table.set(xlim=(0,1),ylim=(0,1));table.axis("off")
        table.text(0,.97,"最常见的定向误判",weight="semibold",size=7.6)
        for x,title,align in [(0,"真实类别  →  预测类别","left"),(.745,"AdamW","right"),(.992,"Muon","right")]:
            table.text(x,.74,title,size=7,color=MUTED,ha=align)
        table.plot([0,1],[.66,.66],color="#CCD7D8",lw=.65)
        top=directions[(directions.dataset==dataset)&(directions["rank"]<=3)]
        for k,row in enumerate(top.itertuples()):
            base=.493-.219*k
            table.text(0,base,f"{row.true_name}  →  {row.pred_name}",size=7.1)
            table.text(.745,base,f"{row.adamw:.1f}%",ha="right",size=7.2)
            table.text(.992,base,f"{row.muon:.1f}%",ha="right",size=7.2)
    for ext in ("png","svg"):
        fig.savefig(ROOT/f"class_errors.{ext}",dpi=600)
    plt.close(fig)


if __name__=="__main__":
    draw(*summarize())
