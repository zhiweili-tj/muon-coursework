"""Figure 3. Compare the computed direction to both factors and measure the exact factor discrepancy.

Inputs are the full paired outputs of check_regression.py and its --exact-polar replay.
Each position (seed, covariance condition, update) is counted once. Empirical survival
rates below are descriptive counts of these positions and are not confidence intervals.
"""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
NAVY, TEAL, COPPER = "#233B49", "#22676C", "#A34E33"
GRAY, RULE = "#657176", "#D2D9DA"
STEPS = np.arange(1, 97)
CONDITIONS = (1, 16, 64)


def rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rr = list(csv.DictReader(f))
    data = {(int(r["condition"]), int(r["seed"]), int(r["step"])): [float(r[k]) for k in fields] for r in rr}
    if len(data) != len(rr) or not np.isfinite(list(data.values())).all():
        raise ValueError(f"Duplicate or non-finite positions in {path}")
    return data


def load(results):
    raw = rows(results/"regression_directions.csv", ["error_to_momentum", "error_to_gradient"])
    exact = rows(results/"regression_exact_polar.csv", ["exact_polar_distance"])
    seeds = sorted({s for _, s, _ in raw})
    if len(seeds) != 12 or raw.keys() != exact.keys() or raw.keys() != set(product(CONDITIONS, seeds, STEPS)):
        raise ValueError("Expected both distances at every one of 12 seeds × 3 conditions × 96 steps.")
    order = list(product(CONDITIONS, seeds, STEPS))
    q = np.array([raw[k] for k in order]).reshape(3, len(seeds), len(STEPS), 2)
    p = np.array([exact[k] for k in order]).reshape(q.shape[:-1])
    if np.any(p<0) or np.any(q<0) or np.any(np.abs(q[...,1]-q[...,0]) > p+1e-10):
        raise ValueError("Invalid spectral distances or triangle inequality.")
    return q, p


def style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((n for n in ("Hiragino Sans GB", "Microsoft YaHei","Noto Sans CJK SC",
                 "Source Han Sans SC", "PingFang SC", "WenQuanYi Micro Hei", "SimHei") if n in names), None)
    if not font:
        raise RuntimeError("Chinese labels require a Chinese font (e.g. Noto Sans CJK SC).")
    plt.rcParams.update({"font.family":[font, "DejaVu Sans"], "font.size":8.3,
        "axes.labelsize":8.4,"xtick.labelsize":7.7,"ytick.labelsize":7.7,
        "text.color":NAVY,"axes.labelcolor":NAVY, "axes.edgecolor":GRAY,
        "axes.spines.top":False,"axes.spines.right":False, "axes.linewidth":.62,
        "xtick.color":GRAY,"ytick.color":GRAY,"xtick.major.width":.6,"ytick.major.width":.6,
        "xtick.major.size":2.5,"ytick.major.size":2.5,"xtick.major.pad":2.4,"ytick.major.pad":2.4,
        "mathtext.fontset":"dejavusans","svg.fonttype":"none", "svg.hashsalt":"regression-directions-2026",
        "pdf.fonttype":3,"savefig.facecolor":"white"})


def base(q):
    style()
    fig=plt.figure(figsize=(158/25.4,61/25.4))
    left=fig.add_axes([.082,.230,.37,.566])
    right=fig.add_axes([.619,.230,.36,.566])
    fig.text(.022,.929,"a   实际方向与两个参照的距离",ha="left",va="center",weight="bold",fontsize=9.25)
    fig.text(.542,.929,"b   两个精确极因子的距离",ha="left",va="center",weight="bold",fontsize=9.25)
    lines=[(0,TEAL,(0,(3.6,2.1))),(1,COPPER,"-")]
    for j,col,ls in lines:
        lo, med, hi=np.quantile(q[2,:,:,j],[.25,.5,.75],axis=0)
        left.fill_between(STEPS,lo,hi,color=col,alpha=.15,lw=0,zorder=2)
        left.plot(STEPS,med,color=col,ls=ls,lw=1.15,zorder=3)
    left.axhline(1,color=GRAY,ls=(0,(2,2)),lw=.62,zorder=1)
    left.set(xlim=(1,96),ylim=(0,2.32),xticks=[1,24,48,72,96],yticks=[0,1,2],
             xlabel="更新步数",ylabel="谱范数距离")
    left.text(32,2.095,"相对完整梯度",color=COPPER,va="center",fontsize=8.0)
    left.text(51,.536,"相对动量",color=TEAL,va="center",fontsize=8.0)
    left.text(92,1.07,"阈值 1",color=GRAY,va="bottom",ha="right",fontsize=7.25)
    return fig,right


def survival(ax,p):
    # Exact empirical Pr[D >= x]: left-continuous at support values. The line drops
    # immediately to the right of each observed distance and includes no smoothing.
    values=p.ravel()
    v, counts=np.unique(values,return_counts=True)
    observed_ge=(len(values)-np.r_[0,np.cumsum(counts[:-1])])*100/len(values)
    xy=np.r_[0, v, 2.]
    yy=np.r_[100, observed_ge, 0]
    ax.step(xy,yy,where="pre",color=COPPER,lw=1.5,zorder=3)
    frac=np.mean(values>=1)*100
    ax.vlines(1,0,frac,color=GRAY,ls=(0,(2,2)),lw=.69)
    ax.scatter([1],[frac],marker="o",s=19,color=COPPER,edgecolor="white",linewidth=.5,zorder=4)
    ax.annotate(f"{frac:.1f}%",(1,frac),xytext=(5,-6),textcoords="offset points",
                color=COPPER,weight="bold",fontsize=9.2,ha="left",va="top")
    ax.set(xlim=(0,2.04),ylim=(0,104),xticks=[0,.5,1,1.5,2],yticks=[0,25,50,75,100],
           xlabel="距离阈值",ylabel="达到阈值的位置占比（%）")
    ax.set_xticklabels(["0","0.5","1","1.5","2"])
    ax.grid(axis="y",color=RULE,lw=.47)
    ax.set_axisbelow(True)


def draw(results,output):
    q,p=load(results)
    fig,ax=base(q)
    survival(ax,p)
    output.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","png","svg"):
        fig.savefig(output/f"regression_directions.{ext}",dpi=400)
    plt.close(fig)
    print("Exact D >= 1 by condition:",[(k,int((a>=1).sum()),a.size) for k,a in zip(CONDITIONS,p)])
    print("Entire set:",int((p>=1).sum()),"/",p.size)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--output",type=Path,default=ROOT/"figures")
    args=ap.parse_args()
    draw(args.results,args.output)
