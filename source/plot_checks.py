"""Plot replayed directions and the original class errors, with the report styles."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from course_evidence import ROOT, FIG, TASKS, BLUE, TEAL, RUST, GRAY, style, export, read_records


def directions():
    from plot_regression_directions import draw
    draw(ROOT / "results", FIG)


def class_errors():
    rows=read_records("task_examples/class_error_estimates.csv")
    fig,axes=plt.subplots(1,2,figsize=(7.35,3.0),sharex=True)
    fig.subplots_adjust(left=.075,right=.985,top=.84,bottom=.19,wspace=.39)
    for j,(task,label) in enumerate(TASKS):
        ax=axes[j]
        sub=sorted([r for r in rows if r["dataset"]==task],key=lambda r:int(r["true"]))
        y=np.arange(len(sub))
        mid,lo,hi=(np.array([float(r[name]) for r in sub]) for name in ("mean","low","high"))
        ax.errorbar(mid,y,xerr=[mid-lo,hi-mid],fmt="o" if j==0 else "s",
                    color=TEAL if j==0 else RUST,ms=3.7,capsize=2,lw=1)
        ax.axvline(0,color=GRAY,ls="--",lw=.8)
        ax.grid(axis="x",color="#DFE5E6",lw=.6)
        ax.set(yticks=y,yticklabels=[r["true_name"] for r in sub],ylim=(9.65,-.65),xlabel="错分率差（百分点）")
        ax.tick_params(axis="y",length=0,pad=3)
        ax.set_title(f"{'a' if j==0 else 'b'}   {label}",loc="left",fontsize=11)
    export(fig,"class_errors")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    style()
    directions()
    class_errors()
