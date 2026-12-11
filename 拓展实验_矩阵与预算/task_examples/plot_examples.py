"""Show one observed validation image per class with its source index."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import numpy as np

ROOT = Path(__file__).resolve().parent
PREP = ROOT.parents[1] / "preparation"
sys.path.insert(0, str(PREP / "coursework_completion_20261112/source"))
from fashion_experiment import read_idx

LABELS = {"mnist": tuple(map(str, range(10))),
          "fashion": ("T恤／上衣", "长裤", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴")}
TITLES = {"mnist": "MNIST", "fashion": "Fashion-MNIST"}
COLORS = {"mnist": "#176A6B", "fashion": "#A6553C"}
DATA = {"mnist": PREP/"supplement_plan_20261115/data/mnist",
        "fashion": PREP/"coursework_completion_20261112/data"}
SPLITS = {"mnist": PREP/"supplement_plan_20261115/results/transfer_mnist/split_indices.npz",
          "fashion": PREP/"coursework_completion_20261112/results/split_indices.npz"}
INK, MUTED = "#243846", "#576E75"


def style():
    names = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next(name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei") if name in names)
    plt.rcParams.update({"font.family":[cjk,"DejaVu Sans"], "font.size":8, "text.color":INK,
                         "axes.labelcolor":INK, "axes.edgecolor":MUTED, "axes.linewidth":.65,
                         "xtick.color":MUTED, "ytick.color":INK, "svg.fonttype":"none",
                         "savefig.facecolor":"white"})


def main():
    style()
    width, height = 158, 63
    fig = plt.figure(figsize=(width/25.4,height/25.4))
    rows=[]
    for j, dataset in enumerate(LABELS):
        images = read_idx(DATA[dataset] / "train-images-idx3-ubyte.gz")
        labels = read_idx(DATA[dataset] / "train-labels-idx1-ubyte.gz")
        with np.load(SPLITS[dataset]) as split:
            valid = split["validation"]
        assert len(np.unique(valid)) == 6000 and images.shape == (60000,28,28)
        y0 = .585 - .49*j
        fig.text(.022, y0+.32, ("a" if j==0 else "b"), fontsize=11, weight="bold")
        fig.text(.056, y0+.32, TITLES[dataset], fontsize=9, weight="bold",color=COLORS[dataset])
        fig.text(.30, y0+.32, ("辨认手写数字" if j==0 else "识别服饰种类"), fontsize=8.4)
        for k,name in enumerate(LABELS[dataset]):
            source_id = int(valid[labels[valid]==k].min())
            x = .018+.097*k
            ax = fig.add_axes([x, y0, .083, .083*width/height])
            ax.imshow(images[source_id],cmap="gray",vmin=0,vmax=255,interpolation="nearest")
            ax.axis("off")
            fig.text(x+.0415,y0-.032,name,ha="center",va="top",size=7.5)
            rows.append(dict(dataset=dataset,label_id=k,label=name,source_train_index=source_id,
                             validation_position=int(np.where(valid==source_id)[0][0])))
    for ext in ("png","svg"):
        fig.savefig(ROOT/f"task_examples.{ext}",dpi=600)
    plt.close(fig)
    with (ROOT/"example_indices.csv").open("w",newline="",encoding="utf-8") as handle:
        out=csv.DictWriter(handle,fieldnames=rows[0]); out.writeheader(); out.writerows(rows)


if __name__=="__main__":
    main()
