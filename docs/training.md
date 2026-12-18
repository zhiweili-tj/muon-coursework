# 从头训练与验证

[返回首页](../README.md) · [按页码查图表](figures-and-tables.md)

**只核对论文数值时，用首页命令即可。** 本页适合想重新生成训练记录的读者。矩阵回归可在本地生成数据，图像和字符模型需要另备公开数据。所有命令从仓库根目录执行。

## 矩阵回归

使用[正文环境](figures-and-tables.md)。运行 `python source/reproduce.py` 会重算图 2 和图 3 的回归轨迹，并为表 1 重新比较五档和十七档学习率。为和论文对齐，程序读取原来的种子、参考终点和选参记录。输出在 `reproduced/main/results/`。

如需重跑附录 B 的换基实验，先看[条件数和随机种子的设置](../拓展实验_矩阵与预算/rotation/README.md)。`python 拓展实验_矩阵与预算/rotation/run_rotation.py` 会写入该脚本所在目录。建议用单独的解压目录，保留原始记录供比较。

## 图像和字符模型的环境

使用单独的 Python 3.12 环境。原实验使用 NumPy 1.26.4 和 PyTorch 2.3.0，具体版本见 [requirements.txt](../requirements.txt)。下列命令适用于 macOS 和 Linux。

```sh
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell 可以运行 `py -3.12 -m venv .venv-train`，再用 `.\.venv-train\Scripts\python.exe` 替换本页命令开头的 `python`。

## MNIST 与 Fashion-MNIST

先运行 `python source/fetch_image_inputs.py`。它通过系统的 `curl` 下载缺少的 8 个 IDX 压缩文件，核对字节数和 MD5。若手动准备，按[文件清单](../results/image_boundary_inputs.csv)保留原文件名，不用解压。

| 数据集 | 存放位置 |
| --- | --- |
| MNIST | `preparation/supplement_plan_20261115/data/mnist/` |
| Fashion-MNIST | `preparation/coursework_completion_20261112/data/` |

每项任务用 54000 张图训练、6000 张图选参，官方测试集只用于最终评价。保留仓库中的划分文件。限时训练请逐项运行，不要在同一台机器上同时启动多组任务。部分脚本会跳过已完成的种子，如需重新跑一轮，请使用新的工作目录。

### 第 5 页表 2 · 重新计时

```sh
python source/paired_time_rates.py
python source/summarize_paired_time_rates.py --timed reproduced/paired_time_rates
```

在 `reproduced/paired_time_rates/paired_time_rates_summary.csv` 中比较 `mean_timed_large_ce` 与 `mean_timed_small_ce`。这两列来自新跑的 10 秒训练，固定步数的列仍读仓库中的原记录。原计时机器为 Apple M5，CPU 使用两个线程。更换设备后，10 秒内完成的步数和交叉熵可能不同。

### 第 6 页图 4 · 重跑两批种子

```sh
python source/fashion_schedule_trajectory.py run
python source/confirm_fashion_schedule.py run
python source/plot_fashion_schedule.py --input reproduced/fashion_schedule/fashion_schedule_trajectory.csv --confirmation reproduced/fashion_confirm/fashion_schedule_confirm_runs.csv --figures reproduced/fashion_figures
```

第一条命令生成左图所用五个种子的训练轨迹。第二条命令在另外六个种子上比较两万步时的验证损失。最后一条同时指定两份新记录，生成 `reproduced/fashion_figures/fashion_schedule_paths.pdf`。

### 第 14 页表 B2、图 B4 和表 B3

```sh
python source/image_lr_boundary.py --budget steps --output reproduced/image_boundary
python source/image_lr_boundary.py --budget time --output reproduced/image_boundary
python source/summarize_image_boundary.py --results reproduced/image_boundary
python source/long_step_rates.py
python source/repeat_peak_selection.py train
```

- 表 B2 的首轮选参和确认结果写入 `reproduced/image_boundary/`。要用这轮新生成的 3600 步记录与表 2 的新计时结果配对，再运行 `python source/summarize_paired_time_rates.py --fixed reproduced/image_boundary --timed reproduced/paired_time_rates`。
- 图 B4 还要用表 2 的限时训练。完成两部分后运行 `python source/horizon_effects.py --historical reproduced/image_boundary --timed reproduced/paired_time_rates --extended reproduced/long_step_rates --output reproduced/horizon_effects --figures reproduced/figures`。
- 表 B3 用新开发种子重新选学习率，输出在 `reproduced/peak_selection/`。只用验证集选参。

表 C2 的训练入口是 `python source/equal_time_checks.py --train`，输出在 `reproduced/equal_time_checks/`。省略 `--train` 时只核对已有的抽样记录并重新汇总。

## 第 15 页的字符预测

先按[语料来源](../preparation/experiments/data/provenance.json)取得 [Tiny Shakespeare 原文](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)，保存为 `preparation/experiments/data/tinyshakespeare.txt`。程序使用前 90% 训练，随后 5% 验证。

`拓展实验_矩阵与预算/context/run_context.py` 支持接着已有记录训练。要从头运行，请在单独解压的目录中把 `context/results.csv` 改名留存，再从仓库根目录运行以下命令。

```sh
python 拓展实验_矩阵与预算/context/run_context.py
```

对照[实验设计](../拓展实验_矩阵与预算/context/DESIGN.md)和同目录生成的 `results.csv`、`effects.csv`。论文采用六对种子、每次 900 步、4096 个相同验证位置的记录。比较时请筛选 `group=all`。
