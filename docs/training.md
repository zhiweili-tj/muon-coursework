# 从头训练与验证

[返回首页](../README.md) · [按实验查图表](figures-and-tables.md)

只核对正文的主要结果时，在 `simulation.zip` 解压目录运行 `python check_discussion.py` 即可。[核对脚本](../check_discussion.py)只用 Python 标准库读取现有记录。

以下命令用于重新生成训练记录，均从解压目录执行。矩阵回归可在本地生成数据，图像和字符模型需要另备公开数据。

## 矩阵回归

使用[正文环境](figures-and-tables.md)。运行 `python source/reproduce.py` 会重算图 3 和图 5 的回归轨迹，并为表 3 重新比较五档和十七档学习率，还会重跑表 4 的六档动量对照。为和论文对齐，程序读取原来的种子、参考终点和选参记录。输出在 `reproduced/main/results/`。

要重新生成图 4a 的等长试走记录和图 6 的终点，请在单独解压的目录中运行 `python source/momentum_steps.py`。该命令会重跑回归并更新 `results/momentum_trials.csv`、`results/momentum_endpoints.csv` 及图件。后一份记录可用于核对固定原更新矩阵、只缩短步长时的距离差上界。

如需重算共用峰值 0.1 时第 96 步的训练损失，接着运行 `python source/direction_linesearch.py` 和 `python source/reverse_path_linesearch.py`，最后运行 `python source/redraw.py 4 6` 更新图 4 和图 6。两条轨迹分别写入 [direction_linesearch_steps.csv](../results/direction_linesearch_steps.csv) 和 [reverse_path_steps.csv](../results/reverse_path_steps.csv)。

如需重跑图 S2 的换基实验，先看[条件数和随机种子的设置](../拓展实验_矩阵与预算/rotation/README.md)。`python 拓展实验_矩阵与预算/rotation/run_rotation.py` 会写入该脚本所在目录。建议用单独的解压目录，保留原始记录供比较。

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

### 表 6 · 重新计时

```sh
python source/paired_time_rates.py
python source/summarize_paired_time_rates.py --timed reproduced/paired_time_rates
```

在 `reproduced/paired_time_rates/paired_time_rates_summary.csv` 中比较 `mean_timed_large_ce` 与 `mean_timed_small_ce`。这两列来自新跑的 10 秒训练，固定步数的列仍读仓库中的原记录。原计时机器为 Apple M5，CPU 使用两个线程。更换设备后，10 秒内完成的步数和交叉熵可能不同。两项任务另有统一训练 20000 步的对照，见下文图 7 的命令。

### 图 8 · 重跑两批种子

```sh
python source/fashion_schedule_trajectory.py run
python source/confirm_fashion_schedule.py run
python source/plot_fashion_schedule.py --input reproduced/fashion_schedule/fashion_schedule_trajectory.csv --confirmation reproduced/fashion_confirm/fashion_schedule_confirm_runs.csv --figures reproduced/fashion_figures
```

第一条命令生成图 8a 所用五个种子的轨迹。两套日程都训练 20000 步，短日程在第 3600 步降至末值后保持不变，长日程到第 20000 步才降至末值。第二条命令在另外六个种子上比较终点的验证损失，对应图 8b。错分分析使用第一条命令保存的 `validation_wrong_ce_mass` 和 `validation_correct_ce_mass`。最后一条同时指定两份新记录，生成 `reproduced/fashion_figures/fashion_schedule_paths.pdf`。

### 表 5、图 7 和补充研究表 S1

```sh
python source/image_lr_boundary.py --budget steps --output reproduced/image_boundary
python source/image_lr_boundary.py --budget time --output reproduced/image_boundary
python source/summarize_image_boundary.py --results reproduced/image_boundary
python source/long_step_rates.py
python source/repeat_peak_selection.py train
```

- 表 S1 的首轮选参和确认结果写入 `reproduced/image_boundary/`。要用这轮新生成的 3600 步记录与表 6 的新计时结果配对，再运行 `python source/summarize_paired_time_rates.py --fixed reproduced/image_boundary --timed reproduced/paired_time_rates`。
- 图 7 比较两项任务各训练 3600 步、10 秒和 20000 步时两档峰值的测试损失差。`python source/long_step_rates.py` 生成两项任务训练 20000 步的记录，另两组用上面的固定步数记录和表 6 的限时训练记录。备齐三组记录后运行 `python source/horizon_effects.py --historical reproduced/image_boundary --timed reproduced/paired_time_rates --extended reproduced/long_step_rates --output reproduced/horizon_effects --figures reproduced/figures`。
- 表 5 用新开发种子重新选学习率，输出在 `reproduced/peak_selection/`。只用验证集选参。

### 表 S3 · 重新比较步长检查的代价

表 S3 的训练入口是 `python source/equal_time_checks.py --train`，输出在 `reproduced/equal_time_checks/`。省略 `--train` 时，程序用 PyTorch 核对抽样序列，读取原有记录并将配对结果与汇总表写回 `results/`。这一步无需下载原始图像。

## 补充研究表 S4 · 小型 Transformer 字符预测

先按[语料来源](../preparation/experiments/data/provenance.json)取得 [Tiny Shakespeare 原文](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)，保存为 `preparation/experiments/data/tinyshakespeare.txt`。程序使用前 90% 训练，随后 5% 验证。

`拓展实验_矩阵与预算/context/run_context.py` 支持接着已有记录训练。要从头运行，请在单独解压的目录中把 `拓展实验_矩阵与预算/context/results.csv` 改名留存，再从仓库根目录运行以下命令。

```sh
python 拓展实验_矩阵与预算/context/run_context.py
```

按[实验设计](../拓展实验_矩阵与预算/context/DESIGN.md)，每个种子分别训练纯 AdamW 和混合组各 900 步，共六对模型。训练时每段长 64 个字符。验证时，同一模型在相同的 4096 个目标位置分别读取前 1、4、16、64 个字符，四档上文共用这次训练得到的模型。

在 [results.csv](../拓展实验_矩阵与预算/context/results.csv) 中筛选 `group=all`，按种子、上文长度和方法应有 48 行。`method=Muon` 表示混合组。对照 [effects.csv](../拓展实验_矩阵与预算/context/effects.csv) 中的 `muon_minus_adamw_L1`、`muon_minus_adamw_L4`、`muon_minus_adamw_L16` 和 `muon_minus_adamw_L64` 时，表 S4 采用纯 AdamW 减混合组，须将均值和区间端点取负并互换端点。预设主要比较 `context_gain_interaction_L4_L64` 直接给出从 4 到 64 个字符时混合组降幅减纯 AdamW 降幅。各项数值及区间见[复现指南](figures-and-tables.md)。
