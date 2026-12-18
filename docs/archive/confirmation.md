# 12 月 1 日的独立复验

[早期实验目录](README.md) · [查看定稿图表](../figures-and-tables.md)

> 以下为早期记录。图表编号和“本版”指当时的稿件，命令从仓库根目录执行。

在本仿真包的解压目录运行。回归和收敛轨迹由 NumPy 生成，绘图使用 NumPy、Matplotlib 和系统中文字体。归档数据足以复算新表、重画图 9。重训图像模型还需要 PyTorch 和原始 IDX 训练图像。

| 要核查的结果 | 命令 | 主要输出 |
| --- | --- | --- |
| 完整梯度下方向内积、方向谱范数和沿轨迹测得的上界 | `python source/check_convergence.py` | `results/convergence_steps.csv` 与 `convergence_summary.csv` |
| 五档与十七档学习率各自选中的配置，在同一批新种子上谁的终点风险更低 | `python source/regression_grid_check.py` | `results/regression_grid_runs.csv` 与 `regression_grid_summary.csv` |
| 服饰分类中六个新种子的日程差中差 | `python source/confirm_fashion_schedule.py summarize` | 读取 `results/fashion_schedule_confirm_runs.csv`，将复算的 `fashion_schedule_confirm_pairs.csv` 和 `fashion_schedule_confirm_summary.csv` 写入 `reproduced/fashion_confirm/`。归档的同名表在 `results/` |
| 服饰分类的原五个种子和六个新种子 | `python source/plot_fashion_schedule.py` | `figures/fashion_schedule_paths.pdf`、可编辑 SVG 和 PNG |

**回归。** 三种方法共享开发种子、三个输入协方差条件数、96 步预算和相同的学习率候选。17 档保留原来的 5 档，每段对数区间四等分。读取 `regression_grid_runs.csv` 时用 `phase=development` 选参，`phase=confirmation` 只用于评价。每个新种子内的三个条件数相关。主风险比先在同一种子内对三种条件的对数比值取均值，再对 24 个种子求均值和双侧 95% t 区间，最后取指数。两套网格选中相同档位时，共用同一条确认轨迹。

**服饰分类。** 预先固定六个新训练种子 621201–621206、峰值 0.00125 和 0.0025、两条日程及 20,000 步预算。沿用原划分，每个种子的四次训练共享初始权重和全部批次，终点使用相同的 6,000 张验证图。冻结的主指标是长日程的“小档减大档”减去保持末值日程的“小档减大档”，旧观察预期负值。单一档位的绝对变化作为次要指标单独报告。全部区间在相应组内按种子配对。重新训练时按下方输入文件清单准备 `preparation/coursework_completion_20261112/data/` 中 Fashion-MNIST 的两个训练 IDX 压缩包，保留仿真包中的固定划分。运行以下命令会在 `reproduced/fashion_confirm/` 生成完整的 24 条端点记录、六个种子的配对差与汇总。程序只读取训练 IDX 和固定训练/验证划分。

```sh
python source/confirm_fashion_schedule.py run
```
