# 按页码复现论文图表

[返回首页](../README.md) · [重训图像和字符模型](training.md) · [早期版本](archive/README.md)

以下图号、表号对应《Muon 的矩阵更新与步长选择》18 页定稿。所有命令从**仓库根目录**执行。仅复现正文时，运行 `python source/reproduce.py` 即可。它把新结果放在 `reproduced/main/`。下文列出的原始脚本便于单项复核，直接运行时部分脚本会写回 `results/` 或 `figures/`，建议在另一个解压目录里试。

## 准备环境

使用 Python 3.12。下面两种方式任选一种，不用激活环境。后续示例中的 `python` 指所选环境的解释器。

**macOS 或 Linux**

```sh
python3.12 -m venv .venv-paper
.venv-paper/bin/python -m pip install -r requirements-paper.txt
.venv-paper/bin/python source/reproduce.py
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv-paper
.\.venv-paper\Scripts\python.exe -m pip install -r requirements-paper.txt
.\.venv-paper\Scripts\python.exe source/reproduce.py
```

[正文依赖](../requirements-paper.txt) 包括 NumPy 2.3.5、Matplotlib 3.11.2 和 SciPy 1.18.1。首次运行可能要等 Matplotlib 扫描字体。若提示缺少中文字体，安装 Noto Sans CJK SC 后重新启动终端。不同系统的字形与间距可能略有差别。第 17 页表 C2 要用 PyTorch 核对抽样序列，请切到[训练环境](training.md)。

表 2 和表 B2 的原始统计环境使用 SciPy 1.13.0。正文环境使用新版 SciPy，复算时个别置信区间端点可能在浮点数末位略有差别，按论文精度取整后相同。

## 第 2 至 6 页 · 正文

下表中单项命令生成的图件均写入 `figures/`，有 PDF、PNG、SVG 三种格式。表格写入 `results/`。链接指向论文留存的结果，用来和新输出比较。

| 位置 | 单项命令 | 对照文件 |
| --- | --- | --- |
| 第 2 页，图 1 | `python source/plot_local_descent.py` | [local_descent.pdf](../figures/local_descent.pdf) |
| 第 3 页，图 2 | `python source/plot_regression_directions.py` | [regression_directions.pdf](../figures/regression_directions.pdf) · [两个极因子的距离](../results/regression_exact_polar.csv) |
| 第 4 页，图 3 | `python source/plot_fork_persistence.py` | [fork_persistence.pdf](../figures/fork_persistence.pdf) · [按种子汇总](../results/fork_effect_scales_seeds.csv) |
| 第 5 页，表 1 | `python source/regression_grid_check.py run` | [两套候选学习率](../results/regression_grid_summary.csv) · [各次训练](../results/regression_grid_runs.csv) |
| 第 5 页，表 2 | `python source/summarize_paired_time_rates.py` | [五对结果](../results/paired_time_rates_by_seed.csv) · [均值和区间](../results/paired_time_rates_summary.csv) |
| 第 6 页，图 4 | `python source/plot_fashion_schedule.py` | [fashion_schedule_paths.pdf](../figures/fashion_schedule_paths.pdf) · [验证损失](../results/fashion_schedule_trajectory.csv) |

### 想从矩阵回归的起点算起

按顺序运行这四条命令，再运行表中图 2、图 3 的绘图命令。首页的复算程序已经包含这几步。

```sh
python source/check_regression.py
python source/check_regression.py --exact-polar
python source/one_step_followup.py
python source/fork_effect_scales.py
```

- **图 2** 比较五次矩阵迭代所得方向与两个极因子的距离。右图单独看两个精确极因子，阈值 1 处的占比为 3306/3456，约 95.7%。
- **图 3 与表 B1** 使用同一批 [108 对模型](../results/one_step_followup_forks.csv)。图 3 用始终保留动量那一组在同一步的损失作分母。在[汇总表](../results/fork_effect_scales_summary.csv)中筛选 `stratum=all`、`level=all`、`metric=loss`，查看 `paired_gain_pct_median`。从首次替换到第 96 步，相对差中位数从 13.28% 缩至 0.87%。表 B1 另列以[替换前损失](../results/one_step_followup_summary.csv)作分母的结果。
- **表 1** 取 `condition=all`，同一候选范围内比较两个方法，`coarse` 对应五档，`dense` 对应十七档。只复算十七档下两种 Muon 的风险比，可运行 `python source/regression_grid_check.py summarize`，结果见[两种风险尺度](../results/regression_prediction_risk.csv)。

### 为什么图表中的正负号不同

- **表 2** 读 `mean_timed_large_ce` 和 `mean_timed_small_ce` 两列。两组正式训练都用 10 秒。正文把大峰值组的损失减去小峰值组的损失，再除以大峰值组的均值。CSV 的 `mean_timed_delta` 则是小峰值减大峰值。
- **图 4** 左图来自首轮五个种子，右图来自[另外六个种子](../results/fashion_schedule_confirm_runs.csv)。运行 `python source/confirm_fashion_schedule.py summarize`，在 `reproduced/fashion_confirm/` 中查看汇总。原始[汇总表](../results/fashion_schedule_confirm_summary.csv)中的 `interaction` 为小峰值组的增量减去大峰值组的增量，约为 −0.04192，等价于大峰值组多升了 0.04192 纳特/图。

## 第 8 至 10 页 · 附录 A

| 位置 | 单项命令 | 输出或对照 |
| --- | --- | --- |
| 第 8 页，图 A1 | `python source/plot_geometry.py` | `figures/final_geometry.pdf`，直接根据解析式绘制 |
| 第 9 页，图 A2 | `python source/course_evidence.py` | `figures/polar_accuracy.pdf` · [奇异值与下降量](../results/polar_accuracy.csv) |
| 第 10 页，表 A1 | `python source/check_convergence.py` | [12 条轨迹汇总](../results/convergence_summary.csv) · [4080 步记录](../results/convergence_steps.csv) |

表 A1 使用 NumPy 2.3.5。换成 1.26.4 时，近似迭代的部分数值会变。请先核对 `method` 与 `T`，再比较 `best_nuclear`。`violations` 大于零对应论文中的星号。

## 第 11 至 15 页 · 附录 B

| 位置 | 单项命令 | 输出或对照 |
| --- | --- | --- |
| 第 11、12 页，图 B1、B2 | `python source/plot_momentum.py` | `figures/momentum_endpoints.pdf` 和 `figures/momentum_trials.pdf` · [终点](../results/momentum_endpoints.csv) · [等长更新](../results/momentum_trials.csv) |
| 第 12 页，表 B1 | `python source/one_step_followup.py` 后运行 `python source/fork_effect_scales.py` | [两种分母](../results/fork_effect_scales_summary.csv)，见上文图 3 |
| 第 13 页，图 B3 | `python 拓展实验_矩阵与预算/rotation/plot_rotation.py` | [rotation.pdf](../拓展实验_矩阵与预算/rotation/rotation.pdf)，保存在脚本所在目录 |
| 第 14 页，表 B2 | `python source/summarize_image_boundary.py` | [两种优化器的首轮结果](../results/image_boundary_summary_both.csv) |
| 第 14 页，图 B4 | `python source/horizon_effects.py` | [horizon_effects.pdf](../figures/horizon_effects.pdf) · [三个预算下的配对差](../results/horizon_effects_summary.csv) |
| 第 14 页，表 B3 | `python source/repeat_peak_selection.py summarize` | [32 次验证记录](../results/repeat_peak_selection_runs.csv) · [所选峰值](../results/repeat_peak_selection_summary.csv) |
| 第 15 页，图 B5 | `python source/plot_results.py --budget-figures` | `figures/budget_comparison.pdf` · [原机配对差](../preparation/supplement_plan_20261115/figures/source_data/figS1_selected_cross_dataset/paired_seed_differences.csv) |

图 B2 中的两条轨迹可分别用 `python source/direction_linesearch.py` 和 `python source/reverse_path_linesearch.py` 重算，再运行绘图命令。表 B2 用首轮计时结果，正文表 2 用相同种子重新计时，两张表的数值会略有不同。

第 15 页还比较了[交换两段步长](../拓展实验_矩阵与预算/warmup/exchange_effects.csv)和[字符预测](../拓展实验_矩阵与预算/context/effects.csv)。字符预测取 `group=all`，`muon_minus_adamw_L64` 约为 −0.069，表示混合组的平均验证损失较低。训练设置见[补充实验目录](../拓展实验_矩阵与预算/README.md)。

## 第 16 至 18 页 · 附录 C

| 位置 | 单项命令 | 输出或对照 |
| --- | --- | --- |
| 第 17 页，表 C1 | 依次执行下方两条命令 | [原种子的最坏遗憾](../preparation/budget_game_20261122/results/model_scores.csv) 和新种子的 `fresh_risk.csv` |
| 第 17 页，表 C2 | `python source/equal_time_checks.py` | [更新次数与损失差](../results/equal_time_check_summary.csv)，需要 PyTorch 核对抽样序列 |
| 第 18 页，图 C1 | `python source/plot_results.py --budget-figures` | `figures/check_timing.pdf`，与图 B5 同时生成 · [数字](../preparation/phase_budget_20261122/mnist/curves.csv) · [服饰](../preparation/phase_budget_20261122/fashion/curves.csv) |

表 C1 先用原种子求均衡概率，再在新种子上评价。第二条命令会读取第一条生成的 `equilibrium.csv`，结果保存在 `preparation/paper_figures_20261122/analysis/`。

```sh
python preparation/budget_game_20261122/source/solve_budget_game.py
python preparation/paper_figures_20261122/source/evaluate_fresh.py
```

图 C1 的终点是第 1200 步。这里只比较同样 40 次检查安排在训练早期或均匀分布时的差别。
