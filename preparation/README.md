# 数据划分和附录实验

[返回仓库首页](../README.md) · [按页码复现图表](../docs/figures-and-tables.md)

只想看正文图表时，不需要逐个进入这些目录。目录名中的日期用于区分实验批次。部分脚本按原路径读取划分、参数和训练记录，移动文件会影响复算。

| 论文位置 | 这里保存了什么 |
| --- | --- |
| 第 5、6 页的图像分类 | [数字分类](supplement_plan_20261115/)和[服饰分类](coursework_completion_20261112/)的输入目录、[原始训练代码](mainline_regularization_20261113/)及[共用实现](next_research_20261114/)。公开图像需[另行下载](../docs/training.md)。 |
| 第 15 页图 B5 | [原机的逐种子比较](supplement_plan_20261115/figures/source_data/figS1_selected_cross_dataset/paired_seed_differences.csv) |
| 第 15 页字符预测 | [语料来源](experiments/data/provenance.json)、[模型和更新规则](final_supplement/experiments/source/)以及[逐种子记录](../拓展实验_矩阵与预算/context/results.csv) |
| 第 16 至 18 页附录 C | [各检查规则的训练记录](phase_budget_20261122/)、[博弈求解](budget_game_20261122/)和[新种子上的验证](paper_figures_20261122/fresh/) |

[原仿真说明](原仿真说明.md)保留了早期博弈与二次问题的推导和命令。该文件内的命令从本目录运行。定稿的命令统一从仓库根目录运行。
