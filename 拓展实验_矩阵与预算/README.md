# Muon 与 AdamW 的任务与拓展实验

[课程最终报告](../课程大作业_最终报告_任务与实验版/最终报告.html) · [离线代码与输入](../课程大作业_最终报告_任务与实验版/配套仿真.zip)

|问题|实验与指标|设计、原始结果与程序|
|---|---|---|
|图像网络具体识别什么，容易错在哪里？|两项任务各展示十类真实样本。按正确类别拆分第 1200 步的错误，并对相同种子作配对比较。|[样本与分析设计](task_examples/DESIGN.md) · [验证样本编号](task_examples/example_indices.csv) · [原始混淆矩阵](warmup/confusion.csv)|
|缩短预热，能否改变随机交付时的排名？|固定峰值学习率、训练样本与初值，以 60 步和约 360 步预热重跑两种优化器。另用同一组步长交换两个区段，检验总量不变时次序的影响。|[预热设计](warmup/DESIGN.md) · [次序对照](warmup/EXCHANGE.md) · [预热训练](warmup/run_warmup.py) · [次序训练](warmup/run_exchange.py)|
|只数相邻字符，能猜对多少？|用与 Transformer 相同的训练段计数，在同样的 4,096 个验证目标上比较两种方法。|[设计](character_counts/DESIGN.md) · [对照结果](character_counts/comparison.csv) · [运行程序](character_counts/run_counts.py)|
|同一个函数换一套坐标，训练会变吗？|12 个确认种子，3 种条件数，7 种坐标变换，2 种优化器。比较回映后的路径偏移和终点超额风险比。|[设计](rotation/README.md) · [504 条确认记录](rotation/endpoints.csv) · [数值实验](rotation/run_rotation.py)|
|模型可能提前交付时，谁更合适？|MNIST 和 Fashion-MNIST 各 6 对新训练。每 50 步记录一次交叉熵、准确率与 Brier 分数，分别计算随机交付和固定终点的结果。|[设计](anytime/DESIGN.md) · [逐种子曲线](anytime/records/curves.csv) · [区间和绝对分数](anytime/records/estimates.csv) · [训练](anytime/run_anytime.py)|
|预测时遮去较远的上文，两种字符模型损失多少？|6 对新训练，四种长度共用验证段中同样的 4,096 个目标，按目标字符在训练段的频率拆分结果。|[设计](context/DESIGN.md) · [逐种子数据](context/results.csv) · [配对效应](context/effects.csv) · [训练与评估](context/run_context.py)|
|任务提示会报错，怎样安排有限的步长检查？|在 140 个已有端点上拟合决策规则，用另外 168 个已有端点评分。交叉考察 51 种假设正确率、51 种实际正确率，并用公平硬币替换提示做消融。|[设计](information/DESIGN.md) · [交叉评分](information/scores.csv) · [求解程序](information/experiment.py)|

图像与矩阵结果均附绘图脚本、矢量 SVG 和 600 dpi PNG。比较神经网络时，用成对的训练种子汇总波动。字符计数模型仅由训练文本确定。矩阵实验的风险比以同一优化器在原坐标下的预测误差为参照。
