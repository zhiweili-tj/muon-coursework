# 图像分类任务示例与终点错误分析

**样本图。** 两项任务是彼此独立的十分类，使用实训时冻结的各 6,000 张验证图。按标签编号顺序展示每类一张，固定选取本类中在官方训练 IDX 文件里行号最小的验证样本。图像保持原 28×28 个像素、相同的灰度范围，用最近邻放大。图下标注人工给定的真实类别。索引从零开始。此规则在读取模型混淆表前确定。

**终点图。** 使用相同初始化和批次顺序的六对训练，保留原 360 步预热，在第 1200 步对同一批 6,000 张验证图评分。对每个种子和真实类别先计算错分比例，再取 Muon 减 AdamW 的差。类内差值以百分点报告，平均值和普通 95% 配对 t 区间反映六个训练种子之间的波动。在每个数据集内，另按两方法、六种子平均的定向误判率，列出最高三条（真类 i 被判为 j 的比例，分母为真类 i 的图像数）。这个排序用于描述本次样本的错误构成，各类别和错误方向均属探索性分析。

两个数据集的训练集来自原始 IDX 文件，验证索引保存在 preparation 的对应任务目录。模型把 28×28 灰度图缩放到 [0,1]，展平为长度 784 的向量，给出十类概率。图示使用原始像素。数字类别为 0–9，服饰类别按原编号翻译。[MNIST 数据说明](https://www.tensorflow.org/datasets/catalog/mnist) · [Fashion-MNIST 官方数据和类别编码](https://github.com/zalandoresearch/fashion-mnist#labels)

运行 python plot_examples.py 从原始图像重建 task_examples.png、task_examples.svg 及带验证索引和类别的 example_indices.csv。完整训练结束后，运行 python plot_class_errors.py 读取同层 warmup/confusion.csv，生成 class_errors.png、class_errors.svg 及三份数据表。全套文件与原训练数据的相对位置同配套仿真包。
