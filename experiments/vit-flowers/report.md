# 本机微调 ViT：Oxford 102 Flowers

2026-12-08，在本机 RTX 5050 Laptop 上完成。预训练权重是 Google 的 `google/vit-base-patch16-224-in21k`（Apache-2.0，ImageNet-21k）。微调时把 21843 类的分类头换成 102 个花名，骨干一起训练。权重只保存在本机。

测试集 819 张里对了 807 张，准确率 **98.53%**。验证集在第 4 个 epoch 也是 98.53%，第 5 个 epoch 降到 98.41%，所以最后加载的是第 4 轮权重 `checkpoint-3276`。5 轮训练用时 24 分 33 秒。

## 测试结果

| 指标 | 数值 |
| --- | --- |
| 测试准确率 | 98.53% |
| 正确 / 总数 | 807 / 819 |
| 测试损失（交叉熵） | 1.340 |
| 测试用时 | 7.5 秒（109 张/秒） |

测试集和验证集各 819 张，是两批不同的图。两边都是 807 张正确，只是张数碰巧一样。

## 训练过程

![验证准确率、验证损失与训练损失。深绿色柱是第 4 个 epoch，为最终保留的权重。](figures/curves.png)

深绿色柱是第 4 轮。训练损失每个点是 200 步窗口内、每 20 步一条日志的算术平均；最后一个点只含第 4020–4080 步的 4 条日志，图上标成 1.30。全程平均训练损失是 2.300，升温阶段也算在里面。每轮 819 步，轮次边界在第 819、1638、2457、3276、4095 步。Trainer 记录的全程速度是 22.2 张/秒、2.78 步/秒，包含第一步大约一分钟的 CUDA 初始化。

来源：`outputs/finetuned/trainer_state.json`，2026-12-08。

| 轮次 | 验证准确率 | 正确 / 819 | 验证损失 | 验证用时 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 89.26% | 731 | 3.224 | 94.4 秒 |
| 2 | 96.95% | 794 | 2.215 | 101.5 秒 |
| 3 | 98.17% | 804 | 1.646 | 99.8 秒 |
| 4（保留） | 98.53% | 807 | 1.353 | 77.8 秒 |
| 5 | 98.41% | 806 | 1.259 | 67.5 秒 |

102 类里随机猜对的概率是 1/102，约 0.98%。第 1 轮结束时验证准确率已经到 89.26%。第 5 轮损失仍降到 1.259，准确率却比第 4 轮少对 1 张，因此保留第 4 轮。

## 抽查的测试图

下面 8 张按 seed 42 从测试集打乱后抽取，预测全部正确。这是抽查。完整测试集 819 张里错了 12 张。

![八张测试图，每张下方是真实花名和预测花名](outputs/samples.png)

| 序号 | 真实标签 | 预测 | 结果 |
| --- | --- | --- | --- |
| 0 | common dandelion | common dandelion | 正确 |
| 1 | windflower | windflower | 正确 |
| 2 | lotus | lotus | 正确 |
| 3 | magnolia | magnolia | 正确 |
| 4 | hippeastrum | hippeastrum | 正确 |
| 5 | sunflower | sunflower | 正确 |
| 6 | osteospermum | osteospermum | 正确 |
| 7 | anthurium | anthurium | 正确 |

## 实验设置

| 项目 | 取值 |
| --- | --- |
| 预训练模型 | `google/vit-base-patch16-224-in21k` |
| 结构 | ViT-Base：patch 16，输入 224，12 层，12 头，隐藏维 768 |
| 分类头 | 预训练 21843 类，微调换成 102 个花名，骨干继续训练 |
| 数据集 | `pufanyi/flowers102`，8189 张，102 类，列 `image` / `label` |
| 划分 | 训练 6551 / 验证 819 / 测试 819 |
| 精度与批大小 | bf16，每批 8 张 |
| 优化 | 学习率 2e-5，前 10% 步线性升温，权重衰减 0.01 |
| 训练长度 | 5 个 epoch，4095 步；按验证准确率保留第 4 轮 |
| 图像处理 | 训练随机裁剪加水平翻转；验证和测试先缩放再中心裁剪到 224 |
| 设备 | NVIDIA GeForce RTX 5050 Laptop，8151 MiB |
| 软件 | Python 3.13，torch 2.11.0+cu128，transformers 5.27.0 |
| 环境 | 仓库根目录共享的 `.venv` |

本报告的 98.53% 对应 `pufanyi/flowers102` 的 80/10/10 划分，训练集有 6551 张。Oxford 102 Flowers 论文使用的官方划分是每类 10 张、共 1020 张，那是另一个任务设定，两套准确率对应的训练量不同。

## 文件

| 路径 | 内容 |
| --- | --- |
| `experiments/vit-flowers/report.md` | 本报告 |
| `experiments/vit-flowers/figures/curves.png` | 上图的准确率与损失曲线 |
| `experiments/vit-flowers/outputs/samples.png` | 8 张测试对比图 |
| `experiments/vit-flowers/outputs/finetuned/` | 微调后的权重、`test_results.json`、`checkpoint-3276` |
| `experiments/vit-flowers/models/vit-base-patch16-224-in21k/` | 下载到本地的预训练模型 |
