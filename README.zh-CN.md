# Drop the FFN · 列注意力 Transformer，用激活生成通道混合权重

[English](README.md) · [第 157,000 步推理权重](https://github.com/jiaminres/drop-the-ffn/releases/tag/story10-step-157000) · [各轮验证数据](results/story_epochs.csv) · [故事续写样本](results/story_samples.md) · [独立 PyTorch 模块](channel_mixer.py)

**自注意力能让一个 token 根据激活决定该读哪些 token。能否让一个通道也根据激活决定该读哪些通道，用它接替 FFN？** 这是 Drop the FFN 要检验的想法。

**替代模块的矩阵权重为原始 FFN 的八分之一**，整模型从 5,199 万降到 3,729 万参数，减少 28.3%。从零训练的模型在**计划十轮中的第四轮**达到了 **1.5745 的验证损失**，同口径下，官方 TinyStories-28M 检查点为 **1.5232**。

| 检查点 | 本次训练累计预测目标数 | 验证损失（nats/token）↓ | 困惑度 ↓ |
| --- | ---: | ---: | ---: |
| 列注意力，第 1 轮 | 463,833,311 | 1.6888 | 5.4131 |
| 列注意力，第 2 轮 | 927,666,622 | 1.6256 | 5.0815 |
| 列注意力，第 3 轮 | 1,391,499,933 | 1.5966 | 4.9361 |
| **列注意力，第 4 轮** | **1,855,333,244** | **1.5745** | **4.8284** |
| 公开推理权重，第 157,000 步（第 5 轮进行中） | 2,024,938,257 | 1.5730 | 4.8212 |
| 官方 TinyStories-28M | 单独预训练 | 1.5232 | 4.5869 |

各行均使用相同的 1,401 篇留出故事，按故事打包至最多 512 个 token，以 BF16、验证微批量 4 评估全部 **262,143 个下一词元预测目标**。两项指标越低越好。官方检查点的训练历史不同，在这里用作质量参照。第四轮结束于第 143,852 步。可下载的权重来自第五轮进行中的第 157,000 步。[各轮验证数据](results/story_epochs.csv) · [轮内验证记录](results/story_validation_steps.csv) · [通道模块消融结果](results/channel_ablation.json)

## 从 token 行到通道列

把隐藏状态写成一张表，每一行是一个 token，每一列是一个隐藏通道。本项目把 token 位置之间的自注意力称为**行注意力（Row Attention）**，把同一 token 内通道之间的注意力称为**列注意力（Column Attention）**。传统的“行注意力 + FFN”架构在本文称为**行注意力 Transformer**；本项目的**列注意力 Transformer** 保留行注意力，用列注意力替代 FFN。

| 操作 | 组合什么 | 本次前向传播的权重从哪里来 |
| --- | --- | --- |
| 行注意力（Transformer 自注意力） | 一个 token 行读取可见的其他行及自身 | 每个注意力头用当前激活生成 Q、K，以点积给可见 token 打分。对每个查询沿键的位置做 softmax，得到这次混合 V 的权重。 |
| 标准 FFN | 在每个 token 行内组合通道列 | 所有 token 共用训练学到的升维和降维矩阵。中间的非线性激活随输入而变，所以同一对矩阵也能对不同 token 产生不同响应。 |
| 列注意力（本项目的通道混合器） | 在同一个 token 内，让每个输出通道读取同组的 64 个输入通道 | 由这个 token 的组内激活生成通道 Q、K，给每对通道打分。对每个输出通道沿输入通道做 softmax，得到这一次专属的混合权重。 |

这里说的**“用激活创造权重”**，指每次前向传播都算出新的混合系数；训练和保存的是生成这些系数的投影参数。通道混合器与 FFN 都承担逐 token 变换通道的职责。两者的函数形式有差异：这个混合器的每个输出是组内输入的加权平均，而普通 FFN 的降维矩阵可以用正、负系数组合非线性特征。实验检验的是这种替换能保留多少预测能力。

## 一张通道得分表是怎么来的

取一个 token 的 512 维隐藏向量，拆成 8 组，每组 64 个通道。对每个组向量 `x`：

1. 两张可学习的投影矩阵分别生成 Q 和 K，每个形状都是 `64 × 32`。
2. 计算 `A = softmax(Q @ K.T / sqrt(32), dim=-1)`，得到一张 **64 × 64** 的混合权重表。第 i 行给出这个组内第 i 个输出通道要从各输入通道读取的份额。
3. 计算 `y = A @ x`，再把 8 组输出拼回 512 维。每个输出通道都是同组输入值的加权平均。

**投影矩阵经过训练并保存；混合权重 A 随当前激活生成。** 每层有自己的一对投影，同一层的各 token、各组复用这对投影。原有的 token 注意力负责位置之间的信息交换，GPT-Neo 的残差连接与归一化继续参与计算。

```python
import torch
from channel_mixer import ChannelMixer

mixer = ChannelMixer()
hidden = torch.randn(2, 32, 512)    # 批量、序列长度、隐藏维度
mixed = mixer(hidden)              # 输出与输入形状一致
print(sum(p.numel() for p in mixer.parameters()))  # 262144
```

## 小了多少，付出了什么代价

| 比较项 | 官方 TinyStories-28M | 动态通道模型 |
| --- | ---: | ---: |
| 每层 FFN 或替代模块的主要矩阵权重 | 2,097,152 | **262,144** |
| 整模型总参数，含嵌入 | 51,987,968 | **37,287,424** |

原始 FFN 通过 `512 → 2048 → 512` 处理每个 token，动态模块每层只存两张 `64 × 2048` 的投影矩阵。生成和使用通道得分表也有代价：按主要矩阵运算估算，每层每个 token 约需 **318 万次乘加**，原 FFN 约为 **210 万次**，其中均略去激活函数等逐元素运算。反向传播还会占用保存中间激活的显存。这里实测的是小模型的参数与验证效果；大型稠密模型和 MoE 专家的效果仍有待实验。

我们在第 138,250 步的同一检查点上做了三项推理时对照，均以微批量 1 评估全部 262,143 个留出目标。使用训练得到的动态混合矩阵时，NLL 为 **1.5790**。将其替换为从 128 个训练块估计的各组固定平均矩阵后，NLL 升至 **8.2931**。将全部八层混合器的输出置零后，NLL 为 **7.1277**。这组结果衡量已训练权重对推理时修改的敏感程度。[消融结果](results/channel_ablation.json) · [评估脚本](evaluate_channel_ablation.py)

## 稠密行注意力 Transformer 中，FFN 占多少权重？

设隐藏维度为 `d`，所有 Q 头合计宽度也是 `d`。考虑一个使用 SwiGLU 门控 FFN 和分组查询注意力（GQA）的稠密模型。FFN 中间宽度取 `4d`，Q、K、V 每个头的维度相同，**每 8 个 Q 头共享 1 个 K 头和 1 个 V 头**（例如 32 个 Q 头配 4 个 KV 头）。[GQA 原论文](https://aclanthology.org/2023.emnlp-main.298/)

| 单层主要矩阵 | 权重形状 | 参数量 |
| --- | --- | ---: |
| FFN 升维、门控、降维 | 两张 `d × 4d`，一张 `4d × d` | `12d²` |
| 行注意力的 Q、O 投影 | 两张 `d × d` | `2d²` |
| 行注意力的 K、V 投影 | 两张 `d × (d/8)` | `0.25d²` |
| **每层合计** | | **`14.25d²`** |

因此 FFN 占**单层主要矩阵权重的 84.21%**（`12 / 14.25 = 16/19`）。若某配置只写了“8 个 KV 组”，还需知道 Q 头数才能计算共享比例。

**整模型占比**还取决于层数和词表。举例，32 层、`d = 4,096`、词表 131,072，忽略偏置、归一化和其他可学习表。各层 FFN 共约 64.42 亿参数，行注意力共约 12.08 亿，每张词表矩阵约 5.37 亿。输入词嵌入与输出头共享时，FFN 占整模型主要权重的 **78.69%**；两者独立时占 **73.85%**。本项目实际使用的 TinyStories 原版采用两张 FFN 矩阵和标准多头注意力，它的实测参数列在上表。

### 实例：Qwen3.6-27B 稠密混合模型

Qwen3.6-27B 的 64 个语言层按“3 层 Gated DeltaNet 线性注意力 + 1 层门控全注意力”重复 16 次。所有层都使用相同宽度的 SwiGLU FFN，每层 `3 × 5,120 × 17,408 = 267,386,880` 个 FFN 权重。中间宽度为 `3.4d`。全注意力每头 256 维，24 个 Q 头共享 4 组 KV（每组 6 个 Q 头）。查询与门控共用一张形状为 `[12,288, 5,120]` 的投影矩阵，24 个头各得到 256 个查询分量和 256 个输出门控分量。线性注意力包含自身的门控、卷积和状态更新参数。[官方架构说明](https://huggingface.co/Qwen/Qwen3.6-27B#model-overview) · [固定版本配置](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/config.json)

| 统计范围 | 范围内的全部参数 | 范围内语言主干 FFN 的占比 |
| --- | ---: | ---: |
| 单个线性注意力层（48 层中的一层） | 383,273,184 | 69.76% |
| 单个全注意力层（16 层中的一层） | 372,255,232 | 71.83% |
| 64 个语言主干层合计 | 24,353,196,544 | **70.27%** |
| 主语言模型，含末端归一化及独立的词嵌入和输出头 | 26,895,998,464 | **63.63%** |
| 完整发布权重，另含视觉模块和多 token 预测模块（MTP） | 27,781,427,952 | **61.60%** |

以上按官方 15 个 safetensors 分片的张量形状逐项计数，单层百分比的分子是该层 FFN，其余三行的分子均为 64 层语言 FFN 合计 **17,112,760,320**。按仅将这 64 套 FFN 缩到原来 1/8、其他模块保持原大小的假设，主语言模型将为 **11.922B**，完整发布权重将为 **12.808B**。这是参数预算推算，尚无 Qwen3.6-27B 替换实验的质量测量。[官方权重索引](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/model.safetensors.index.json)

## 复现实验

### GPU 融合算子

在支持 BF16 的 NVIDIA GPU 上，Triton 算子把通道打分、softmax 和对标量 V 的加权求和放到同一个内核中。每个程序处理一组 64 个通道，得分保留在片上，前向额外为每行保存一个 FP32 归一化值，反向据此重算概率。原有 Q、K 投影矩阵及其检查点格式均可直接使用。[FlashAttention 论文](https://arxiv.org/abs/2205.14135)

在 RTX 5090 上，每批输入 16 条、每条 512 token 时，从 eager 换到 Triton，单层前向新增显存峰值从 3,088.5 降至 552.5 MiB，反向从 4,648.5 降至 1,080.5 MiB。八层整模型用 AdamW 训练，微批量 16 时峰值从 25.17 降至 13.36 GiB，换到微批量 32 后峰值为 25.91 GiB。各组实验每次优化器更新均使用 32 条序列。[算子与整模型实测数据](results/operator_benchmarks.json) · [完整训练步测试脚本](benchmark_story_step.py)

环境变量 `CHANNEL_MIXER_BACKEND` 可选 `triton`（显式使用专用算子）、`eager`（原公式）和 `sdpa`（将标量 V 补零至宽度 8 的 cuDNN 版本）。默认 `auto` 在支持的 CUDA BF16 输入上使用 Triton，其余情况走原公式。Triton 反向支持一阶梯度，实测环境为 PyTorch 2.11.0+cu130 和 triton-windows 3.7.0.post26。在空闲 CUDA 设备上运行 `python benchmark_channel_mixer.py --batch 16` 可复核数值误差和峰值显存。整轮训练入口沿用原公式计算验证指标，便于与历史成绩比较。

### 从零训练按故事打包的模型

请在仓库根目录、Python 3.12 虚拟环境中运行以下命令。本实验使用支持 BF16 的 RTX 5090 和 CUDA 13.0 版 PyTorch。在 Windows 上使用可选的融合算子时，安装 PyTorch 后执行 `python -m pip install triton-windows==3.7.0.post26`。

```shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python download_assets.py
python prepare_data.py
python prepare_data.py --train-tokens 0 --output-dir assets/processed_full
python story_validation.py --official --device cuda --micro-batch 4 --out runs/story_reference/official.json
python train_full_epochs.py --story-from-scratch --story-only-validation --max-epochs 10 --micro-batch 16 --out runs/dynamic_story10
```

训练入口读取完整训练流 `assets/processed_full/train.bin`、固定验证流 `assets/processed/valid.bin`、官方按故事打包的基线分数 `runs/story_reference/official.json`，以及 `assets/model` 下的本地配置。每轮覆盖 2,119,489 篇故事中的全部 **463,833,311 个下一词元预测目标**。打包器将相邻短故事装进最多 512 个 token 的块，切分长故事，并在计算损失时屏蔽填充位置。[打包代码](story_packing.py)

动态模型从随机权重（种子 42）和全新的 AdamW 状态起步。学习率在 500 次更新内升至 0.0003，之后保持恒定，计划训练十轮。每次更新使用 32 条序列，可按显存大小调整 `--micro-batch`。记录中的训练在第 79,250 步从微批量 16 切换到微批量 32 的融合算子。按故事打包的评测从第一轮起即在每轮末执行，第 97,000 步起成为唯一的验证方式。上面的命令从第零步即采用这一方式。中断后在训练命令末加 `--resume` 即可从最近断点继续。训练器按轮末故事验证损失选出 `runs/dynamic_story10/best.pt`。

首次下载完成后，数据预处理、评分、训练和生成均可离线执行。`python download_assets.py --verify-only` 会核对 9 个本地源文件。需要 HTTP 分片续传时可用 `python download_assets.py --direct`，本机测试过的镜像直连命令为 `python download_assets.py --endpoint https://hf-mirror.com --no-proxy`。

### 生成故事续写

训练仍在进行，可以先下载第 157,000 步导出的推理专用权重 `drop-the-ffn-step-157000.pt`，放在仓库根目录。只用 CPU 时，先执行 `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu`，再执行 `python -m pip install -r requirements.txt`。下载配置和分词器这两个小文件后即可生成故事。[下载第 157,000 步推理权重](https://github.com/jiaminres/drop-the-ffn/releases/tag/story10-step-157000)

```shell
hf download roneneldan/TinyStories-28M config.json tokenizer.json --revision 52dabea9997faf578489d619249616926e54ed18 --local-dir assets/model
python generate_story.py --checkpoint drop-the-ffn-step-157000.pt --prompt "Once upon a time," --max-new-tokens 160 --out runs/story_samples/released.json
```

如已备齐全部资料，下面两条命令可评测自己训练的模型并生成官方权重的对照续写。所有示例均使用相同分词器和贪心解码。重复传入 `--prompt` 即可生成多篇故事。输出的 JSON 包含完整提示、续写、生成的 token ID 和停止原因。

```shell
python generate_story.py --checkpoint runs/dynamic_story10/best.pt --prompt "Once upon a time," --max-new-tokens 160 --out runs/story_samples/dynamic.json
python generate_story.py --official --prompt "Once upon a time," --max-new-tokens 160 --out runs/story_samples/official.json
```

### 早期的 2,000 万 token 试跑

下图来自早期实验。模型从 2,000 万个预测目标的试跑断点再训练两整轮，第一轮结束时验证损失为 **1.7319**，第二轮为 **1.6584**（困惑度 **5.25**）。该实验在固定 512-token 块的 **131,072 个留出预测目标** 上评测，官方检查点损失为 **1.5869**（困惑度 **4.89**）。页首故事打包实验使用另一组验证目标。[早期验证数据](results/validation.csv)

![早期试跑及续训的验证曲线。横轴为累计训练目标数，纵轴为固定块验证损失](results/validation.svg)

要复现这次试跑，准备好文件后依次运行 `python train_experiment.py --variant pretrained --out runs/pretrained`、`python train_experiment.py --variant dynamic --out runs/dynamic` 和 `python train_full_epochs.py --micro-batch 16 --pause-after-epoch 2`。最后一条命令会加载试跑模型和 AdamW 状态。安装 Matplotlib 后，运行 `python results/export_validation.py --runs runs` 即可根据日志重新生成这张图。

## 研究来源与许可

实验使用 Ronen Eldan 和 Yuanzhi Li 发布的 TinyStories 语料及 GPT-Neo 官方参考模型。仓库代码使用 [Apache-2.0 许可证](LICENSE)，语料和官方模型由上游提供。[TinyStories 论文](https://arxiv.org/abs/2305.07759) · [原始语料](https://huggingface.co/datasets/roneneldan/TinyStories) · [官方 28M 权重](https://huggingface.co/roneneldan/TinyStories-28M)
