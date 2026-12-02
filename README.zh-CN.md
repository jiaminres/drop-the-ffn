# Drop the FFN · 列注意力 Transformer，用激活生成通道混合权重

[English](README.md) · [独立 PyTorch 模块](channel_mixer.py) · [验证结果](results/validation.csv)

**自注意力能让一个 token 根据激活决定该读哪些 token。能否让一个通道也根据激活决定该读哪些通道，用它接替 FFN？** 这是 Drop the FFN 要检验的想法。

## 从 token 行到通道列

把隐藏状态写成一张表，每一行是一个 token，每一列是一个隐藏通道。本项目把 token 位置之间的自注意力称为**行注意力（Row Attention）**，把同一 token 内通道之间的注意力称为**列注意力（Column Attention）**。传统的“行注意力 + FFN”架构在本文称为**行注意力 Transformer**；本项目的**列注意力 Transformer** 保留行注意力，用列注意力替代 FFN。

| 操作 | 组合什么 | 本次前向传播的权重从哪里来 |
| --- | --- | --- |
| 行注意力（Transformer 自注意力） | 一个 token 行读取可见的其他行及自身 | 每个注意力头用当前激活生成 Q、K，以点积给可见 token 打分。对每个查询沿键的位置做 softmax，得到这次混合 V 的权重。 |
| 标准 FFN | 在每个 token 行内组合通道列 | 所有 token 共用训练学到的升维和降维矩阵。中间的非线性激活随输入而变，所以同一对矩阵也能对不同 token 产生不同响应。 |
| 列注意力（本项目的通道混合器） | 在同一个 token 内，让每个输出通道读取同组的 64 个输入通道 | 由这个 token 的组内激活生成通道 Q、K，给每对通道打分。对每个输出通道沿输入通道做 softmax，得到这一次专属的混合权重。 |

这里说的**“用激活创造权重”**，指每次前向传播都算出新的混合系数；训练和保存的是生成这些系数的投影参数。通道混合器与 FFN 都承担逐 token 变换通道的职责。两者的函数形式有差异：这个混合器的每个输出是组内输入的加权平均，而普通 FFN 的降维矩阵可以用正、负系数组合非线性特征。实验检验的是这种替换能保留多少预测能力。

在 TinyStories-28M 上，替换模块的矩阵权重从每层 **209.7 万降到 26.2 万，缩小 8 倍**；含词嵌入的**整模型参数从 5,199 万降到 3,729 万，减少 28.3%**。动态模型先训练 2,000 万个 token，再遍历完整训练集一轮，验证困惑度达到 **5.65**。官方已训练好的模型在同一验证集上是 **4.89**。两者的训练预算不同。

![横轴为累计训练预测目标数，纵轴为验证损失；横线表示官方模型的参考值](results/validation.svg)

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
| 2,000 万 token 试跑后的验证损失 | — | 3.2557 |
| 试跑后再训练完整一轮的验证损失 | — | **1.7319** |
| 直接评测官方已发布权重的验证损失 | **1.5869** | — |

原始 FFN 通过 `512 → 2048 → 512` 处理每个 token，动态模块每层只存两张 `64 × 2048` 的投影矩阵。生成和使用通道得分表也有代价：按主要矩阵运算估算，每层每个 token 约需 **318 万次乘加**，原 FFN 约为 **210 万次**，其中均略去激活函数等逐元素运算。反向传播还会占用保存中间激活的显存。这里实测的是小模型的参数与验证效果；大型稠密模型和 MoE 专家的效果仍有待实验。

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

Qwen3.6-27B 的 64 个语言层按“3 层 Gated DeltaNet 线性注意力 + 1 层门控全注意力”重复 16 次。所有层都使用相同宽度的 SwiGLU FFN，每层 `3 × 5,120 × 17,408 = 267,386,880` 个 FFN 权重。中间宽度为 `3.4d`。全注意力每头 256 维，24 个 Q 头共享 4 组 KV（每组 6 个 Q 头），Q 投影还同时生成输出门控。线性注意力包含自身的门控、卷积和状态更新参数。[官方架构说明](https://huggingface.co/Qwen/Qwen3.6-27B#model-overview) · [固定版本配置](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/config.json)

| 统计范围 | 范围内的全部参数 | 范围内语言主干 FFN 的占比 |
| --- | ---: | ---: |
| 单个线性注意力层（48 层中的一层） | 383,273,184 | 69.76% |
| 单个全注意力层（16 层中的一层） | 372,255,232 | 71.83% |
| 64 个语言主干层合计 | 24,353,196,544 | **70.27%** |
| 主语言模型，含末端归一化及独立的词嵌入和输出头 | 26,895,998,464 | **63.63%** |
| 完整发布权重，另含视觉模块和多 token 预测模块（MTP） | 27,781,427,952 | **61.60%** |

以上按官方 15 个 safetensors 分片的张量形状逐项计数，单层百分比的分子是该层 FFN，其余三行的分子均为 64 层语言 FFN 合计 **17,112,760,320**。按仅将这 64 套 FFN 缩到原来 1/8、其他模块保持原大小的假设，主语言模型将为 **11.922B**，完整发布权重将为 **12.808B**。这是参数预算推算，尚无 Qwen3.6-27B 替换实验的质量测量。[官方权重索引](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/model.safetensors.index.json)

## 复现实验

报告中的训练使用 Python 3.12、PyTorch 2.11.0+cu130 和单张 RTX 5090。先激活新建的虚拟环境，并选用与驱动兼容的 PyTorch GPU 构建。以下命令复现实验使用的 CUDA 13.0 构建，需要支持 BF16 的 NVIDIA GPU：

```shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python download_assets.py
python prepare_data.py
python train_experiment.py --variant pretrained --out runs/pretrained
python train_experiment.py --variant dynamic --out runs/dynamic
python prepare_data.py --train-tokens 0 --output-dir assets/processed_full
python train_full_epochs.py --micro-batch 16
```

下载脚本使用固定版本的官方语料、分词器和基线权重。动态模型从随机初始化开始，用 2,000 万个预测目标完成试跑。全量训练加载试跑结束时的模型和 AdamW 优化器状态，每一轮恰好覆盖 **463,833,311 个可预测位置**。相邻故事用 EOS 分隔，按 512 个 token 切块，可以跨故事边界；每轮也训练最后不足 512 的短块。

动态模型和官方基线在相同的 **131,072 个验证 token** 上评测，验证顺序和验证微批量一致。有效训练批量为 32 条序列，显存较小时可以调低 `--micro-batch`。全量训练每轮末比较损失，最佳轮末权重和最近断点分别保存在 `runs/dynamic_full/best.pt` 与 `runs/dynamic_full/checkpoint.pt`。中断后使用 `python train_full_epochs.py --micro-batch 16 --resume` 续训。默认在轮末达到官方损失、连续三轮未累计改善 0.002 损失，或完成 20 个整轮时停止。

如果 Hub 客户端下载卡住，可用 `python download_assets.py --direct` 按字节范围续传。如需走镜像直连，可用 `python download_assets.py --endpoint https://hf-mirror.com --no-proxy`。下载后可运行 `python download_assets.py --verify-only` 离线校验文件。

仓库里的曲线与数据记录已完成轮次。安装 Matplotlib 后，运行 `python results/export_validation.py --runs runs` 即可根据自己的训练日志重新生成。

## 研究来源与许可

实验使用 Ronen Eldan 和 Yuanzhi Li 发布的 TinyStories 语料及 GPT-Neo 官方参考模型。仓库代码使用 [Apache-2.0 许可证](LICENSE)，语料和官方模型由上游提供。[TinyStories 论文](https://arxiv.org/abs/2305.07759) · [原始语料](https://huggingface.co/datasets/roneneldan/TinyStories) · [官方 28M 权重](https://huggingface.co/roneneldan/TinyStories-28M)
