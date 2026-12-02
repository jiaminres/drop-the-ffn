# 放弃静态 FFN · 列注意力 Transformer 让每个 token 生成自己的动态通道权重矩阵

**每个 token 根据自身激活，现场生成八张通道混合矩阵。** 标准 FFN 学出固定的升维和降维投影，在每个位置使用同一套矩阵。本项目通过学到的投影，在每个位置重新计算通道混合系数。模型保留 GPT-Neo 的 token 注意力，用这个通道混合器替换全部八层 FFN。

[English](README.md) · [下载小模型和官方参考权重](https://github.com/jiaminres/drop-the-ffn/releases/tag/tinystories-pair-step-239250) · [故事续写样本](results/story_samples.md) · [PyTorch 模块](channel_mixer.py)

## 列注意力层对序列长度的计算复杂度是 O(n)

**序列长度翻倍，这个列注意力层的计算量也翻倍。** 新增一个 token，就新增八张同样大小的通道得分表。每个 token 的通道数、每组大小和投影宽度都固定，不随序列增长。

设序列有 `n` 个 token，每个 token 分成 `g` 组，每组 `c` 个通道，查询和键的维度为 `r`。每层计算通道得分 `Q @ K.T` 需要 **`n × g × c² × r` 次乘加（MAC）**。54 维实验的实际设置为 `n × 8 × 64 × 64 × 54 = 1,769,472n` 次乘加。每个 token 在 softmax 前产生 **32,768 个分数**，即 512 个输出通道各给 64 个输入通道打分。softmax 再把这些分数转成混合权重。

同样查询和键宽度的单个全局 token 注意力头，计算完整方形得分矩阵需要 `n²r` 次乘加。八个通道组的总打分量相当于这一头的 `32,768/n`。若因果内核实际只计算含对角线的下三角，这个比例为 `65,536/(n+1)`。若参照物有 `h` 个相同宽度的 token 头，则相应比例再除以 `h`。

| 假设序列长度 | 通道打分量 / 单头全方阵 token 打分量 | 通道打分量 / 单头因果下三角打分量 |
| ---: | ---: | ---: |
| 100,000 | 32.77% | 65.54% |
| 500,000 | 6.55% | 13.11% |
| 1,000,000 | 3.28% | 6.55% |

这些比例只覆盖得分矩阵的计算，投影、softmax 和对值加权求和还会产生额外开销。固定宽度的普通 FFN 也随 `n` 线性增长。主干仍交替使用全局因果 token 注意力和局部窗口 token 注意力。这里训练使用的上下文最长为 **512 个 token**，表中的长序列仅为算例。

## 两组 TinyStories 实验

| 每层替换模块 | 小模型 · `dynamic` | 共享键模型 · `dynamic_global54` | 官方 TinyStories-28M |
| --- | ---: | ---: | ---: |
| 每组 Q 的输入 | 本组的 64 个通道 | 本组的 64 个通道 | — |
| K 的输入 | 本组的 64 个通道 | 同一 token 的全部 512 个通道，生成的 K 供 8 组共用 | — |
| 查询和键的维度 | 32 | 54 | — |
| 每层 FFN 或替代模块的矩阵权重 | 262,144 | 1,990,656 | 2,097,152 |
| 整模型参数，含嵌入 | 37,287,424 | 51,115,520 | 51,987,968 |

小模型已在**第 239,250 步暂停**，累计训练 3,085,709,821 个预测目标，完成六个整轮和第七轮的 65.26%。替代模块的矩阵权重是原 FFN 的八分之一。第二组实验从零训练，共享键模块的矩阵权重为原 FFN 的 94.92%。本次发布提供暂停的小模型和官方参考模型，共享键模型权重推迟发布。

| 检查点 | 小模型 NLL / 困惑度 | 共享键模型 NLL / 困惑度 |
| --- | ---: | ---: |
| 第 1 轮结束 · 第 35,963 步 | 1.6888 / 5.4131 | **1.6185 / 5.0453** |
| 第 6 轮结束 · 第 215,778 步 | 1.5579 / 4.7488 | — |
| **公开权重，第 239,250 步** · 第 7 轮内 | **1.5480 / 4.7022** | — |
| 第 7 轮结束 | — | — |

两组在第一轮都训练了 463,833,311 个预测目标，共享键模型的损失比小模型**低 0.0704 nats/token**。两种配置在键的输入范围、Q/K 维度和参数预算上均有差异。

公开的 TinyStories-28M 参考权重得分为 **NLL 1.5232 / 困惑度 4.5869**。上述分数均用相同的 1,401 篇留出故事，按最长 512 个 token 打包，以 BF16、eager、微批量 4 评估全部 262,143 个下一词元预测目标。两个指标均为越低越好。表中横线表示本次快照尚待测量的结果。官方检查点的训练历史不同。[小模型各轮分数](results/story_epochs.csv) · [共享键模型各轮分数](results/global54_story_epochs.csv) · [小模型轮内验证记录](results/story_validation_steps.csv) · [通道模块消融结果](results/channel_ablation.json)

## 从 token 行到通道列

把隐藏状态写成一张表，一行是一个 token，一列是一个通道。**行注意力**从可见的 token 位置读取值。这里的**列注意力**只在同一 token 内的 64 个通道之间混合值。FFN 和通道混合器都逐位置工作。FFN 可以用有正有负的系数组合非线性特征；通道混合器的每个输出则是本组原始标量值的加权平均。

将一个 token 的隐藏向量 `x` 分成八个 64 维的组 `x_j`。小模型用两张各组共用的 `64 → 64 × 32` 投影，从每组分别生成自己的 Q 和 K。共享键模型每组通过 `64 → 64 × 54` 投影生成自己的 Q，再通过另一张 `512 → 64 × 54` 投影，从整个 token 生成一套 K。八组各用自己的 Q 与这套 K 打分。两种设计所混合的值都来自本组。

每组计算 `A_j = softmax(Q_j @ K.T / sqrt(r), dim=-1)` 和 `y_j = A_j @ x_j`，再将八组输出拼接。每层训练自己的一套投影，将投影参数存进检查点。混合矩阵则为每个 token 重新计算。

```python
import torch
from channel_mixer import ChannelMixer

hidden = torch.randn(2, 32, 512)
small = ChannelMixer()
shared_key = ChannelMixer(global_keys=True)
print(small(hidden).shape, shared_key(hidden).shape)  # 两者都是 [2, 32, 512]
```

**每层每个 token 的主要矩阵计算量。** 将 Q/K 投影、通道打分及对值加权求和都计入，小模型需要 3,178,496 次乘加，共享键模型需要 5,341,184 次，原始 `512 → 2048 → 512` FFN 需要 2,097,152 次。这里略去 softmax、FFN 激活函数等逐元素运算。

我们在小模型第 138,250 步的同一检查点上做了三项推理时对照，均以微批量 1 评估全部 262,143 个留出目标。使用训练得到的动态混合矩阵时，NLL 为 **1.5790**。将其替换为从 128 个训练块估计的各组固定平均矩阵后，NLL 升至 **8.2931**。将全部八层混合器的输出置零后，NLL 为 **7.1277**。这组结果衡量已训练权重对推理时修改的敏感程度。[消融结果](results/channel_ablation.json) · [评估脚本](evaluate_channel_ablation.py)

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

在支持 BF16 的 NVIDIA GPU 上，Triton 算子把通道打分、softmax 和对标量 V 的加权求和放到同一个内核中。每个前向程序处理一组 64 个通道。54 维版的一个反向程序用 FP32 累加八组对共享键的梯度。得分保留在片上，前向额外为每行保存一个 FP32 归一化值，反向据此重算概率。原有 Q、K 投影矩阵及其检查点格式均可直接使用。[FlashAttention 论文](https://arxiv.org/abs/2205.14135)

小模型在 RTX 5090 上，每批输入 16 条、每条 512 token 时，从 eager 换到 Triton，单层前向新增显存峰值从 3,088.5 降至 552.5 MiB，反向从 4,648.5 降至 1,080.5 MiB。八层整模型用 AdamW 训练，微批量 16 时峰值从 25.17 降至 13.36 GiB，换到微批量 32 后峰值为 25.91 GiB。各组实验每次优化器更新均使用 32 条序列。[算子与整模型实测数据](results/operator_benchmarks.json) · [完整训练步测试脚本](benchmark_story_step.py)

环境变量 `CHANNEL_MIXER_BACKEND` 可选 `triton`（显式使用专用算子）、`eager`（原公式）和 `sdpa`（小模型可选，将标量 V 补零至宽度 8 的 cuDNN 版本）。默认 `auto` 在支持的 CUDA BF16 输入上使用 Triton，其余情况走原公式。Triton 反向支持一阶梯度，实测环境为 PyTorch 2.11.0+cu130 和 triton-windows 3.7.0.post26。在空闲 CUDA 设备上运行 `python benchmark_channel_mixer.py --batch 16` 可复核数值误差和峰值显存。整轮训练入口沿用原公式计算验证指标，便于与历史成绩比较。

### 用发布的两套权重生成故事

将 `drop-the-ffn-small-step-239250.pt` 和 `TinyStories-28M-official.zip` 下载到仓库根目录。前者为小模型的推理专用权重。压缩包内含来自 `roneneldan/TinyStories-28M` 的七个原始文件（包括官方权重和分词器），另附来源记录。下面的命令适用于 Python 3.12，可用同一条提示在 CPU 上运行两个模型。[下载两套权重](https://github.com/jiaminres/drop-the-ffn/releases/tag/tinystories-pair-step-239250)

```shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m zipfile -e TinyStories-28M-official.zip assets/model
python generate_story.py --checkpoint drop-the-ffn-small-step-239250.pt --prompt "Once upon a time," --max-new-tokens 160 --out runs/story_samples/small.json
python generate_story.py --official --prompt "Once upon a time," --max-new-tokens 160 --out runs/story_samples/official.json
```

重复传入 `--prompt` 可生成多篇故事。输出的 JSON 包含完整提示、续写、生成的 token ID 和停止原因。若要使用自己训练的共享键模型，可把该模型的本地 `checkpoint.pt` 或 `best.pt` 传给 `--checkpoint`，加载器会从文件中识别模型版本。

### 从零训练任一配置

实验使用支持 BF16 的 NVIDIA GPU 和 Python 3.12。在仓库根目录的虚拟环境中安装实验所用 CUDA 版 PyTorch，然后准备语料和基线。在 Windows 上需要融合算子时，安装 PyTorch 后可执行 `python -m pip install triton-windows==3.7.0.post26`。

```shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python download_assets.py
python prepare_data.py
python prepare_data.py --train-tokens 0 --output-dir assets/processed_full
python story_validation.py --official --device cuda --micro-batch 4 --out runs/story_reference/official.json
```

按要训练的模型选择对应命令。共享键模型保留十轮训练配置，跑完第七个整轮后暂停。在原命令末尾添加 `--resume` 可从最近训练断点恢复。如要继续训练到第七轮之后，恢复时去掉 `--pause-after-epoch 7`。

```shell
python train_full_epochs.py --variant dynamic --story-from-scratch --story-only-validation --max-epochs 10 --micro-batch 16 --out runs/dynamic_story10
python train_full_epochs.py --variant dynamic_global54 --story-from-scratch --story-only-validation --max-epochs 10 --pause-after-epoch 7 --micro-batch 32 --out runs/dynamic_global54_story10
```

训练器读取 `assets/processed_full/train.bin`、`assets/processed/valid.bin`、`runs/story_reference/official.json` 中的官方分数及本地模型配置。每轮覆盖 2,119,489 篇故事的全部 **463,833,311 个下一词元预测目标**。打包器将短故事合并，将长故事切分，最长 512 个 token。损失计算忽略填充标签。[打包代码](story_packing.py)

两组都从随机权重（种子 42）和全新的 AdamW 状态开始，学习率在 500 次更新内升至 0.0003，随后保持恒定。每次优化器更新使用 32 条序列。小模型在第 79,250 步从微批量 16 切换到融合算子的微批量 32，从第一轮起就有轮末故事验证分数，第 97,000 步开始只做故事打包的轮内验证。以上命令从零步起即采用单一故事验证。训练器在各自运行目录中将轮末 NLL 最低的模型保存为 `best.pt`，可恢复的最新训练状态保存为 `checkpoint.pt`。

源文件下载后，预处理、评分、训练和生成均可离线运行。`python download_assets.py --verify-only` 会核对九个本地源文件。`python download_assets.py --direct` 支持 HTTP 分片续传；本机验证过的镜像直连命令为 `python download_assets.py --endpoint https://hf-mirror.com --no-proxy`。

### 早期的 2,000 万 token 试跑

下图来自早期实验。模型从 2,000 万个预测目标的试跑断点再训练两整轮，第一轮结束时验证损失为 **1.7319**，第二轮为 **1.6584**（困惑度 **5.25**）。该实验在固定 512-token 块的 **131,072 个留出预测目标** 上评测，官方检查点损失为 **1.5869**（困惑度 **4.89**）。页首故事打包实验使用另一组验证目标。[早期验证数据](results/validation.csv)

![早期试跑及续训的验证曲线。横轴为累计训练目标数，纵轴为固定块验证损失](results/validation.svg)

要复现这次试跑，准备好文件后依次运行 `python train_experiment.py --variant pretrained --out runs/pretrained`、`python train_experiment.py --variant dynamic --out runs/dynamic` 和 `python train_full_epochs.py --micro-batch 16 --pause-after-epoch 2`。最后一条命令会加载试跑模型和 AdamW 状态。安装 Matplotlib 后，运行 `python results/export_validation.py --runs runs` 即可根据日志重新生成这张图。

## 研究来源与许可

实验使用 Ronen Eldan 和 Yuanzhi Li 发布的 TinyStories 语料及 GPT-Neo 官方参考模型。训练语料来自上游数据集。本次配对发布附上了官方原始模型文件及来源记录。仓库代码使用 [Apache-2.0 许可证](LICENSE)。[TinyStories 论文](https://arxiv.org/abs/2305.07759) · [原始语料](https://huggingface.co/datasets/roneneldan/TinyStories) · [官方 28M 权重](https://huggingface.co/roneneldan/TinyStories-28M)
