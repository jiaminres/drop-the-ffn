# 放弃静态 FFN · 用列注意力训练 TinyStories 语言模型

[English](README.md) · [在 CPU 上续写](#下载权重并续写) · [查看验证结果](#tinystories-验证结果) · [作者的思考](#作者的思考)

这个 1.07 亿参数的语言模型保留了 Transformer 的因果注意力，把八层里的前馈网络（FFN）全部换成了**列注意力**。因果注意力让一个 token 回看前面的词。列注意力让它根据自己的激活值，决定怎样组合内部的 512 个通道。

## 为什么做这个项目

我们想让个人电脑和机器人也能在本地运行能力足够强的语言模型，少依赖云端推理。消费级显卡有时算得动模型，显存却装不下全部权重。运行时从系统内存反复搬运权重会拖慢生成，换更大显存的显卡又会增加成本。

**如果让每个 token 现场计算通道之间的混合权重，能否用更多计算换取更少的模型参数，同时保持预测质量？** 我们从 TinyStories 开始，用验证损失衡量换掉全部 FFN 后模型预测下一个 token 的表现。如果能用更少的参数达到同等质量，多台消费级显卡一起训练时，每次更新需要在机器之间同步的梯度数据也会更少。

## 下载权重并续写

使用 Python 3.12。克隆仓库后，下载 **column-attention-256-step-121106.pt**，放在与本 README 同一级的目录。模型配置和分词器已经包含在仓库里。装好依赖并下载权重后，就能在 CPU 上离线续写。[下载模型权重](https://github.com/jiaminres/drop-the-ffn/releases/download/column-attention-256-step-121106/column-attention-256-step-121106.pt) · [文件校验值](https://github.com/jiaminres/drop-the-ffn/releases/download/column-attention-256-step-121106/SHA256SUMS.txt)

在仓库根目录运行下面两条命令。

```shell
# 安装运行所需的 Python 包，同一环境只需安装一次。
python -m pip install -r requirements.txt

# 让模型在 CPU 上接着引号里的开头写，把故事保存到 runs/story.json。
python generate_story.py --checkpoint column-attention-256-step-121106.pt --prompt "One day, a little bird found a red ribbon." --max-new-tokens 256 --out runs/story.json
```

打开 `runs/story.json`，其中的 `full_text` 就是包含开头的完整故事。想试自己的开头，替换引号里的英文即可。`256` 是最多续写的 token 数，模型也可以提前结束。[查看这段开头的实际续写](results/generation-example.json)

## TinyStories 验证结果

这份权重保存在第 121,106 步，相当于训练了 3.80 轮。下表选用官方模型中总参数量最接近的一款作对照。两者均在同一张 RTX 5090 上评测，两项指标都是越低越好。[官方对照权重](https://huggingface.co/roneneldan/TinyStories-2Layers-33M/tree/f9cb5b1e9f9664843c179b9f7115d610c6df1be0)

| 模型 | 总参数量 | 验证损失（NLL） | 困惑度 |
| --- | ---: | ---: | ---: |
| **列注意力 · 256 槽** | **107,279,872** | **1.37290** | **3.94677** |
| 官方 TinyStories-2Layers-33M | 78,748,672 | 1.56327 | 4.77440 |

我们取官方验证文件开头的 1,401 篇完整故事，其中 262 篇也完整地出现在训练集里。两个模型读到的输入相同，只对其余 1,139 篇的 215,176 个目标 token 计分。NLL 是真实下一个 token 的平均负对数概率，困惑度等于 `exp(NLL)`。列注意力模型比官方对照多 36.2% 的参数，两者的层数、位置编码和训练历史也不同。要单独衡量替换 FFN 带来的效果，还需要在相同参数量和训练预算下做对照。[完整评测记录](results/comparison.json) · [验证损失随训练步数的变化](results/validation-history.csv)

从第 115,000 步至第 121,000 步，验证损失在 1.371 至 1.376 之间波动。想直接看看两个模型写出来的故事，可以打开发布页。里面有十段验证集开头、两款模型各自的完整续写原文和中文翻译。[查看十组续写对照](https://github.com/jiaminres/drop-the-ffn/releases/tag/column-attention-256-step-121106)

### 复现验证分数

使用上面下载的权重和 Python 环境。要复现表中的 GPU 分数，需要支持 BF16 的 NVIDIA 显卡和 CUDA 版 PyTorch。

```shell
# 安装本次评测使用的 CUDA 13.0 版 PyTorch。
python -m pip install torch==2.11.0+cu130 --index-url https://download.pytorch.org/whl/cu130
```

```shell
# 下载 TinyStories 原始语料和用于对照的官方模型权重。
python download_assets.py

# 给故事分词，把训练集和验证集保存为本地文件。
python prepare_data.py

# 评测官方模型，把验证损失和困惑度保存到 official-score.json。
python story_validation.py --official --device cuda --threads 8 --out runs/official-score.json

# 在同一批故事上评测列注意力模型，把结果保存到 column-score.json。
python story_validation.py --checkpoint column-attention-256-step-121106.pt --device cuda --threads 8 --out runs/column-score.json
```

评测脚本默认使用 BF16 混合精度，每次处理 4 个长度不超过 512 token 的序列块。如果用 CPU 评测，把两条评测命令中的 `--device cuda` 都改成 `--device cpu`。生成的 JSON 文件里，`story_val_nll` 是验证损失，`story_val_ppl` 是困惑度。[评测代码](story_validation.py)

## 列注意力怎样混合通道

每个 token 的 512 个通道分为八组，每组生成 256 个查询。整个 token 生成 256 个键和 256 个标量值，供八组共用。每组用 `softmax(QKᵀ / √54)` 算出权重，对这些值加权求和。八组输出拼接后，再投影回 512 维。[列注意力实现](channel_mixer.py)

把每组的槽数记为 `m`。固定其他维度时，每层的四个投影共有 `35,712 × m` 个可学习权重。每个查询和键都有 54 个分量，每个值是一个标量。

| 投影 | 权重数怎么算 | `m = 256` 时 |
| --- | --- | ---: |
| Q（输入为每组的 64 个通道） | `64 × (54m) = 3,456m` | 884,736 |
| K（输入为全部 512 个通道） | `512 × (54m) = 27,648m` | 7,077,888 |
| V（输入为全部 512 个通道） | `512 × m = 512m` | 131,072 |
| 输出投影（拼接八组结果） | `(8m) × 512 = 4,096m` | 1,048,576 |
| **每层合计** | **`35,712m`** | **9,142,272** |

八组各自输入 64 个通道，但都乘**同一张 Q 矩阵**。这张矩阵用八次，参数只算一份。输出投影同时接收八组结果，所以它的输入宽度是 `8m`。

每个 token 计算分数需要 `8 × 54 × m²` 次乘加。槽数翻倍，投影参数翻倍，而能算出的通道分数变成四倍。通道宽度固定时，列注意力处理长度为 `n` 的序列，计算量是 **O(n)**。全局行注意力仍需对 token 两两打分，计算量是 **O(n²)**。[列注意力 Triton 算子](channel_attention_triton.py) · [使用 RoPE 的行注意力](rotary_row_attention.py)

## 作者的思考

在有限数值精度和有限上下文下，我把语言模型想成一台状态极多的有限状态机。即使读到同一个词，前文不同，激活也可能进入不同的状态，给出不同的下一词概率。这让我想问，究竟有多少计算路径需要提前写进权重，又有多少可以由输入在推理时决定？

我用河道和水流来理解它。训练静态权重，像在一片土地上预先挖出纵横交错的河道。推理时，水从不同入口流进，沿途分流、汇合，最终到达不同出口。河道像 FFN 的权重矩阵，水流像激活。我说河道的“状态密度低”、水流的“状态密度高”，指的是一次推理中河道的位置固定，水流却随输入不断变化。在普通 FFN 中，输入会改变哪些特征被激活，各通道仍通过同一组学到的矩阵组合。

自注意力给了我另一种思路。学到的投影提供比较工具，各位置的激活相互匹配，决定当前 token 要从哪些位置取多少信息。我把这个思路移到通道之间，让每个输出槽根据当前 token 选择怎样组合输入值。如果许多输入都适合同一种组合，模型可以学会反复使用近似固定的混合权重。我更感兴趣的是，换一个上下文，它会在什么时候改用另一套组合。能否借此完整复现任意 FFN，还要考虑 softmax 的归一化约束、Q/K 的维度和 FFN 的非线性。

再往前想一步，如果有一套固定的数学算法，本身足以在丰富的状态之间完成所需的推理，是否可以只训练区分输入 token 的嵌入（embedding），并把同一张表用于输出？这取决于算法能否承担那些通常由可学习层完成的变换。这个 TinyStories 模型仍然训练多组投影，它只检验了这个设想的第一步。

## 从零训练

训练前先安装 CUDA 版 PyTorch，并运行上节下载语料、给故事分词的两条命令。如果使用 Windows，再安装训练算子用到的 Triton。

```shell
# 仅在 Windows 上用 GPU 训练时安装这个 Triton 版本。
python -m pip install triton-windows==3.7.0.post26
```

```shell
# 从零训练 20 轮，每处理 40 条序列更新一次参数，AdamW 优化器在 CPU 上运行。
python train_full_epochs.py --cpu-optimizer --max-epochs 20 --micro-batch 40 --batch-sequences 40
```

如果显存不够，可以调小 `--micro-batch`。保留 `--batch-sequences 40`，每次更新仍会用到 40 条序列。[训练代码](train_full_epochs.py)

<details>
<summary>从断点继续训练、查看损失曲线或导出自己的权重</summary>

```shell
# 训练中断后，从训练器保存在本机的完整断点继续。
python train_full_epochs.py --resume
```

```shell
# 在另一个终端启动面板，然后用浏览器打开 http://127.0.0.1:8765/ 查看损失曲线。
python live_loss.py --host 127.0.0.1
```

```shell
# 把本地完整训练断点导出为可用于续写的权重文件。
python export_checkpoint.py --checkpoint runs/dynamic_global54_sharedv_256_rope_story20/checkpoint.pt --out column-attention-local.pt
```

</details>

[历史权重](https://github.com/jiaminres/drop-the-ffn/releases) · [TinyStories 数据集](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) · [TinyStories 论文](https://arxiv.org/abs/2305.07759) · [代码许可证](LICENSE) · [随仓库分发的文件来源](THIRD_PARTY_NOTICES.md)
