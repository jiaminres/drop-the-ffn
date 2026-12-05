# 放弃静态 FFN · 用列注意力训练 TinyStories 语言模型

[English](README.md) · [在 CPU 上续写](#下载权重并续写) · [查看验证结果](#tinystories-验证结果)

这个 1.07 亿参数的语言模型保留了 Transformer 的因果注意力，把八层里的前馈网络（FFN）全部换成了**列注意力**。因果注意力让一个 token 回看前面的词。列注意力让它根据自己的激活值，决定怎样组合内部的 512 个通道。

## 为什么做这个项目

我们想让个人电脑和机器人也能在本地运行能力足够强的语言模型，少依赖云端推理。消费级显卡有时算得动模型，显存却装不下全部权重。运行时从系统内存反复搬运权重会拖慢生成，换更大显存的显卡又会增加成本。

**如果让每个 token 现场计算通道之间的混合权重，能否用更多计算换取更少的模型参数，同时保持预测质量？** 我们从 TinyStories 开始，用验证损失衡量换掉全部 FFN 后模型预测下一个 token 的表现。如果能用更少的参数达到同等质量，多台消费级显卡一起训练时，每次更新需要在机器之间同步的梯度数据也会更少。

## 下载权重并续写

使用 Python 3.12。克隆仓库后，下载 **column-attention-256-step-62500.pt**，放在与本 README 同一级的目录。模型配置和分词器已经包含在仓库里。装好依赖并下载权重后，就能在 CPU 上离线续写。[下载模型权重](https://github.com/jiaminres/drop-the-ffn/releases/download/column-attention-256-step-62500/column-attention-256-step-62500.pt) · [文件校验值](https://github.com/jiaminres/drop-the-ffn/releases/download/column-attention-256-step-62500/SHA256SUMS.txt)

在仓库根目录运行下面两条命令。

```shell
# 安装运行所需的 Python 包，同一环境只需安装一次。
python -m pip install -r requirements.txt

# 让模型在 CPU 上接着引号里的开头写，把故事保存到 runs/story.json。
python generate_story.py --checkpoint column-attention-256-step-62500.pt --prompt "One day, a little bird found a red ribbon." --max-new-tokens 256 --out runs/story.json
```

打开 `runs/story.json`，其中的 `full_text` 就是包含开头的完整故事。想试自己的开头，替换引号里的英文即可。`256` 是最多续写的 token 数，模型也可以提前结束。[查看这段开头的实际续写](results/generation-example.json)

## TinyStories 验证结果

这份权重保存在第 62,500 步。当时模型累计预测了 819,174,849 个训练 token，相当于读过约 1.77 遍训练集，目标是训练 20 轮。我们在同一张 RTX 5090 上测了这份权重，以及官方公开的基础模型中总参数量最接近的一款。两项指标都是越低越好。[官方对照权重](https://huggingface.co/roneneldan/TinyStories-2Layers-33M/tree/f9cb5b1e9f9664843c179b9f7115d610c6df1be0)

| 模型 | 总参数量 | 验证损失（NLL） | 困惑度 |
| --- | ---: | ---: | ---: |
| **列注意力 · 256 槽** | **107,279,872** | **1.41145** | **4.10189** |
| 官方 TinyStories-2Layers-33M | 78,748,672 | 1.56327 | 4.77440 |

我们取官方验证文件开头的 1,401 篇完整故事，其中 262 篇也完整地出现在训练集里。两个模型读到的输入相同，只对其余 1,139 篇的 215,176 个目标 token 计分。NLL 是真实下一个 token 的平均负对数概率，困惑度等于 `exp(NLL)`。列注意力模型比官方对照多 36.2% 的参数，两者的层数、位置编码和训练历史也不同。要单独衡量替换 FFN 带来的效果，还需要在相同参数量和训练预算下做对照。[完整评测记录](results/comparison.json) · [验证损失随训练步数的变化](results/validation-history.csv)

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
python story_validation.py --checkpoint column-attention-256-step-62500.pt --device cuda --threads 8 --out runs/column-score.json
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

在 GPU 训练时，列注意力的 Triton 算子分块计算分数，在反向传播时重算 Q。从第 58,061 步起，行注意力也采用了分块计算的在线 softmax，通过 PyTorch 的融合算子 SDPA 省去每个头完整的概率表。[算子验证和显存测试](verify_wide_model.py)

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

这条命令从第一步就使用批量 40。已发布的模型在前 58,444 步每次更新使用 32 条序列，随后改为 40 条。使用 512-token 序列块和融合行注意力时，我们在 RTX 5090 上测得微批 32 的单步张量显存峰值为 16.64 GiB，微批 40 时为 20.74 GiB。[训练代码](train_full_epochs.py) · [故事打包方式](story_packing.py)

<details>
<summary>从断点继续训练、查看损失曲线或导出自己的权重</summary>

```shell
# 训练中断后，从训练器保存在本机的完整断点继续。
python train_full_epochs.py --resume
```

```shell
# 在另一个终端启动实时损失面板，默认端口为 8765。
python live_loss.py
```

如果还想用面板暂停和继续默认的训练任务，启动面板时加上 `--trainer-python`，后面填写训练环境中 Python 解释器的完整路径。手机连同一 Wi-Fi 后，打开 `http://电脑的局域网IP:8765/` 即可操作。能访问该地址的设备都能控制训练。用面板暂停后，点页面上的 **继续训练** 即可恢复。

```shell
# 把本地完整训练断点导出为可用于续写的权重文件。
python export_checkpoint.py --checkpoint runs/dynamic_global54_sharedv_256_rope_story20/checkpoint.pt --out column-attention-local.pt
```

</details>

[历史权重](https://github.com/jiaminres/drop-the-ffn/releases) · [TinyStories 数据集](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) · [TinyStories 论文](https://arxiv.org/abs/2305.07759) · [代码许可证](LICENSE) · [随仓库分发的文件来源](THIRD_PARTY_NOTICES.md)
