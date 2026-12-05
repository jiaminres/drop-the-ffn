# 放弃静态 FFN · 用列注意力训练 TinyStories 语言模型

[English](README.md) · [下载权重与校验值](https://github.com/jiaminres/drop-the-ffn/releases/tag/column-attention-256-step-62500) · [评测结果 JSON](results/comparison.json) · [在 CPU 上试跑](#下载权重并续写)

这是一个 1.07 亿参数的自回归语言模型。它保留跨 token 的序列注意力，用**列注意力**替换全部八个 Transformer 块的 FFN。每个 token 根据自己的激活生成八张 256 × 256 的动态权重矩阵，重新组合通道。

**长期目标是让显存有限的设备也能在本地运行高质量模型。** 我们想检验，能否用设备上的额外计算换取更少的常驻权重，让消费级 GPU 和机器人的机载计算机承担更多推理工作。

## TinyStories 验证结果

**本次发布为训练中途的第 62,500 步检查点**，累计训练 819,174,849 个下一 token 预测目标，约合 1.77 轮，计划训练 20 轮。对照选用 TinyStories 原作者公开的基础版中总参数量最接近的 `TinyStories-2Layers-33M`。参数统计包含嵌入，共享权重只计一次。[官方权重及固定版本](https://huggingface.co/roneneldan/TinyStories-2Layers-33M/tree/f9cb5b1e9f9664843c179b9f7115d610c6df1be0)

| 模型 | 总参数量 | 验证损失 NLL ↓ | 困惑度 PPL ↓ |
| --- | ---: | ---: | ---: |
| **列注意力 · 256 槽** | **107,279,872** | **1.41145** | **4.10189** |
| 官方 TinyStories-2Layers-33M | 78,748,672 | 1.56327 | 4.77440 |

两个模型均在**相同的 215,176 个验证目标**上计分，使用 512-token 上下文、微批 4、eager 注意力和 BF16 自动混合精度。独立评测脚本在同一张 RTX 5090 上重新测量了导出的第 62,500 步列注意力权重和官方权重。列注意力模型总参数多 36.2%，两者的深度、位置编码及训练历史也有差异。本表衡量的是这批故事上的下一 token 预测表现。

### 评测口径

- **数据。** 训练流包含 2,119,489 篇完整故事。验证使用固定版本 TinyStories 原始验证文件开头的 1,401 篇完整故事，使用相同的 50,257 词元词表，每篇末尾加故事结束标记。[数据版本](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64)
- **去重。** 其中 262 篇的完整 token 序列与训练集中的故事完全相同。评测保留两个模型共有的打包输入和上下文，在计分时屏蔽重复故事的目标。剩余 1,139 篇贡献 215,176 个计分目标。短故事可拼在同一个块里，长故事可跨块。[打包代码](story_packing.py) · [评测代码](story_validation.py)
- **指标。** NLL 是所有计分目标的负对数概率之和除以目标数，使用自然对数。困惑度为 `exp(NLL)`。JSON 记录权重、分词器、数据流和去重掩码的哈希值。CSV 包含截至第 62,000 步的训练过程 GPU 验证记录，以及第 62,500 步发布权重的单独复测。[机器可读的对照结果](results/comparison.json) · [验证历史 CSV](results/validation-history.csv) · [含四层基线的早期 CPU 对照](https://huggingface.co/datasets/roneneldan/TinyStories/discussions/28)

## 为什么关心静态权重和带宽

一块 GPU 可以有足够的算力生成下一个 token，却没有足够的显存同时容纳模型权重、KV 缓存和工作区。对于带大型稠密 FFN 的模型，一种办法是把部分权重放在系统内存，逐层搬到 GPU。如果传输耗时超过该层计算能够掩盖的时间，生成就要等数据，单 token 延迟随之上升。换用更大显存的硬件又会推高部署成本。对依靠端侧计算及时作出响应的机器人，这两种代价都很实际。[单卡模型卸载研究 FlexGen](https://arxiv.org/abs/2303.06865)

列注意力提供了一种具体的取舍。令每组查询数和共享键数都为 `m`，保持 512 维残差、8 组输入和 54 维 Q/K 固定，并使用输出投影。按本实现的矩阵形状，每层四张投影共有 **`35,712 × m` 个可训练权重**，每个 token 的 QK 打分需要 **`8 × 54 × m²` 次乘加**。沿这一扩宽方式，打分计算量随混合器投影参数量的平方增长。槽数翻倍，投影参数翻倍，每个 token 能生成的通道分数增至四倍。在当前 `m = 256` 时，每层为每个 token 动态计算 524,288 个分数，由融合算子在片上分块处理。[列注意力投影](channel_mixer.py) · [分块打分实现](channel_attention_triton.py)

如果这种计算密集的设计能用更少的可训练参数达到相同质量，那么推理时就有机会减少常驻权重和权重搬运，让更多模型适合本地部署。在设备数、梯度精度和同步频率相同的数据并行训练中，需要同步的梯度字节数随可训练参数量增长。以较少参数承担较多本地计算，有望降低消费级显卡之间的带宽压力，使普通机器协同训练更可行。后续可在相同质量下测量峰值显存、单 token 延迟和多机每步通信量，检验这些部署设想。[PyTorch 分布式数据并行的梯度同步](https://docs.pytorch.org/docs/stable/notes/ddp.html)

## 一个 token 如何生成通道权重

残差宽度为 512。八层都使用全局因果行注意力，16 个头各自对 32 维的行 Q、K 应用 RoPE。随后，列注意力在单个 token 内完成以下运算。

1. 将 512 个通道分成八组，每组 64 个通道。八组共用一张 Q 投影矩阵，每组生成 256 个 54 维查询。
2. 整个 token 生成一套 256 个 54 维键，以及 256 个标量值。八组共用这套 K 和 V。
3. 每组计算 `A = softmax(Q @ K.T / sqrt(54), dim=-1)` 和 `y = A @ v`。拼接八组输出，再将 2,048 维投影回 512 维并接入残差。

Q、K、V 和输出投影是学习得到的参数。矩阵 `A` 的混合系数则对每个位置重新生成。固定通道数时，列打分对序列长度 `n` 是 **O(n)**，每层需要 `n × 8 × 256² × 54` 次乘加。全局行注意力的打分仍随 `n` 平方增长。训练中的 BF16 Triton 算子在片上分块打分，反向时重算 Q。[列注意力](channel_mixer.py) · [Triton 算子](channel_attention_triton.py) · [带 RoPE 的行注意力](rotary_row_attention.py)

从第 58,061 次更新起，在 GPU 上用 BF16 训练打包样本时，八层行注意力均使用 PyTorch 融合 SDPA。Q、K 经 RoPE 旋转后沿用 GPT-Neo 的打分尺度（`scale=1.0`）和全局因果掩码。前向分块计算在线 softmax，反向按块重算分数，省去了每个头完整的序列概率表。固定验证协议继续对行、列注意力使用 eager，以便与历史损失对照。运行 `python verify_wide_model.py --cuda-row` 可在本机对照输出、梯度、耗时和峰值显存。[行注意力验证](verify_wide_model.py)

## 下载权重并续写

克隆仓库后，在仓库根目录用 Python 3.12 运行下面的命令。[模型配置](assets/model/config.json)和[分词器](assets/model/tokenizer.json)已经随仓库提供。另从 GitHub Releases 下载推理权重 **column-attention-256-step-62500.pt**，放在与本 README 同一级的目录。装好依赖、下载权重后即可离线续写。[下载模型权重](https://github.com/jiaminres/drop-the-ffn/releases/download/column-attention-256-step-62500/column-attention-256-step-62500.pt) · [文件来源](THIRD_PARTY_NOTICES.md)

```shell
python -m pip install -r requirements.txt
python generate_story.py --checkpoint column-attention-256-step-62500.pt --device cpu --prompt "One day, a little bird found a red ribbon." --max-new-tokens 256 --out runs/story.json
python -c "import json; print(json.load(open('runs/story.json', encoding='utf-8'))['stories'][0]['full_text'])"
```

用这份权重和上述开头做 CPU 贪心续写时，模型自行输出了故事结束符。记录中包含完整输入、模型原文和解码设置。[续写示例](results/generation-example.json)

也可下载此前的权重，对同一开头做续写对照。[第 53,500 步](https://github.com/jiaminres/drop-the-ffn/releases/tag/column-attention-256-step-53500) · [第 59,000 步](https://github.com/jiaminres/drop-the-ffn/releases/tag/column-attention-256-step-59000)

在 PowerShell 中运行 `Get-FileHash column-attention-256-step-62500.pt -Algorithm SHA256` 可查看文件的 SHA-256。在 Linux 上可运行 `sha256sum column-attention-256-step-62500.pt`。将输出与发布的校验值对照。[SHA256SUMS.txt](https://github.com/jiaminres/drop-the-ffn/releases/download/column-attention-256-step-62500/SHA256SUMS.txt)

## 复现两行验证分数

下载固定版本的语料和官方对照权重，编码后在支持 BF16 的 CUDA 显卡上评测两个模型。表中结果使用 RTX 5090。若要在 CPU 上做对照，可将两条命令都改成 `--device cpu`。

```shell
python download_assets.py
python prepare_data.py
python story_validation.py --official --device cuda --precision bf16 --threads 8 --micro-batch 4 --out runs/official-score.json
python story_validation.py --checkpoint column-attention-256-step-62500.pt --device cuda --precision bf16 --threads 8 --micro-batch 4 --out runs/column-score.json
```

加载固定版本的官方权重时，Transformers 可能会把 `attention.bias` 和 `attention.masked_bias` 标成多余的缓冲区。我们已核对库重新构造的因果掩码与权重文件中的掩码一致，全部可学习权重均已加载。

## 从零训练

这次训练使用 RTX 5090、CUDA BF16、Triton 列注意力和 CPU AdamW，主权重与两份动量均为 FP32。随机种子为 42，学习率在前 500 步升至 0.0003，之后保持恒定。截至第 58,444 步，每次更新使用 32 条打包序列，其中前 250 步的微批为 8，此后为 32。从第 58,445 步起，一次前向和反向处理 40 条序列，随后更新一次参数。按上节命令准备好语料后，以下命令从零开始使用 40/40。一般中断后，在相同运行目录使用 `python train_full_epochs.py --resume` 即可沿用断点的批量设置。通过网页暂停的训练请点击页面上的“继续训练”，这会清除暂停请求并加载断点。发布页的权重可用于推理和评测，断点续训还需要训练器保存的优化器状态和数据位置。[训练器](train_full_epochs.py)

```shell
python train_full_epochs.py --cpu-optimizer --max-epochs 20 --micro-batch 40 --batch-sequences 40
```

使用 RTX 5090、512-token 上下文、在线行注意力和 CPU AdamW 时，微批 32 的 PyTorch 单步峰值为 16.64 GiB（第 58,440 步），微批 40 为 20.74 GiB（第 58,450 步）。这里用 `torch.cuda.max_memory_allocated()` 统计张量分配，CUDA 上下文及 PyTorch 分配器缓存也会占用整卡显存。

从完整的本地训练断点导出推理权重，可运行以下命令。

```shell
python export_checkpoint.py --checkpoint runs/dynamic_global54_sharedv_256_rope_story20/checkpoint.pt --out column-attention-local.pt
```

GPU 训练环境为 PyTorch 2.11.0+cu130 和 triton-windows 3.7.0.post26。复用该环境时，从 `https://download.pytorch.org/whl/cu130` 安装 CUDA 版 PyTorch，再安装 `triton-windows==3.7.0.post26`。可用 `python verify_wide_model.py` 在 CPU 上检查架构，或用 `python verify_wide_model.py --cuda-mixer` 检查 CUDA 算子。训练期间运行 `python live_loss.py` 可通过 8765 端口查看实时损失。

启动图表服务时加上 `--trainer-python <训练环境的Python路径>`，手机连同一 Wi-Fi 后打开 `http://电脑的局域网IP:8765/` 就能控制训练。任何能访问面板的设备都可以暂停或继续。暂停会在安全的训练步边界保存模型、优化器和随机数状态并退出训练进程。等页面显示“训练已退出，可切换挖矿”即可把显卡用于其他任务，点击“继续训练”会加载同一断点。

本项目代码采用 [Apache-2.0](LICENSE)。TinyStories 由 Ronen Eldan 和 Yuanzhi Li 创建。[原论文](https://arxiv.org/abs/2305.07759) · [上游数据集](https://huggingface.co/datasets/roneneldan/TinyStories)
