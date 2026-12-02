# Drop the FFN · A Column Attention Transformer

**A Transformer that builds a channel-mixing matrix for each token from its own activations.**

[简体中文](README.zh-CN.md) · [Step 157,000 inference weights](https://github.com/jiaminres/drop-the-ffn/releases/tag/story10-step-157000) · [Epoch measurements](results/story_epochs.csv) · [Generated stories](results/story_samples.md) · [PyTorch module](channel_mixer.py)

**Self-attention lets a token use its activations to decide which tokens to read. Can a channel use the same scoring idea to decide which channels to read and take over the FFN's job?** Drop the FFN tests that question on TinyStories.

**The replacement uses one eighth of the original FFN's matrix weights.** Total model size falls from 51.99M to 37.29M parameters (−28.3%). At **epoch 4 of a planned 10**, the model trained from scratch reached **1.5745 validation NLL**, compared with **1.5232** for the published TinyStories-28M checkpoint.

| Checkpoint | Next-token targets seen in this run | Validation NLL (nats/token) ↓ | Perplexity ↓ |
| --- | ---: | ---: | ---: |
| Column attention, epoch 1 | 463,833,311 | 1.6888 | 5.4131 |
| Column attention, epoch 2 | 927,666,622 | 1.6256 | 5.0815 |
| Column attention, epoch 3 | 1,391,499,933 | 1.5966 | 4.9361 |
| **Column attention, epoch 4** | **1,855,333,244** | **1.5745** | **4.8284** |
| Released weights, step 157,000 (during epoch 5) | 2,024,938,257 | 1.5730 | 4.8212 |
| Official TinyStories-28M | Pretrained separately | 1.5232 | 4.5869 |

All rows score the same **262,143 next-token targets** from 1,401 held-out stories, packed to a maximum context of 512 and evaluated in BF16 with microbatch 4. Lower scores are better. The official checkpoint provides a quality reference with a different training history. The epoch-four row is step 143,852. The downloadable weights are from step 157,000 during epoch five. [Epoch data](results/story_epochs.csv) · [Interim validation](results/story_validation_steps.csv) · [Channel ablation](results/channel_ablation.json)

## From token rows to channel columns

Picture the hidden state as a table with one row per token and one column per hidden channel. In this project, **row attention** means self-attention across token positions, and **column attention** means attention across channels within one token. We call the conventional row-attention-plus-FFN architecture the **Row Attention Transformer**. Our **Column Attention Transformer** retains row attention and replaces the FFN with column attention.

| Operation | What gets mixed | Where the forward-pass weights come from |
| --- | --- | --- |
| Row attention (Transformer self-attention) | Each token row reads from visible token rows, including itself. | Each head projects the activations into Q and K and scores visible tokens by dot product. For each query, softmax over key positions gives the weights used to mix V. |
| Standard FFN | Each token row combines channel features. | Tokens share the learned up- and down-projection matrices. The intermediate nonlinear activations depend on the input, so the same matrices can respond differently to different tokens. |
| Column attention (our channel mixer) | Within one token, each output channel reads from the 64 input channels in its group. | That group's activations generate channel queries and keys. For each output channel, softmax over input channels turns their pairwise scores into mixing weights for this pass. |

**Activation-generated weights** are the mixing coefficients computed on each forward pass. The learned projections that generate them are the parameters stored in the checkpoint. Both the mixer and the FFN transform channels at each token position. Their function classes differ: each mixer output is a weighted average within its group, while an FFN's down-projection can combine nonlinear features with signed coefficients. The experiment measures how much predictive quality survives this substitution.

## How activations generate the weights

Take one token with 512 hidden channels. Split it into eight groups of 64 channels. For each group vector `x`:

1. Two learned projections map the 64 input values to **Q** and **K**, each shaped `64 × 32`.
2. Compute `A = softmax(Q @ K.T / sqrt(32), dim=-1)`. Each row of the **64 × 64** matrix scores how much to read from every channel in that group.
3. Compute `y = A @ x` and concatenate the eight group outputs. Each output channel is a weighted average of the group's input values.

Each layer learns its own pair of projections. Every token and group in that layer shares those projections, while the **mixing weights A are generated afresh on the forward pass**. Gradients flow through both projections. Token attention, layer normalization and the residual connections follow the GPT-Neo backbone.

```python
import torch
from channel_mixer import ChannelMixer

mixer = ChannelMixer()
hidden = torch.randn(2, 32, 512)    # batch, tokens, hidden channels
mixed = mixer(hidden)              # same shape as hidden
print(sum(p.numel() for p in mixer.parameters()))  # 262144
```

## What actually shrank?

| Scope | Original TinyStories-28M | Drop the FFN |
| --- | ---: | ---: |
| Main matrix weights per FFN or replacement | 2,097,152 | **262,144** |
| Total trainable parameters, including embeddings | 51,987,968 | **37,287,424** |

The original FFN uses `512 → 2048 → 512`. The replacement has two `64 × 2048` projections per layer. Its smaller parameter count comes with a compute cost: per token and layer, the major matrix products require about **3.18M multiply-accumulates** for this implementation versus **2.10M** for the original FFN, before softmax and other elementwise operations. Training also retains channel-mixing activations for backpropagation. The experiment measures a parameter–quality trade-off. Effects on large dense models and MoE experts remain open research questions.

At step 138,250, we evaluated three interventions on the same checkpoint using all 262,143 held-out targets and microbatch 1. The learned input-dependent mixer scored **1.5790 NLL**. Replacing it with per-group mean matrices estimated from 128 training blocks raised NLL to **8.2931**. Zeroing all eight mixer outputs raised it to **7.1277**. These interventions measure how the trained weights respond to an inference-time change. [Ablation results](results/channel_ablation.json) · [Evaluation script](evaluate_channel_ablation.py)

## How much of a dense Row Attention Transformer belongs to the FFN?

Let `d` be both the hidden width and the total query projection width. Consider a dense decoder with a SwiGLU FFN of intermediate width `4d` and grouped-query attention (GQA). Assume equal per-head dimensions for Q, K and V, with **eight query heads sharing one key head and one value head** (for example, 32 query heads and 4 KV heads). [GQA paper](https://aclanthology.org/2023.emnlp-main.298/)

| Main matrices in one layer | Weight shapes | Parameters |
| --- | --- | ---: |
| FFN up, gate and down projections | Two `d × 4d`, one `4d × d` | `12d²` |
| Row attention Q and O projections | Two `d × d` | `2d²` |
| Row attention K and V projections | Two `d × (d/8)` | `0.25d²` |
| **Total per layer** | | **`14.25d²`** |

The FFN therefore accounts for **84.21% of the main matrix weights in a layer** (`12 / 14.25 = 16/19`). If a configuration specifies only “8 KV groups,” the sharing ratio also depends on the number of query heads.

The **whole-model share** depends on depth and vocabulary size. For 32 layers, `d = 4,096` and a vocabulary of 131,072, the FFNs contain 6.442B weights, row attention contains 1.208B, and each vocabulary matrix adds 0.537B. The FFN accounts for **78.69%** of the model's main weights with tied input and output embeddings, or **73.85%** with separate input and output weights. This example omits biases, normalization and other learned tables. The TinyStories baseline measured above uses a two-matrix FFN and ordinary multi-head attention.

### Worked example — the dense Qwen3.6-27B hybrid

Qwen3.6-27B repeats three Gated DeltaNet linear-attention layers and one gated full-attention layer 16 times. All 64 language layers have the same SwiGLU FFN with `3 × 5,120 × 17,408 = 267,386,880` weights per layer. The intermediate width is `3.4d`. Full attention uses 24 query heads and 4 KV heads of dimension 256 (six queries per KV head). Its joint query/gate projection has weight shape `[12,288, 5,120]`: each of the 24 heads gets 256 query components and 256 output-gate components. The linear-attention count includes its gates, convolution and state-update parameters. [Official architecture](https://huggingface.co/Qwen/Qwen3.6-27B#model-overview) · [Pinned configuration](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/config.json)

| Scope | All parameters in scope | Share from the language backbone FFNs |
| --- | ---: | ---: |
| One linear-attention layer (48 such layers) | 383,273,184 | 69.76% |
| One full-attention layer (16 such layers) | 372,255,232 | 71.83% |
| All 64 language backbone layers | 24,353,196,544 | **70.27%** |
| Main language model, including final norm and untied input/output vocabulary weights | 26,895,998,464 | **63.63%** |
| Entire released checkpoint, including vision and multi-token prediction (MTP) | 27,781,427,952 | **61.60%** |

Counts use the tensor shapes from all 15 official safetensors shard headers. The first two rows count one layer's FFN; the other rows count the same **17,112,760,320** weights across the 64 language FFNs. If replacements stored one eighth as many weights and every other module retained its size, the main language model would have **11.922B** parameters and the released checkpoint would have **12.808B**. This estimates a parameter budget; the quality of such a Qwen3.6-27B replacement has yet to be measured. [Official weight index](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/model.safetensors.index.json)

## Reproduce the experiment

### GPU implementation

The mixer can fuse channel scoring, softmax and the scalar-value reduction. On supported NVIDIA GPUs with Triton and BF16, one program owns a 64-channel group. It keeps scores on chip, saves one FP32 normalization value per row and reconstructs probabilities in backward. Both learned projection matrices and their checkpoint keys are shared with the eager implementation. This fixed-size specialization was informed by [FlashAttention](https://arxiv.org/abs/2205.14135).

On one RTX 5090, replacing eager with Triton at 16 sequences of 512 tokens reduced a single mixer's incremental allocated peak from 3,088.5 to 552.5 MiB during forward and from 4,648.5 to 1,080.5 MiB during backward. An eight-layer training update with AdamW measured 25.17 → 13.36 GiB at microbatch 16, or 25.91 GiB at fused microbatch 32. Both configurations used 32 sequences per optimizer update. [Benchmark measurements](results/operator_benchmarks.json) · [Full-update benchmark](benchmark_story_step.py)

Set `CHANNEL_MIXER_BACKEND` to `triton` to require the specialized kernel, `eager` for the original formula, or `sdpa` for the native cuDNN alternative that zero-pads scalar values to width 8. The default `auto` uses Triton for supported BF16 CUDA inputs and the eager path otherwise. The Triton backward supports first derivatives. We tested with PyTorch 2.11.0+cu130 and triton-windows 3.7.0.post26. Run `python benchmark_channel_mixer.py --batch 16` on an idle CUDA device to compare numerical results and memory peaks. The full-epoch trainer scores validation with the eager implementation for continuity across runs.

### Train the story-packed model from scratch

Run the commands from the repository root in a Python 3.12 virtual environment. The experiment used a BF16-capable RTX 5090 and the CUDA 13.0 build of PyTorch. For the optional fused backend on Windows, install `python -m pip install triton-windows==3.7.0.post26` after installing PyTorch.

```shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python download_assets.py
python prepare_data.py
python prepare_data.py --train-tokens 0 --output-dir assets/processed_full
python story_validation.py --official --device cuda --micro-batch 4 --out runs/story_reference/official.json
python train_full_epochs.py --story-from-scratch --story-only-validation --max-epochs 10 --micro-batch 16 --out runs/dynamic_story10
```

The commands prepare the training stream at `assets/processed_full/train.bin`, the fixed validation stream at `assets/processed/valid.bin`, and the official story-packed score at `runs/story_reference/official.json`. Training reads those files and the local configuration in `assets/model`. Each epoch covers **463,833,311 next-token targets** from 2,119,489 stories. The packer fits consecutive short stories into blocks of up to 512, splits longer stories, and masks padding targets. [Packing code](story_packing.py)

The dynamic model starts with random weights (seed 42) and fresh AdamW state. The learning rate rises to 0.0003 over 500 updates and stays there for the planned ten epochs. Each update uses 32 sequences. Adjust `--micro-batch` for available memory. The recorded run switched from microbatch 16 to fused microbatch 32 at step 79,250. Story-packed evaluation ran at every epoch end from the start and became the sole validation protocol at step 97,000. The command above uses it from step zero. Append `--resume` to continue from the latest checkpoint. The trainer selects `runs/dynamic_story10/best.pt` by epoch-end story NLL.

After the initial download, all preparation, scoring, training and generation commands run offline. `python download_assets.py --verify-only` checks the nine local source files. For a resumable direct HTTP download, use `python download_assets.py --direct`. The mirror route tested on this machine was `python download_assets.py --endpoint https://hf-mirror.com --no-proxy`.

### Generate a continuation

To try the model while training continues, download `drop-the-ffn-step-157000.pt` from the release into the repository root. This inference-only checkpoint contains the model weights captured at step 157,000. For a CPU-only setup, install `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu`, then `python -m pip install -r requirements.txt`. Fetch the two small configuration/tokenizer files and generate a story. [Download the step 157,000 release](https://github.com/jiaminres/drop-the-ffn/releases/tag/story10-step-157000)

```shell
hf download roneneldan/TinyStories-28M config.json tokenizer.json --revision 52dabea9997faf578489d619249616926e54ed18 --local-dir assets/model
python generate_story.py --checkpoint drop-the-ffn-step-157000.pt --prompt "Once upon a time," --max-new-tokens 160 --out runs/story_samples/released.json
```

For a locally trained model and an official-weight comparison after full asset preparation, use the commands below. All examples use greedy decoding and the same tokenizer. Repeat `--prompt` to generate multiple stories. The output JSON records the full prompt, continuation, generated token IDs and stopping reason.

```shell
python generate_story.py --checkpoint runs/dynamic_story10/best.pt --prompt "Once upon a time," --max-new-tokens 160 --out runs/story_samples/dynamic.json
python generate_story.py --official --prompt "Once upon a time," --max-new-tokens 160 --out runs/story_samples/official.json
```

### Historical 20M-token pilot

The curve below follows an earlier run that continued from a 20M-target pilot through two full epochs. Its NLL was **1.7319** after epoch one and **1.6584** (PPL **5.25**) after epoch two. The official checkpoint scored **1.5869** (PPL **4.89**) on that run's **131,072** held-out targets from fixed 512-token blocks. The story-packed scores at the top use a different validation set of targets. [Historical measurements](results/validation.csv)

![Historical pilot and continuation, fixed-block validation NLL against cumulative training targets](results/validation.svg)

To reproduce that run with the prepared files, run `python train_experiment.py --variant pretrained --out runs/pretrained`, then `python train_experiment.py --variant dynamic --out runs/dynamic`, then `python train_full_epochs.py --micro-batch 16 --pause-after-epoch 2`. The last command loads the pilot's weights and AdamW state. To regenerate its curve from the logs, install Matplotlib and run `python results/export_validation.py --runs runs`.

## Data, attribution and license

The project code is licensed under [Apache-2.0](LICENSE). This experiment uses Ronen Eldan and Yuanzhi Li's TinyStories data and the official GPT-Neo reference checkpoint. The external data and reference weights are obtained from their upstream repositories. [TinyStories paper](https://arxiv.org/abs/2305.07759) · [Training data](https://huggingface.co/datasets/roneneldan/TinyStories) · [Official 28M checkpoint](https://huggingface.co/roneneldan/TinyStories-28M)
