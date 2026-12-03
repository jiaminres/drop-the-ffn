# Drop the static FFN · A Column Attention Transformer with a dynamic matrix for every token

**Each token builds eight channel-mixing matrices from its own activations.** A standard FFN learns fixed up- and down-projection matrices and applies them at every position. Here, learned projections generate a new set of mixing coefficients at each position. The model keeps GPT-Neo's token attention and replaces the FFN in all eight layers.

[简体中文](README.zh-CN.md) · [Small model and official reference weights](https://github.com/jiaminres/drop-the-ffn/releases/tag/tinystories-pair-step-239250) · [Generated stories](results/story_samples.md) · [PyTorch module](channel_mixer.py)

## Column attention takes O(n) work in sequence length

**Doubling the sequence length doubles the work of the column-attention layer.** More tokens add more independent channel matrices of the same size. The number of channels per token, their group size and their projection widths stay fixed as the sequence grows.

Let `n` be the sequence length, `g` the number of channel groups, `c` the channels per group and `r` the query/key width. At each layer, computing the channel scores `Q @ K.T` takes **`n × g × c² × r` multiply–accumulates (MACs)**. The 54-wide experiment uses `n × 8 × 64 × 64 × 54 = 1,769,472n` MACs. Each token produces **32,768 pre-softmax scores**, from 512 output channels × 64 input channels per output. Softmax turns these scores into mixing coefficients.

One full token-attention head of the same query/key width forms `n²r` score MACs with a square score matrix. Against that head, all eight channel groups together cost a fraction `32,768/n`. If the causal kernel computes only the lower triangle including the diagonal, the fraction becomes `65,536/(n+1)`. For `h` equal-width token heads, divide either fraction by `h`.

| Hypothetical length | Channel scores / one square token head | Channel scores / one triangular causal head |
| ---: | ---: | ---: |
| 100,000 | 32.77% | 65.54% |
| 500,000 | 6.55% | 13.11% |
| 1,000,000 | 3.28% | 6.55% |

These ratios cover score formation alone. The projections, softmax and value reduction add work. A conventional FFN also scales linearly in `n` at fixed width. The backbone still alternates global causal token attention with locally masked token attention. All training here used contexts of up to **512 tokens**. The long lengths in the table are arithmetic examples.

### More channel interactions per learned weight

**At a fixed hidden width and query/key dimension, doubling both sides of the channel score table doubles the Q/K/V weights and creates four times as many scores per token.** A dense projection from `a` inputs to `b` outputs stores `a × b` weights, so doubling both dimensions quadruples its weights. In column attention, one projection produces a query for each output and another produces a key for each candidate value. Their dot products generate the entire table from the current token. All scores in a row share the same query, and all scores in a column share the same key.

The baseline for this width experiment is the **shared-K/V model**. Each of eight groups reads its own 64 inputs through the same Q projection. K and V each read the full 512-channel token once and are shared across the groups. Let `a` be the number of queries per group, `b` the number of shared key/value pairs, and `r = 54` the length of each query and key. The three bias-free projections store `64ar + 512br + 512b` weights. Every token produces `8ab` scores at a cost of `8abr` multiply–accumulates (MACs) for scoring, plus `8ab` for the weighted sums of values.

In the first proposed run, `a = b = 128`. Each group projects `64 → 128 × 54` for Q. The token projects `512 → 128 × 54` for K and `512 → 128` for V. Each of the 1,024 group outputs can mix all 128 projected scalar values. A learned output projection `W_O` then maps `1,024 → 512` back to the residual stream. The 64-slot baseline concatenates directly to 512.

| Queries and keys per group¹ | Q/K/V weights per layer | Additional W_O weights | Scores per token and layer | Forward matrix MACs per token and layer | Whole-model parameters |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 · current | 2,023,424 | 0 | 32,768 (1×) | 5,373,952 | 51,377,664 |
| 128 · proposed | 4,046,848 | 524,288 | 131,072 (4×) | 14,876,672 | 71,759,360 |
| 192 · proposed | 6,070,272 | 786,432 | 294,912 (9×) | 27,721,728 | 90,043,904 |
| 256 · proposed | 8,093,696 | 1,048,576 | 524,288 (16×) | 44,171,264 | 108,328,448 |

¹ Each group sees the same keys and values. MACs cover the mixer's Q/K/V projections, scores, value mixing and any output projection. They exclude elementwise operations such as softmax. At 128 slots the complete mixer grows **2.26× in weights and 2.77× in forward MACs**. The projections and the score table grow at different rates. The current eight mixers together store 16,187,392 weights.

**When can a column mixer require fewer MACs than a fourfold FFN?** Consider widening the residual stream `d` by adding 64-channel groups, keeping 64 slots, `r = 54` and direct concatenation. With one shared Q projection and one global K/V set, the mixer stores `64²r + d × 64 × (r+1)` weights and uses `d × 64 × (3r+2)` matrix MACs per token. Both grow linearly in `d`. The two-matrix `d → 4d → d` FFN uses `8d²` weights and MACs. At `d = 512` the mixer needs 5.37M MACs against the FFN's 2.10M. At `d = 2,048` the same design needs 21.50M against 33.55M. This crossover assumes fixed group width as the backbone grows. The table above holds the backbone fixed and widens the score table inside each group.

**Planned comparison after the current run.** Test 128 slots first, then 192 and 256. At 128 slots, a two-matrix `512 → 4,464 → 512` FFN matches the mixer's 4,571,136 matrix weights exactly. Compare held-out story NLL and accuracy on paired causal prompts at equal training tokens and again at equal training compute. Use the same data order, context and optimizer settings, and record throughput and peak memory. These measurements can show whether a larger score table buys better predictions per parameter or per unit of compute. The quadratic scaling derived here applies to the number of scores. How story understanding scales remains an experimental question.

## Two TinyStories experiments

| Per-layer replacement | Small model · `dynamic` | Shared-key model · `dynamic_global54` | Official TinyStories-28M |
| --- | ---: | ---: | ---: |
| Source of each group's Q | Its 64 channels | Its 64 channels | — |
| Source of K | Its 64 channels | All 512 channels of the same token, shared by 8 groups | — |
| Query/key width | 32 | 54 | — |
| FFN or replacement matrix weights | 262,144 | 1,990,656 | 2,097,152 |
| Total model parameters, including embeddings | 37,287,424 | 51,115,520 | 51,987,968 |

The small model is **paused at step 239,250**, after 3,085,709,821 training targets: six full epochs and 65.26% of the seventh. Its replacement uses one eighth of the original FFN's matrix weights. The second experiment trains from scratch with a replacement that uses 94.92% of the FFN matrix budget. The release includes the paused small model and the official reference. Shared-key model weights are deferred.

| Checkpoint | Small model NLL / PPL | Shared-key model NLL / PPL |
| --- | ---: | ---: |
| Epoch 1 · step 35,963 | 1.6888 / 5.4131 | **1.6185 / 5.0453** |
| Epoch 6 · step 215,778 | 1.5579 / 4.7488 | — |
| **Released step 239,250** · within epoch 7 | **1.5480 / 4.7022** | — |
| Epoch 7 complete | — | — |

At the first matched epoch (463,833,311 training targets), the shared-key model's loss was **0.0704 nats/token lower** than the small model's. The two variants differ in key inputs, Q/K width and parameter budget.

The published TinyStories-28M reference scored **1.5232 NLL / 4.5869 PPL**. All reported scores above use the same 262,143 next-token targets from 1,401 held-out stories, packed to a maximum length of 512, with BF16 eager evaluation and microbatch 4. Lower values are better. Dashes mark measurements pending at this snapshot. The official checkpoint has a different training history. [Small model epochs](results/story_epochs.csv) · [Shared-key epochs](results/global54_story_epochs.csv) · [Small model interim validation](results/story_validation_steps.csv) · [Channel ablation](results/channel_ablation.json)

## From token rows to channel columns

Think of a hidden state as a table with one row per token and one column per channel. **Row attention** mixes values across visible token positions. **Column attention** mixes values across channels within the same token. The FFN and column mixer both act at each position. The FFN can combine nonlinear features with signed coefficients. In the two configurations below, each mixer output is a weighted average of the group's 64 original scalar values. The shared-K/V width experiment above uses scalar values projected from the whole token.

For one token, split the hidden vector `x` into eight groups `x_j` of 64 channels. In the small model, each group passes through two shared projections, `64 → 64 × 32`, to produce its own Q and K. In the shared-key model, each group's Q projection is `64 → 64 × 54`. A separate `512 → 64 × 54` projection produces one K from the full token. Every group compares its own Q against that same K. Values remain local in both configurations.

For each group compute `A_j = softmax(Q_j @ K.T / sqrt(r), dim=-1)` and `y_j = A_j @ x_j`, then concatenate the eight outputs. Each layer learns its own projections. Their parameters persist in the checkpoint, while the mixing matrices are computed anew for each token.

```python
import torch
from channel_mixer import ChannelMixer

hidden = torch.randn(2, 32, 512)
small = ChannelMixer()
shared_key = ChannelMixer(global_keys=True)
print(small(hidden).shape, shared_key(hidden).shape)  # both [2, 32, 512]
```

**Matrix compute per layer and token.** Including Q/K projections, scoring and the value reduction gives 3,178,496 MACs for the small mixer and 5,341,184 for the shared-key mixer. The original `512 → 2048 → 512` FFN uses 2,097,152. These counts omit elementwise operations such as softmax and the FFN activation.

For the small model at step 138,250, we evaluated three interventions on the same checkpoint using all 262,143 held-out targets and microbatch 1. The learned input-dependent mixer scored **1.5790 NLL**. Replacing it with per-group mean matrices estimated from 128 training blocks raised NLL to **8.2931**. Zeroing all eight mixer outputs raised it to **7.1277**. These interventions measure how the trained weights respond to an inference-time change. [Ablation results](results/channel_ablation.json) · [Evaluation script](evaluate_channel_ablation.py)

## How much of a dense Row Attention Transformer belongs to the FFN?

Let `d` be both the hidden width and the total query projection width. Consider a dense decoder with a SwiGLU FFN of intermediate width `4d` and grouped-query attention (GQA). Assume equal per-head dimensions for Q, K and V, with **eight query heads sharing one key head and one value head** (for example, 32 query heads and 4 KV heads). [GQA paper](https://aclanthology.org/2023.emnlp-main.298/)

| Main matrices in one layer | Weight shapes | Parameters |
| --- | --- | ---: |
| FFN up, gate and down projections | Two `d × 4d`, one `4d × d` | `12d²` |
| Row attention Q and O projections | Two `d × d` | `2d²` |
| Row attention K and V projections | Two `d × (d/8)` | `0.25d²` |
| **Total per layer** | | **`14.25d²`** |

The FFN therefore accounts for **84.21% of the main matrix weights in a layer** (`12 / 14.25 = 16/19`). If a configuration specifies only “8 KV groups,” the sharing ratio also depends on the number of query heads.

The **whole-model share** depends on depth and vocabulary size. For 32 layers, `d = 4,096` and a vocabulary of 131,072, the FFNs contain 6.442B weights, row attention contains 1.208B, and each vocabulary matrix adds 0.537B. The FFN accounts for **78.69%** of the model's main weights with tied input and output embeddings, or **73.85%** with separate input and output weights. This example omits biases, normalization and other learned tables. The TinyStories reference uses a two-matrix FFN and ordinary multi-head attention.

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

The mixer can fuse channel scoring, softmax and the scalar-value reduction. On supported NVIDIA GPUs with Triton and BF16, forward programs each own a 64-channel group. In the 54-wide version, one backward program accumulates key gradients from eight groups in FP32. It keeps scores on chip, saves one FP32 normalization value per row and reconstructs probabilities in backward. Both learned projection matrices and their checkpoint keys are shared with the eager implementation. This fixed-size specialization was informed by [FlashAttention](https://arxiv.org/abs/2205.14135).

For the small model on one RTX 5090, replacing eager with Triton at 16 sequences of 512 tokens reduced a single mixer's incremental allocated peak from 3,088.5 to 552.5 MiB during forward and from 4,648.5 to 1,080.5 MiB during backward. An eight-layer training update with AdamW measured 25.17 → 13.36 GiB at microbatch 16, or 25.91 GiB at fused microbatch 32. Both configurations used 32 sequences per optimizer update. [Benchmark measurements](results/operator_benchmarks.json) · [Full-update benchmark](benchmark_story_step.py)

Set `CHANNEL_MIXER_BACKEND` to `triton` to require the specialized kernel, `eager` for the original formula, or `sdpa` for the small model’s native cuDNN alternative that zero-pads scalar values to width 8. The default `auto` uses Triton for supported BF16 CUDA inputs and the eager path otherwise. The Triton backward supports first derivatives. We tested with PyTorch 2.11.0+cu130 and triton-windows 3.7.0.post26. Run `python benchmark_channel_mixer.py --batch 16` on an idle CUDA device to compare numerical results and memory peaks. The full-epoch trainer scores validation with the eager implementation for continuity across runs.

### Generate from the released pair

Download `drop-the-ffn-small-step-239250.pt` and `TinyStories-28M-official.zip` into the repository root. The first is the small model's inference-only weights. The archive contains seven original files from `roneneldan/TinyStories-28M`, including its weights and tokenizer, with a provenance record. In a Python 3.12 environment, run both models on CPU with the same prompt. [Download both weights](https://github.com/jiaminres/drop-the-ffn/releases/tag/tinystories-pair-step-239250)

```shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m zipfile -e TinyStories-28M-official.zip assets/model
python generate_story.py --checkpoint drop-the-ffn-small-step-239250.pt --prompt "Once upon a time," --max-new-tokens 160 --out runs/story_samples/small.json
python generate_story.py --official --prompt "Once upon a time," --max-new-tokens 160 --out runs/story_samples/official.json
```

Repeat `--prompt` for multiple stories. Each JSON contains the full prompt, continuation, generated token IDs and stopping reason. To generate from your own shared-key checkpoint, pass its local `checkpoint.pt` or `best.pt` to `--checkpoint`; the loader reads the variant from the file.

### Train either configuration from scratch

The experiments use a BF16-capable NVIDIA GPU and Python 3.12. From a virtual environment in the repository root, install the CUDA build used here and prepare the corpus and baseline. On Windows, optionally install `python -m pip install triton-windows==3.7.0.post26` after PyTorch to enable the fused kernels.

```shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python download_assets.py
python prepare_data.py
python prepare_data.py --train-tokens 0 --output-dir assets/processed_full
python story_validation.py --official --device cuda --micro-batch 4 --out runs/story_reference/official.json
```

Choose the command for the desired experiment. The shared-key command pauses after seven complete epochs of a ten-epoch configuration. Append `--resume` to restart from the latest training checkpoint. Omit `--pause-after-epoch 7` to continue beyond the seventh epoch.

```shell
python train_full_epochs.py --variant dynamic --story-from-scratch --story-only-validation --max-epochs 10 --micro-batch 16 --out runs/dynamic_story10
python train_full_epochs.py --variant dynamic_global54 --story-from-scratch --story-only-validation --max-epochs 10 --pause-after-epoch 7 --micro-batch 32 --out runs/dynamic_global54_story10
```

The trainers read `assets/processed_full/train.bin`, `assets/processed/valid.bin`, the official score in `runs/story_reference/official.json`, and the local model configuration. Each epoch covers all **463,833,311 next-token targets** from 2,119,489 stories. Short stories are packed together and long stories are split at a maximum of 512 tokens. Padding labels are ignored. [Packing code](story_packing.py)

Both runs start with random weights (seed 42) and fresh AdamW state. The learning rate rises to 0.0003 over 500 updates and stays there. Each optimizer update uses 32 sequences. The small run switched from microbatch 16 to fused microbatch 32 at step 79,250. Its epoch-end story scores date from epoch one; step 97,000 introduced story-only interim validation. The commands above start with story-only validation. The trainer saves the lowest epoch-end NLL to `best.pt` and resumable state to `checkpoint.pt` in each run directory.

After downloading sources, preparation, scoring, training and generation run offline. `python download_assets.py --verify-only` checks the nine local source files. `python download_assets.py --direct` enables resumable HTTP transfers; `python download_assets.py --endpoint https://hf-mirror.com --no-proxy` selects the tested mirror route.

### Historical 20M-token pilot

The curve below follows an earlier run that continued from a 20M-target pilot through two full epochs. Its NLL was **1.7319** after epoch one and **1.6584** (PPL **5.25**) after epoch two. The official checkpoint scored **1.5869** (PPL **4.89**) on that run's **131,072** held-out targets from fixed 512-token blocks. The story-packed scores at the top use a different validation set of targets. [Historical measurements](results/validation.csv)

![Historical pilot and continuation, fixed-block validation NLL against cumulative training targets](results/validation.svg)

To reproduce that run with the prepared files, run `python train_experiment.py --variant pretrained --out runs/pretrained`, then `python train_experiment.py --variant dynamic --out runs/dynamic`, then `python train_full_epochs.py --micro-batch 16 --pause-after-epoch 2`. The last command loads the pilot's weights and AdamW state. To regenerate its curve from the logs, install Matplotlib and run `python results/export_validation.py --runs runs`.

## Data, attribution and license

The project code is licensed under [Apache-2.0](LICENSE). This experiment uses Ronen Eldan and Yuanzhi Li's TinyStories data and the official GPT-Neo reference checkpoint. The training data comes from the upstream dataset. The paired release redistributes the original reference model files with their provenance. [TinyStories paper](https://arxiv.org/abs/2305.07759) · [Training data](https://huggingface.co/datasets/roneneldan/TinyStories) · [Official 28M checkpoint](https://huggingface.co/roneneldan/TinyStories-28M)
