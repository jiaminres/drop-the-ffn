# Drop the FFN · A Column Attention Transformer for TinyStories

[简体中文](README.zh-CN.md) · [Checkpoint and checksum](https://github.com/jiaminres/drop-the-ffn/releases/tag/column-attention-256-step-62500) · [Evaluation results (JSON)](results/comparison.json) · [CPU quick start](#try-the-checkpoint)

This 107M-parameter causal language model replaces the feed-forward network in each of its eight Transformer blocks with **column attention**. After attention over token positions, each token uses its own activations to generate eight 256 × 256 matrices that mix channels.

**The long-term goal is to run capable models locally on devices with limited memory.** We are testing whether extra computation on the device can buy a smaller set of resident weights, bringing more inference workloads within reach of consumer GPUs and onboard computers in robots.

## TinyStories validation

**Interim checkpoint at step 62,500 of an ongoing 20-epoch run.** The model had seen 819,174,849 next-token targets (about 1.77 epochs). The comparison uses the original authors’ closest publicly released base model by total parameter count, `TinyStories-2Layers-33M`. Counts include embeddings and count tied weights once. [Official checkpoint and revision](https://huggingface.co/roneneldan/TinyStories-2Layers-33M/tree/f9cb5b1e9f9664843c179b9f7115d610c6df1be0)

| Model | Total parameters | Validation NLL ↓ | Perplexity ↓ |
| --- | ---: | ---: | ---: |
| **Column Attention · 256 slots** | **107,279,872** | **1.41145** | **4.10189** |
| Official TinyStories-2Layers-33M | 78,748,672 | 1.56327 | 4.77440 |

Both scores use **the same 215,176 held-out targets**, 512-token blocks, microbatch 4, eager attention and BF16 autocast. Both checkpoints were evaluated on the same RTX 5090 using the standalone scorer, including a fresh pass over the exported step-62,500 weights. The column-attention checkpoint has 36.2% more parameters. Depth, positional encoding and training histories also differ. This comparison measures next-token prediction on the selected stories.

### What was scored

- **Data.** The training stream contains 2,119,489 complete stories. Validation uses the first 1,401 complete stories of the pinned original TinyStories validation file, encoded with the same 50,257-token vocabulary and an end-of-story token. [Dataset revision](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64)
- **Overlap.** Exactly 262 validation stories also appear in the training stream as identical token sequences. Their targets are masked at scoring time, preserving the packed inputs and context for both models. The remaining 1,139 stories contribute the 215,176 scored targets. Short stories share blocks and long stories can span blocks. [Story packing](story_packing.py) · [Evaluation code](story_validation.py)
- **Metrics.** NLL is the sum of negative log probabilities of the scored next tokens divided by their count, in natural logarithms. Perplexity is `exp(NLL)`. The JSON record includes weight, tokenizer, data and mask hashes. The CSV contains the run's GPU validation events through step 62,000 and a separate release evaluation at 62,500. [Comparison record](results/comparison.json) · [Validation history (CSV)](results/validation-history.csv) · [Earlier CPU comparisons, including the four-layer baseline](https://huggingface.co/datasets/roneneldan/TinyStories/discussions/28)

## Why weight storage and bandwidth matter

A GPU can have enough arithmetic throughput to generate the next token while lacking the VRAM to hold the weights, KV cache and workspace together. For a model with large dense FFNs, one option is to keep some weights in system RAM and transfer them to the GPU layer by layer. When the transfer takes longer than the compute available to overlap it, generation stalls and per-token latency rises. Buying higher-memory hardware raises deployment cost. Both trade-offs matter for a robot that must respond on time using its onboard computer. [FlexGen study of single-GPU offloading](https://arxiv.org/abs/2303.06865)

Column attention offers a specific trade-off. Let `m` be both the number of queries per group and the number of shared keys. Keep the residual width at 512, the group count at 8 and the Q/K dimension at 54, and include the output projection. The four projections in one mixer have **`35,712 × m` learned weights**, while QK scoring takes **`8 × 54 × m²` multiply–accumulates per token**. Along this scaling path, scoring arithmetic grows quadratically with the number of mixer projection parameters. Doubling the slots doubles the projection parameters and gives each token four times as many channel scores. At the current `m = 256`, each layer generates 524,288 scores per token in on-chip tiles. [Mixer projections](channel_mixer.py) · [Tiled scoring kernel](channel_attention_triton.py)

If this compute-intensive design can reach the same quality with fewer trainable parameters, it could reduce resident weight storage and weight transfers during inference, making local deployment practical on more devices. Training presents a related opportunity. In data-parallel training with the same worker count, gradient precision and synchronization frequency, the gradient payload scales with the trainable parameter count. More local computation per learned weight could ease network bandwidth demands and make distributed training across consumer GPUs more practical. Peak memory, per-token latency and bytes communicated per update at matched quality are the measurements that would test these deployment hypotheses. [PyTorch on distributed gradient synchronization](https://docs.pytorch.org/docs/stable/notes/ddp.html)

## How one token mixes its channels

The residual width is 512. All eight layers use global causal row attention with 16 heads and RoPE over each 32-dimensional row query and key. Column attention then operates inside one token:

1. Split its 512 activations into eight groups of 64. Each group uses the same learned Q projection to produce 256 queries of width 54.
2. Project the full token once to 256 keys of width 54 and 256 scalar values. All eight groups share these keys and values.
3. In each group compute `A = softmax(Q @ K.T / sqrt(54), dim=-1)` and `y = A @ v`. Concatenate the eight outputs and project 2,048 channels back to 512 for the residual addition.

The Q/K/V/output projections are learned weights. The mixing coefficients in `A` are generated anew at each position. At fixed channel width, column scoring costs **O(n)** in sequence length and uses `n × 8 × 256² × 54` multiply–accumulates per layer. Global row attention still has quadratic score computation in `n`. The BF16 Triton training kernel tiles channel scores on chip and recomputes Q during backward. [Column mixer](channel_mixer.py) · [Triton kernel](channel_attention_triton.py) · [Rotary row attention](rotary_row_attention.py)

Starting with update 58,061, all eight row-attention layers in packed BF16 GPU training use PyTorch fused SDPA with online softmax. They apply RoPE, keep GPT-Neo's unscaled causal logits (`scale=1.0`), and recompute score tiles during backward. This avoids storing a full sequence-by-sequence probability matrix per head. The fixed validation protocol still uses eager attention in both axes. Run `python verify_wide_model.py --cuda-row` to compare outputs, gradients, runtime and peak memory on your GPU. [Row-attention verification](verify_wide_model.py)

## Try the checkpoint

Clone the repository and run the commands below from its root using Python 3.12. The clone includes the [model configuration](assets/model/config.json) and [tokenizer](assets/model/tokenizer.json) used by the checkpoint. Download **column-attention-256-step-62500.pt** from GitHub Releases into the same directory as this README. Once the dependencies and weights are installed, generation runs offline. [Download weights](https://github.com/jiaminres/drop-the-ffn/releases/download/column-attention-256-step-62500/column-attention-256-step-62500.pt) · [File origins](THIRD_PARTY_NOTICES.md)

```shell
python -m pip install -r requirements.txt
python generate_story.py --checkpoint column-attention-256-step-62500.pt --device cpu --prompt "One day, a little bird found a red ribbon." --max-new-tokens 256 --out runs/story.json
python -c "import json; print(json.load(open('runs/story.json', encoding='utf-8'))['stories'][0]['full_text'])"
```

The published checkpoint ended this greedy CPU continuation by emitting the end-of-story token. The record includes the full prompt, output and decoding settings. [Recorded example](results/generation-example.json)

Earlier weights are available for comparison. [Step 53,500](https://github.com/jiaminres/drop-the-ffn/releases/tag/column-attention-256-step-53500) · [Step 59,000](https://github.com/jiaminres/drop-the-ffn/releases/tag/column-attention-256-step-59000)

In PowerShell, `Get-FileHash column-attention-256-step-62500.pt -Algorithm SHA256` prints the download's SHA-256. On Linux, use `sha256sum column-attention-256-step-62500.pt`. Compare it with the published digest. [SHA256SUMS.txt](https://github.com/jiaminres/drop-the-ffn/releases/download/column-attention-256-step-62500/SHA256SUMS.txt)

## Reproduce both validation scores

Download the pinned corpus and official baseline, encode the data, then score both models on a BF16-capable CUDA GPU. The table reports measurements on an RTX 5090. Both commands also support `--device cpu` for a CPU comparison.

```shell
python download_assets.py
python prepare_data.py
python story_validation.py --official --device cuda --precision bf16 --threads 8 --micro-batch 4 --out runs/official-score.json
python story_validation.py --checkpoint column-attention-256-step-62500.pt --device cuda --precision bf16 --threads 8 --micro-batch 4 --out runs/column-score.json
```

When loading the pinned official checkpoint, Transformers may report `attention.bias` and `attention.masked_bias` as unexpected buffers. We verified that its rebuilt causal masks match the saved masks and that all learned weights loaded.

## Train from scratch

The reported run uses an RTX 5090 with CUDA BF16, Triton column attention, CPU AdamW with FP32 master weights and moments, and seed 42. The learning rate warms to 0.0003 over 500 updates and then stays constant. Through update 58,444 the effective batch was 32 packed sequences. The microbatch was 8 for the first 250 updates and 32 for the rest of that period. Starting at update 58,445, one forward/backward pass processes 40 sequences per update. After preparing the data above, the example below starts a fresh run at 40/40. After an ordinary interruption, resume from a full local training checkpoint with `python train_full_epochs.py --resume` in the same run directory to inherit its saved batch sizes. If you paused the run on the dashboard, click **继续训练 (Resume)** there to clear the pause request and reload the checkpoint. The release download supports inference and evaluation. Training resumption also requires the optimizer state and data cursor saved by the trainer. [Trainer](train_full_epochs.py)

```shell
python train_full_epochs.py --cpu-optimizer --max-epochs 20 --micro-batch 40 --batch-sequences 40
```

With 512-token blocks, online row attention and CPU AdamW on our RTX 5090, PyTorch recorded a per-step peak of 16.64 GiB at microbatch 32 (step 58,440) and 20.74 GiB at microbatch 40 (step 58,450). These are tensor allocations measured by `torch.cuda.max_memory_allocated()`. The CUDA context and PyTorch's allocator cache also occupy board memory.

Use the following command to export inference weights from a full local training checkpoint.

```shell
python export_checkpoint.py --checkpoint runs/dynamic_global54_sharedv_256_rope_story20/checkpoint.pt --out column-attention-local.pt
```

GPU training was tested with PyTorch 2.11.0+cu130 and triton-windows 3.7.0.post26. For that environment, install the CUDA wheel from `https://download.pytorch.org/whl/cu130` and install `triton-windows==3.7.0.post26`. For model checks use `python verify_wide_model.py` (CPU) or `python verify_wide_model.py --cuda-mixer` (CUDA). Use `python live_loss.py` to view training on port 8765.

For pause and resume controls on the same Wi-Fi, start the dashboard with `--trainer-python <path-to-training-python>` and open `http://<computer-LAN-IP>:8765/` on your phone. Anyone who can reach that address can control training. A pause saves the model, optimizer and RNG state at a safe training boundary and exits the training process. Once the dashboard confirms the pause, the GPU is available for other work. Resume reloads the same checkpoint.

Project code is licensed under [Apache-2.0](LICENSE). TinyStories was created by Ronen Eldan and Yuanzhi Li. [TinyStories paper](https://arxiv.org/abs/2305.07759) · [Upstream dataset](https://huggingface.co/datasets/roneneldan/TinyStories)
