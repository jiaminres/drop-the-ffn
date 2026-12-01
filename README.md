# Drop the FFN · Transformers with Activation-Generated Channel Mixing

**A Transformer that builds a channel-mixing matrix for each token from its own activations.**

[简体中文](README.zh-CN.md) · [PyTorch module](channel_mixer.py) · [Validation measurements](results/validation.csv)

**Self-attention lets a token use its activations to decide which tokens to read. Can a channel use the same scoring idea to decide which channels to read and take over the FFN's job?** Drop the FFN tests that question on TinyStories.

## From token rows to channel columns

Picture the hidden state as a table with one row per token and one column per hidden channel.

| Operation | What gets mixed | Where the forward-pass weights come from |
| --- | --- | --- |
| Transformer self-attention | Each token row reads from visible token rows, including itself. | Each head projects the activations into Q and K and scores visible tokens by dot product. For each query, softmax over key positions gives the weights used to mix V. |
| Standard FFN | Each token row combines channel features. | Tokens share the learned up- and down-projection matrices. The intermediate nonlinear activations depend on the input, so the same matrices can respond differently to different tokens. |
| Our channel mixer | Within one token, each output channel reads from the 64 input channels in its group. | That group's activations generate channel queries and keys. For each output channel, softmax over input channels turns their pairwise scores into mixing weights for this pass. |

**Activation-generated weights** are the mixing coefficients computed on each forward pass. The learned projections that generate them are the parameters stored in the checkpoint. Both the mixer and the FFN transform channels at each token position. Their function classes differ: each mixer output is a weighted average within its group, while an FFN's down-projection can combine nonlinear features with signed coefficients. The experiment measures how much predictive quality survives this substitution.

**8× fewer matrix weights in the replacement module · 28.3% fewer parameters in the entire model.** After a 20M-token pilot and one complete pass over the training corpus, the dynamic model reached **5.65 perplexity**. The published TinyStories-28M checkpoint scored **4.89** on the same held-out tokens. The reference checkpoint has a different training history.

![Validation loss as more training tokens are processed, with the official checkpoint as a reference](results/validation.svg)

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
| Validation NLL after the 20M-token pilot | — | 3.2557 |
| Validation NLL after pilot + 1 full epoch | — | **1.7319** |
| Validation NLL of the published checkpoint | **1.5869** | — |

The original FFN uses `512 → 2048 → 512`. The replacement has two `64 × 2048` projections per layer. Its smaller parameter count comes with a compute cost: per token and layer, the major matrix products require about **3.18M multiply-accumulates** for this implementation versus **2.10M** for the original FFN, before softmax and other elementwise operations. Training also retains channel-mixing activations for backpropagation. The experiment measures a parameter–quality trade-off. Effects on large dense models and MoE experts remain open research questions.

## Reproduce the experiment

Use Python 3.12 and a BF16-capable NVIDIA GPU for the reported training path. We ran on one RTX 5090 with PyTorch 2.11.0+cu130. In a fresh virtual environment, install the GPU build of PyTorch compatible with your driver. The commands below use the CUDA 13.0 build from the experiment:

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

The downloader fetches pinned revisions of the original corpus, tokenizer and baseline weights. The first training run starts from random initialization and processes 20M prediction targets. Full-corpus training continues from that pilot's model **and AdamW optimizer state**. Each full epoch visits all **463,833,311 next-token targets** once. Stories are separated by EOS and packed into 512-token blocks that can cross story boundaries. The final short block is included in full-corpus training.

Both models are scored on the same fixed **131,072 validation tokens**, using the same ordering and evaluation microbatch. The effective training batch is 32 sequences. Reduce `--micro-batch` if GPU memory is limited. Full training compares epoch-end loss with the official target, keeps the best epoch in `runs/dynamic_full/best.pt`, and saves a resumable checkpoint in `runs/dynamic_full/checkpoint.pt`. Restart a full run with `python train_full_epochs.py --micro-batch 16 --resume`. The default stopping rule is reaching the reference NLL, three epochs without a cumulative improvement of 0.002 NLL, or 20 full epochs.

If the Hub client stalls during setup, `python download_assets.py --direct` uses resumable HTTP ranges. Run `python download_assets.py --verify-only` to verify local files offline.

The figure and measurements are a snapshot of completed epochs. To rebuild them from your logs, install Matplotlib and run `python results/export_validation.py --runs runs`.

## Data, attribution and license

The project code is licensed under [Apache-2.0](LICENSE). This experiment uses Ronen Eldan and Yuanzhi Li's TinyStories data and the official GPT-Neo reference checkpoint. The external data and reference weights are obtained from their upstream repositories. [TinyStories paper](https://arxiv.org/abs/2305.07759) · [Training data](https://huggingface.co/datasets/roneneldan/TinyStories) · [Official 28M checkpoint](https://huggingface.co/roneneldan/TinyStories-28M)
