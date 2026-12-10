# Drop the FFN · A Column Attention Transformer for TinyStories

[简体中文](README.zh-CN.md) · [Try it on CPU](#try-the-checkpoint) · [Validation results](#tinystories-validation) · [Author reflections](#author-reflections)

This 107M-parameter language model replaces the static feed-forward network (FFN) in all eight Transformer blocks with **column attention**. Ordinary causal attention lets each token look back at earlier tokens. Column attention lets that token use its own activations to decide how to mix its 512 channels.

## Why this project exists

We want capable language models to run directly on personal computers and robots, with less reliance on cloud inference. A consumer GPU can have enough compute to run a model and still run out of memory for its weights. Moving weights from system RAM slows generation, and buying a GPU with more memory raises the cost of running a model locally.

**If each token computes its own channel-mixing weights, can the model do more work per token and reach the same prediction quality with fewer parameters?** We start with TinyStories and measure how well the model predicts the next token in a story after replacing every FFN. If the design reaches comparable quality with fewer parameters, consumer GPUs training together would also have fewer gradient bytes to exchange over the network per update.

## Try the checkpoint

Use Python 3.12. Clone this repository, then download **column-attention-256-step-121106.pt** into the directory containing this README. The repository includes the model configuration and tokenizer. Once the weights and Python packages are in place, you can generate a story offline on CPU. [Download weights](https://github.com/jiaminres/drop-the-ffn/releases/download/column-attention-256-step-121106/column-attention-256-step-121106.pt) · [Checksum](https://github.com/jiaminres/drop-the-ffn/releases/download/column-attention-256-step-121106/SHA256SUMS.txt)

Run these commands from the repository root.

```shell
# Install the Python packages once in this environment.
python -m pip install -r requirements.txt

# Continue the quoted opening on CPU and save the result to runs/story.json.
python generate_story.py --checkpoint column-attention-256-step-121106.pt --prompt "One day, a little bird found a red ribbon." --max-new-tokens 256 --out runs/story.json
```

Open `runs/story.json` and look for `full_text` to read the whole story. Change the text in quotes to try your own opening. The model can write up to 256 new tokens and stop earlier if it reaches the end of the story. [Read the sample output](results/generation-example.json)

## TinyStories validation

The released checkpoint is from step 121,106, after 3.80 epochs on TinyStories. The table compares it with the official model closest in total parameter count. Both were evaluated on the same RTX 5090. Lower scores are better. [Official checkpoint](https://huggingface.co/roneneldan/TinyStories-2Layers-33M/tree/f9cb5b1e9f9664843c179b9f7115d610c6df1be0)

| Model | Total parameters | Validation loss (NLL) | Perplexity |
| --- | ---: | ---: | ---: |
| **Column Attention · 256 slots** | **107,279,872** | **1.37290** | **3.94677** |
| Official TinyStories-2Layers-33M | 78,748,672 | 1.56327 | 4.77440 |

Of the first 1,401 complete validation stories, 262 had the exact same token sequence as a training story. Both models saw the same inputs. Only the other 1,139 stories counted toward the score, giving 215,176 next-token targets. NLL is the average negative log probability of those tokens, and perplexity is `exp(NLL)`. Our model has 36.2% more parameters, and the models also differ in depth, positional encoding and training history. A comparison at equal size and training budget would help isolate the effect of replacing the FFN. [Full results](results/comparison.json) · [Validation history](results/validation-history.csv)

Between steps 115,000 and 121,000, validation NLL ranged from 1.371 to 1.376. To see how the two models write, open the release page. It includes ten held-out story openings, the full greedy continuations from both models and Chinese translations. [Read the ten comparisons](https://github.com/jiaminres/drop-the-ffn/releases/tag/column-attention-256-step-121106)

### Reproduce the scores

Use the weights and Python environment from the quick start. The published scores used a BF16-capable NVIDIA GPU and the CUDA build of PyTorch.

```shell
# Install the CUDA 13.0 build used for the published measurements.
python -m pip install torch==2.11.0+cu130 --index-url https://download.pytorch.org/whl/cu130
```

```shell
# Download the original stories and the official model used for comparison.
python download_assets.py

# Convert the stories to token IDs and save the training and validation data locally.
python prepare_data.py

# Score the official model and save its loss and perplexity.
python story_validation.py --official --device cuda --threads 8 --out runs/official-score.json

# Score the column-attention checkpoint on the same stories and save its results.
python story_validation.py --checkpoint column-attention-256-step-121106.pt --device cuda --threads 8 --out runs/column-score.json
```

The scorer defaults to BF16 mixed precision and processes four blocks of up to 512 tokens at a time. To evaluate on CPU, use `--device cpu` in both scoring commands. In either output file, `story_val_nll` is the loss and `story_val_ppl` is the perplexity. [Scoring code](story_validation.py)

## How column attention works

Each token splits its 512 channels into eight groups. Each group produces 256 queries. The full token supplies 256 shared keys and 256 scalar values. Each group computes `softmax(QKᵀ / √54)` and uses those weights to mix the values. The eight outputs are concatenated and projected back to 512 channels. [Column attention](channel_mixer.py)

With `m` slots per group and the other dimensions fixed, the four projections have `35,712 × m` learned weights per layer. Each query and key has 54 components, and each value is a scalar.

| Projection | Weight count | At `m = 256` |
| --- | --- | ---: |
| Q (64 input channels per group) | `64 × (54m) = 3,456m` | 884,736 |
| K (all 512 input channels) | `512 × (54m) = 27,648m` | 7,077,888 |
| V (all 512 input channels) | `512 × m = 512m` | 131,072 |
| Output (eight groups concatenated) | `(8m) × 512 = 4,096m` | 1,048,576 |
| **Total per layer** | **`35,712m`** | **9,142,272** |

All eight groups apply **the same Q matrix** to their own 64 input channels, so its weights count once. The output projection takes all eight groups together, giving it `8m` input channels.

Scoring takes `8 × 54 × m²` multiply–accumulates per token. Doubling the slots doubles the projection weights and produces four times as many scores. At fixed channel width, column attention costs **O(n)** for a sequence of `n` tokens. Global row attention still scores pairs of token positions, with **O(n²)** cost. [Triton column kernel](channel_attention_triton.py) · [Row attention with RoPE](rotary_row_attention.py)

## Author reflections

With finite numerical precision and a bounded context, I picture a language model as a finite-state machine with an enormous number of possible states. The same word can lead to different activations and different next-token probabilities depending on what came before it. How many computational paths do we need to store in the weights, and how many can the input determine at inference time?

I think of training static weights as digging a network of river channels across a landscape. At inference time, water enters at different points, divides, meets other streams and reaches different outlets. The riverbeds are the FFN's weight matrices and the water is the activation. By “low state density” in the riverbeds and “high state density” in the water, I mean that the beds stay in place during inference while the flow changes with every input. A conventional FFN activates different features for different inputs and combines them through the same learned matrices.

Self-attention suggested another possibility. Learned projections provide a way to compare activations, and the activations determine how much information each token draws from each position. I wanted to apply that idea across channels. Each output slot can choose its mixture of input values for this token. On some inputs the scores could settle into a nearly fixed pattern and reuse a channel mixture. What interests me is when a new context changes that mixture. Establishing equivalence to an arbitrary FFN would require accounting for softmax normalization, the Q/K dimensions and the FFN's nonlinearity.

At the extreme, could a fixed mathematical algorithm carry out all the necessary reasoning over those states, leaving only the token embeddings to learn? The embeddings could distinguish the inputs and serve as the output vocabulary too. This depends on finding an algorithm that can perform the transformations learned layers usually provide. The TinyStories experiment takes a first step with a model that still learns its projections.

## Train from scratch

For training, install CUDA PyTorch and run the two data-preparation commands above. On Windows, also install the Triton package used by the training kernel.

```shell
# Windows GPU training only: install the tested Triton package.
python -m pip install triton-windows==3.7.0.post26
```

```shell
# Start a 20-epoch run with 40 sequences per update and the AdamW optimizer on CPU.
python train_full_epochs.py --cpu-optimizer --max-epochs 20 --micro-batch 40 --batch-sequences 40
```

If you run out of GPU memory, lower `--micro-batch`. Keeping `--batch-sequences 40` still gives you 40 sequences per update. [Trainer](train_full_epochs.py)

<details>
<summary>Resume training, view the loss curve or export your own weights</summary>

```shell
# After an interruption, continue from the full checkpoint saved by the trainer.
python train_full_epochs.py --resume
```

```shell
# Start the loss dashboard in a second terminal, then open http://127.0.0.1:8765/ in your browser.
python live_loss.py --host 127.0.0.1
```

```shell
# Export inference weights from your full local training checkpoint.
python export_checkpoint.py --checkpoint runs/dynamic_global54_sharedv_256_rope_story20/checkpoint.pt --out column-attention-local.pt
```

</details>

[Earlier checkpoints](https://github.com/jiaminres/drop-the-ffn/releases) · [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) · [TinyStories paper](https://arxiv.org/abs/2305.07759) · [Code license](LICENSE) · [Bundled file origins](THIRD_PARTY_NOTICES.md)
