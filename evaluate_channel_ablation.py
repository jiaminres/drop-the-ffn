"""Evaluate a trained dynamic model intact, with fixed mixing weights, and with its mixer bypassed."""

import argparse
import hashlib
import os
from pathlib import Path

import torch
from torch import nn

from story_packing import StoryBlocks
from story_validation import evaluate_packed
from train_experiment import build_model, durable_json


class FixedMix(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.register_buffer("weights", weights)

    def forward(self, hidden):
        values = hidden.reshape(-1, self.weights.size(0), 64, 1)
        return torch.matmul(self.weights.unsqueeze(0), values).reshape_as(hidden)


class ZeroUpdate(nn.Module):
    def forward(self, hidden):
        return torch.zeros_like(hidden)


def capture_weights(accumulator):
    def capture(mixer, args):
        groups = args[0].reshape(-1, 64)
        q = mixer.q_proj(groups).reshape(-1, 64, 32)
        k = mixer.k_proj(groups).reshape(-1, 64, 32)
        weights = (torch.bmm(q, k.transpose(1, 2)) * (32 ** -0.5)).softmax(-1)
        accumulator.add_(weights.reshape(-1, *accumulator.shape).sum(0))
    return capture


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("assets/model"))
    parser.add_argument("--val-data", type=Path, default=Path("assets/processed/valid.bin"))
    parser.add_argument("--train-data", type=Path, default=Path("assets/processed_full/train.bin"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    args.variant = "dynamic"
    os.environ["CHANNEL_MIXER_BACKEND"] = "eager"
    device = torch.device(args.device)
    bf16 = device.type == "cuda"
    ck = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if ck["signature"]["variant"] != "dynamic":
        raise ValueError("The ablation requires a dynamic checkpoint")
    model = build_model(args)
    model.load_state_dict(ck["model"], strict=True)
    progress = ck["progress"]
    del ck
    model.to(device).eval()
    val = StoryBlocks(args.val_data, 512, 1701)
    seed = 49371
    train = StoryBlocks(args.train_data, 512, seed)
    scores = {"dynamic": evaluate_packed(model, val, device, bf16, 1)}
    blocks = model.transformer.h
    sums = [torch.zeros(model.config.hidden_size // 64, 64, 64, device=device) for _ in blocks]
    hooks = [b.mlp.register_forward_pre_hook(capture_weights(s)) for b, s in zip(blocks, sums)]
    samples = train.order(0)[:128]
    count = 0
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            for tokens, _ in train.batches(samples, 1, device):
                model.transformer(input_ids=tokens, use_cache=False)
                count += tokens.numel()
    finally:
        for hook in hooks:
            hook.remove()
    for block, total in zip(blocks, sums):
        block.mlp = FixedMix(total / count)
    scores["static_train_mean"] = evaluate_packed(model, val, device, bf16, 1)
    for block in blocks:
        block.mlp = ZeroUpdate()
    scores["bypass"] = evaluate_packed(model, val, device, bf16, 1)
    report = dict(step=progress["step"], tokens=progress["tokens"], variant="dynamic",
                  layers=len(blocks), seed=seed, calibration_train_blocks=len(samples),
                  calibration_train_targets=count, validation_sha256=hashlib.sha256(args.val_data.read_bytes()).hexdigest(),
                  eval_micro_batch=1, bf16=bf16, channel_backend="eager", scores=scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    durable_json(args.out, report)
    print(scores)


if __name__ == "__main__":
    main()
