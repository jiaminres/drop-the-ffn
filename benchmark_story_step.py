"""Measure disposable optimizer updates from a story-packed checkpoint on an idle CUDA GPU."""

import argparse
import os
import time
from pathlib import Path

import torch

from story_packing import StoryBlocks
from story_validation import packed_loss
from train_experiment import TokenBlocks, build_model, durable_json, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Full training checkpoint with AdamW state")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("eager", "triton", "sdpa"), required=True)
    parser.add_argument("--micro-batch", type=int, required=True)
    parser.add_argument("--train-data", type=Path, default=Path("assets/processed_full/train.bin"))
    parser.add_argument("--val-data", type=Path, default=Path("assets/processed/valid.bin"))
    parser.add_argument("--model-dir", type=Path, default=Path("assets/model"))
    args = parser.parse_args()
    if not 1 <= args.micro_batch <= 32:
        parser.error("The benchmark uses 32 sequences per update; choose a microbatch from 1 through 32.")
    os.environ["CHANNEL_MIXER_BACKEND"] = args.backend
    device = torch.device("cuda")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ck["signature"].get("training_mode") != "story_from_scratch" or ck["signature"]["batch_sequences"] != 32:
        raise ValueError("Expected a story-packed training checkpoint with effective batch size 32")
    args.variant = ck["signature"]["variant"]
    if args.variant not in ("dynamic", "dynamic_global54"):
        raise ValueError("Expected a supported column-attention checkpoint")
    progress = ck["progress"]
    model = build_model(args).to(device)
    model.load_state_dict(ck["model"], strict=True)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": .1},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ], lr=3e-4, betas=(0.9, 0.95), fused=True)
    optimizer.load_state_dict(ck["optimizer"])
    train_seed = ck["signature"]["train_order_seed"]
    del ck

    validation = evaluate(model, TokenBlocks(args.val_data, 512, 1701),
                          argparse.Namespace(eval_tokens=131072, micro_batch=4), device, True)
    model.train()
    data = StoryBlocks(args.train_data, 512, train_seed, pad_to_context=True)
    epoch, cursor = progress["epochs_completed"], progress["next_block"]
    order = data.order(epoch)
    elapsed, peaks, counts = [], [], []
    for update in range(6):
        if cursor >= data.size:
            epoch += 1
            cursor = 0
            order = data.order(epoch)
        ids = order[cursor:cursor + 32]
        cursor += len(ids)
        count = data.count(ids)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        total = torch.zeros((), device=device)
        for x, labels in data.batches(ids, args.micro_batch, device):
            loss = packed_loss(model, x, labels, device, True)
            (loss / count).backward()
            total += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - start)
        peaks.append(torch.cuda.max_memory_allocated() / 2**30)
        counts.append(count)
        if update == 0:
            first_loss, first_norm = total.item() / count, norm.item()
    report = dict(backend=args.backend, micro_batch=args.micro_batch, effective_batch=32,
                  step=progress["step"], validation=validation, first_train_nll=first_loss,
                  first_grad_norm=first_norm, peak_allocated_gib=max(peaks),
                  effective_targets_per_sec=sum(counts[2:]) / sum(elapsed[2:]), step_seconds=elapsed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    durable_json(args.out, report)
    print(report)


if __name__ == "__main__":
    main()
