"""Train paired TinyStories GPT-Neo variants on flat little-endian uint16 token IDs."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, GPTNeoConfig

from channel_mixer import ChannelMixer


class TokenBlocks:
    """Deterministic shuffled block order, independent of microbatch and restarts."""

    def __init__(self, path, length, seed):
        self.ids = np.memmap(path, mode="r", dtype="<u2")
        self.length = length
        self.size = (len(self.ids) - 1) // length
        if self.size < 1:
            raise ValueError(f"{path} needs at least {length + 1} token IDs")
        self.seed = seed
        self.epoch = None
        self.permutation = None
        self.offsets = np.arange(length + 1)

    def batch(self, first, count, device):
        indices = []
        while count:
            epoch, start = divmod(first, self.size)
            if epoch != self.epoch:
                rng = np.random.default_rng(self.seed + epoch)
                self.permutation = rng.permutation(self.size)
                self.epoch = epoch
            take = min(count, self.size - start)
            indices.append(self.permutation[start : start + take])
            first += take
            count -= take
        starts = np.concatenate(indices) * self.length
        tokens = self.ids[starts[:, None] + self.offsets].astype(np.int64)
        return torch.from_numpy(tokens).to(device)


def build_model(args):
    config = GPTNeoConfig.from_pretrained(args.model_dir, local_files_only=True)
    if (config.num_layers, config.hidden_size, config.num_heads) != (8, 512, 16):
        raise ValueError("This experiment requires the TinyStories-28M 8-layer, 512-wide, 16-head model")
    config.use_cache = False
    if args.variant == "pretrained":
        return AutoModelForCausalLM.from_pretrained(
            args.model_dir, config=config, local_files_only=True
        )
    # Construct the same full model first: embeddings, norms, and attention weights
    # are bit-identical at initialization across the training variants.
    model = AutoModelForCausalLM.from_config(config)
    if args.variant == "original":
        return model
    for block in model.transformer.h:
        if args.variant in ("dynamic", "dynamic_global54"):
            block.mlp = ChannelMixer(global_keys=args.variant == "dynamic_global54")
        else:
            block.mlp.c_fc = nn.Linear(512, 256)
            block.mlp.c_proj = nn.Linear(256, 512)
            for proj in (block.mlp.c_fc, block.mlp.c_proj):
                nn.init.normal_(proj.weight, std=config.initializer_range)
                nn.init.zeros_(proj.bias)
    return model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["original", "dynamic", "dynamic_global54", "narrow", "pretrained"],
                        required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("assets/model"))
    parser.add_argument("--train-data", type=Path, default=Path("assets/processed/train.bin"))
    parser.add_argument("--val-data", type=Path, default=Path("assets/processed/valid.bin"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=20_000_000)
    parser.add_argument("--eval-tokens", type=int, default=131_072)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--batch-sequences", type=int, default=32, help="Sequences per optimizer update")
    parser.add_argument("--accum", type=int, help="Set effective batch to micro-batch * accum")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--precision", choices=["auto", "bf16", "fp32"], default="auto")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.accum is not None:
        args.batch_sequences = args.micro_batch * args.accum
    positive = [args.tokens, args.eval_tokens, args.seq_len, args.micro_batch,
                args.batch_sequences, args.eval_every, args.save_every, args.log_every]
    if min(positive) <= 0 or args.lr <= 0 or args.seq_len > 2048:
        parser.error("Budgets, batch sizes, learning rate, and intervals must be positive; seq-len <= 2048")
    return args


def durable_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(temp, path)


def record(out, obj):
    line = json.dumps(obj, allow_nan=False)
    with (out / "metrics.jsonl").open("a", encoding="utf-8") as file:
        file.write(line + "\n")
    print(line, flush=True)


def summed_loss(model, tokens, count, device, bf16):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(input_ids=tokens[:, :-1].contiguous(), use_cache=False).logits
        logits = logits.reshape(-1, logits.size(-1))[:count]
        targets = tokens[:, 1:].reshape(-1)[:count]
        return F.cross_entropy(logits.float(), targets, reduction="sum")


@torch.no_grad()
def evaluate(model, data, args, device, bf16):
    model.eval()
    budget = min(args.eval_tokens, data.size * data.length)
    seen = 0
    total = torch.zeros((), dtype=torch.float64, device=device)
    while seen < budget:
        count = min(budget - seen, args.micro_batch * data.length)
        tokens = data.batch(seen // data.length, math.ceil(count / data.length), device)
        total += summed_loss(model, tokens, count, device, bf16)
        seen += count
    nll = total.item() / seen
    if not math.isfinite(nll):
        raise FloatingPointError(f"Nonfinite validation NLL {nll}")
    return {"val_nll": nll, "val_ppl": math.exp(nll), "eval_tokens": seen}


def file_info(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def save_checkpoint(out, model, optimizer, signature, progress, device):
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "signature": signature, "progress": progress, "rng": torch.get_rng_state()}
    if device.type == "cuda":
        payload["cuda_rng"] = torch.cuda.get_rng_state(device)
    temp = out / "checkpoint.tmp"
    torch.save(payload, temp)
    os.replace(temp, out / "checkpoint.pt")


def rollback_log(out, step):
    path = out / "metrics.jsonl"
    if not path.exists():
        return
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row["step"] <= step:
            rows.append(line)
    temp = out / "metrics.tmp"
    temp.write_text("".join(line + "\n" for line in rows), encoding="utf-8")
    os.replace(temp, path)


def scheduled_lr(base, step, total):
    warmup = max(1, math.ceil(total * 0.03))
    if step <= warmup:
        return base * step / warmup
    frac = (step - warmup) / max(total - warmup, 1)
    return base * (0.1 + 0.45 * (1 + math.cos(math.pi * frac)))


def main():
    args = parse_args()
    device = torch.device(args.device)
    bf16 = args.precision == "bf16" or (args.precision == "auto" and device.type == "cuda")
    if device.type == "cuda" and (not torch.cuda.is_available() or (bf16 and not torch.cuda.is_bf16_supported())):
        raise RuntimeError("A CUDA GPU supporting the selected precision is required")
    torch.manual_seed(args.seed)
    model = build_model(args).to(device)
    val_data = TokenBlocks(args.val_data, args.seq_len, 1701)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if not args.resume and any((out / name).exists() for name in ("run.json", "metrics.jsonl", "checkpoint.pt")):
        raise FileExistsError(f"{out} already contains an experiment; use --resume or another directory")
    signature = {
        "variant": args.variant, "seed": args.seed, "seq_len": args.seq_len,
        "tokens": args.tokens, "eval_tokens": args.eval_tokens, "lr": args.lr,
        "effective_batch": args.batch_sequences, "bf16": bf16,
        "config_sha256": hashlib.sha256((args.model_dir / "config.json").read_bytes()).hexdigest(),
        "validation": file_info(args.val_data), "val_order_seed": 1701,
        "train_order_seed": args.seed + 100_000,
    }
    if args.variant != "pretrained":
        signature["training"] = file_info(args.train_data)
    count = sum(p.numel() for p in model.parameters())
    manifest = dict(signature, parameters=count, micro_batch=args.micro_batch,
                    torch_version=torch.__version__, device=str(device),
                    device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    dynamic_init_std=0.125 if args.variant == "dynamic" else None)
    if args.variant == "dynamic_global54":
        manifest.update(channel_qk_dim=54, groups_per_key=8, q_init_std=64**-0.5, k_init_std=512**-0.5)
    print(json.dumps(manifest), flush=True)
    if args.variant == "pretrained":
        if args.resume:
            raise ValueError("Pretrained evaluation has no training checkpoint to resume")
        durable_json(out / "run.json", manifest)
        result = dict(event="eval", step=0, tokens=0, parameters=count,
                      **evaluate(model, val_data, args, device, bf16))
        record(out, result)
        durable_json(out / "summary.json", result)
        return

    train_data = TokenBlocks(args.train_data, args.seq_len, signature["train_order_seed"])
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0}],
        lr=args.lr, betas=(0.9, 0.95), fused=device.type == "cuda",
    )
    torch.manual_seed(args.seed + 1)
    progress = {"step": 0, "tokens": 0, "seconds": 0.0, "peak_bytes": 0}
    if args.resume:
        checkpoint = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
        if checkpoint["signature"] != signature:
            raise ValueError("Resume configuration or input data differs from checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        progress = checkpoint["progress"]
        del checkpoint
        rollback_log(out, progress["step"])
        if progress["tokens"] == args.tokens and (out / "summary.json").exists():
            print((out / "summary.json").read_text(encoding="utf-8"), flush=True)
            return
    durable_json(out / "run.json", manifest)
    if not args.resume:
        record(out, dict(event="eval", step=0, tokens=0, **evaluate(model, val_data, args, device, bf16)))

    update_size = args.batch_sequences * args.seq_len
    total_steps = math.ceil(args.tokens / update_size)
    last_eval = None
    while progress["tokens"] < args.tokens:
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step = progress["step"] + 1
        lr = scheduled_lr(args.lr, step, total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        budget = min(update_size, args.tokens - progress["tokens"])
        i = 0
        loss_sum = torch.zeros((), device=device)
        while i < budget:
            take = min(args.micro_batch * args.seq_len, budget - i)
            first = (progress["tokens"] + i) // args.seq_len
            batch = train_data.batch(first, math.ceil(take / args.seq_len), device)
            loss = summed_loss(model, batch, take, device, bf16)
            (loss / budget).backward()
            loss_sum += loss.detach()
            i += take
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            progress["peak_bytes"] = max(progress["peak_bytes"], torch.cuda.max_memory_allocated(device))
        elapsed = time.perf_counter() - start
        progress.update(step=step, tokens=progress["tokens"] + budget, seconds=progress["seconds"] + elapsed)
        done = progress["tokens"] == args.tokens
        if step == 1 or step % args.log_every == 0 or done:
            record(out, dict(event="train", **progress, train_nll=loss_sum.item() / budget,
                             grad_norm=norm.item(), lr=lr, step_tokens_per_sec=budget / elapsed,
                             tokens_per_sec=progress["tokens"] / progress["seconds"]))
        if step % args.eval_every == 0 or done:
            last_eval = evaluate(model, val_data, args, device, bf16)
            record(out, dict(event="eval", step=step, tokens=progress["tokens"], **last_eval))
        if step % args.save_every == 0 or done:
            save_checkpoint(out, model, optimizer, signature, progress, device)
    if last_eval is None:
        last_eval = evaluate(model, val_data, args, device, bf16)
    summary = dict(variant=args.variant, parameters=count, **progress,
                   tokens_per_sec=progress["tokens"] / progress["seconds"], **last_eval)
    durable_json(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
