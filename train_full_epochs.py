"""Continue the dynamic TinyStories pilot on complete shuffled epochs."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from train_experiment import (
    TokenBlocks, build_model, durable_json, evaluate, file_info, record,
    rollback_log, save_checkpoint, summed_loss,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/dynamic_full"))
    p.add_argument("--model-dir", type=Path, default=Path("assets/model"))
    p.add_argument("--train-data", type=Path, default=Path("assets/processed_full/train.bin"))
    p.add_argument("--val-data", type=Path, default=Path("assets/processed/valid.bin"))
    p.add_argument("--pilot", type=Path, default=Path("runs/dynamic/checkpoint.pt"))
    p.add_argument("--baseline", type=Path, default=Path("runs/pretrained/summary.json"),
                   help="Official evaluation summary next to its run.json")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--eval-tokens", type=int, default=131072)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--batch-sequences", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--min-delta", type=float, default=0.002)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if min(a.seq_len, a.eval_tokens, a.micro_batch, a.batch_sequences, a.max_epochs,
           a.patience, a.save_every, a.eval_every, a.log_every) < 1:
        p.error("Batch sizes, lengths, budgets and intervals must be positive")
    if (a.seq_len > 2048 or a.seed < 0 or a.warmup_steps < 0 or not math.isfinite(a.min_delta)
            or a.min_delta < 0 or not math.isfinite(a.lr) or a.lr <= 0):
        p.error("Invalid context length, seed, warmup, improvement threshold or learning rate")
    a.variant = "dynamic"
    return a


class EpochBlocks:
    """Map shuffled block IDs to disjoint target ranges, preserving the partial block."""

    def __init__(self, path, length, seed):
        self.ids = np.memmap(path, mode="r", dtype="<u2")
        self.targets = len(self.ids) - 1
        if self.targets < 1:
            raise ValueError("Training needs at least two token IDs")
        self.length = length
        self.seed = seed
        self.size = math.ceil(self.targets / length)
        self.tail = self.targets % length
        self.offsets = np.arange(length + 1)

    def order(self, epoch):
        return np.random.default_rng(self.seed + epoch).permutation(self.size)

    def count(self, blocks):
        count = len(blocks) * self.length
        if self.tail and self.size - 1 in blocks:
            count -= self.length - self.tail
        return count

    def batches(self, blocks, micro_batch, device):
        # Evaluate the one short row separately: no padded target contributes to loss.
        for first in range(0, len(blocks), micro_batch):
            group = blocks[first:first + micro_batch]
            if self.tail and self.size - 1 in group:
                tail = self.ids[(self.size - 1) * self.length:].astype(np.int64)
                yield torch.from_numpy(tail[None, :]).to(device), self.tail
                group = group[group != self.size - 1]
            if len(group):
                starts = group[:, None] * self.length
                rows = self.ids[starts + self.offsets].astype(np.int64)
                yield torch.from_numpy(rows).to(device), len(group) * self.length


@contextmanager
def exclusive_run(out):
    """The OS releases this lock on normal exit and after process death."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".train.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def publish_best(out):
    # Latest is replaced atomically. A hard link keeps its immutable generation alive.
    stage = out / "best.tmp"
    stage.unlink(missing_ok=True)
    try:
        os.link(out / "checkpoint.pt", stage)
    except OSError:
        shutil.copyfile(out / "checkpoint.pt", stage)
    os.replace(stage, out / "best.pt")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run(a):
    device = torch.device(a.device)
    bf16 = a.precision == "bf16" or (a.precision == "auto" and device.type == "cuda")
    if device.type == "cuda" and (not torch.cuda.is_available()
                                  or (bf16 and not torch.cuda.is_bf16_supported())):
        raise RuntimeError("CUDA device does not support the selected precision")
    train = EpochBlocks(a.train_data, a.seq_len, a.seed + 200000)
    val = TokenBlocks(a.val_data, a.seq_len, 1701)
    config_hash = hashlib.sha256((a.model_dir / "config.json").read_bytes()).hexdigest()
    protocol = dict(validation=file_info(a.val_data), seq_len=a.seq_len,
                    config_sha256=config_hash, val_order_seed=1701, bf16=bf16)
    baseline_run = read_json(a.baseline.with_name("run.json"))
    eval_args = argparse.Namespace(eval_tokens=a.eval_tokens, micro_batch=baseline_run["micro_batch"])
    baseline = read_json(a.baseline)
    if (baseline_run["variant"] != "pretrained" or baseline.get("tokens") != 0
            or any(baseline_run.get(k) != v for k, v in protocol.items())
            or eval_args.micro_batch < 1
            or baseline["eval_tokens"] != min(a.eval_tokens, val.size * val.length)):
        raise ValueError("Official baseline and this run must use identical validation settings")
    target = baseline["val_nll"]
    if not math.isfinite(target) or target <= 0:
        raise ValueError("Invalid official baseline NLL")
    signature = dict(format_version=1, variant=a.variant, **protocol, training=file_info(a.train_data),
                     pilot=file_info(a.pilot), target_nll=target, eval_tokens=a.eval_tokens,
                     eval_micro_batch=eval_args.micro_batch,
                     train_order_seed=train.seed, batch_sequences=a.batch_sequences,
                     lr=a.lr, warmup_steps=a.warmup_steps, max_epochs=a.max_epochs,
                     patience=a.patience, min_delta=a.min_delta)
    latest = a.out / "checkpoint.pt"
    manifest = a.out / "run.json"
    if not a.resume and any(p.exists() for p in (latest, manifest, a.out / "metrics.jsonl")):
        raise FileExistsError(f"{a.out} already contains a run. Use --resume.")
    if a.resume and not latest.exists():
        if not manifest.exists() or read_json(manifest).get("signature") != signature:
            raise ValueError("No matching full-corpus run to resume")

    torch.manual_seed(a.seed)
    model = build_model(a).to(device)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.1},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ], lr=a.lr, betas=(0.9, 0.95), fused=device.type == "cuda")
    resume = a.resume and latest.exists()
    source = torch.load(latest if resume else a.pilot, map_location="cpu", weights_only=True)
    if resume:
        if source["signature"] != signature:
            raise ValueError("Full-corpus resume settings or input files differ")
    elif (source["signature"].get("variant") != "dynamic"
          or source["signature"].get("config_sha256") != config_hash
          or source["progress"]["tokens"] != source["signature"].get("tokens")):
        raise ValueError("Expected a completed dynamic pilot with the same model configuration")
    model.load_state_dict(source["model"])
    optimizer.load_state_dict(source["optimizer"])
    torch.set_rng_state(source["rng"])
    if device.type == "cuda" and "cuda_rng" in source:
        torch.cuda.set_rng_state(source["cuda_rng"], device)
    if resume:
        p = source["progress"]
        rollback_log(a.out, p["step"])
        # Recover a crash between committing latest and publishing the best epoch.
        if p["best_step"] == p["step"]:
            publish_best(a.out)
        elif p["best_step"] is not None and not (a.out / "best.pt").exists():
            raise FileNotFoundError("Best epoch checkpoint is missing")
    else:
        p = dict(step=0, tokens=0, epochs_completed=0, next_block=0, seconds=0.0,
                 peak_bytes=0, pilot_tokens=source["progress"]["tokens"],
                 start_lr=optimizer.param_groups[0]["lr"], scheduled_peak_lr=a.lr,
                 flat_epochs=0, best_epoch=None, best_step=None, best_nll=None,
                 improvement_anchor=None, last_eval=None, stop_reason=None)
    del source
    if not resume:
        durable_json(manifest, dict(signature=signature, targets_per_epoch=train.targets,
                                    blocks_per_epoch=train.size, pilot_tokens=p["pilot_tokens"],
                                    target_ppl=math.exp(target), micro_batch=a.micro_batch,
                                    parameters=sum(x.numel() for x in model.parameters()),
                                    device_name=(torch.cuda.get_device_name(device)
                                                 if device.type == "cuda" else "CPU")))
        rollback_log(a.out, -1)
        result = evaluate(model, val, eval_args, device, bf16)
        p.update(improvement_anchor=result["val_nll"], last_eval=result)
        record(a.out, dict(event="pilot_eval", step=0, tokens=0, **result))
        save_checkpoint(a.out, model, optimizer, signature, p, device)

    while not p["stop_reason"]:
        epoch = p["epochs_completed"] + 1
        order = train.order(epoch - 1)
        while p["next_block"] < train.size:
            model.train()
            blocks = order[p["next_block"]:p["next_block"] + a.batch_sequences]
            count = train.count(blocks)
            step = p["step"] + 1
            fraction = min(1.0, step / a.warmup_steps) if a.warmup_steps else 1.0
            lr = (1.0 - fraction) * p["start_lr"] + fraction * p["scheduled_peak_lr"]
            for group in optimizer.param_groups:
                group["lr"] = lr
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device)
            for rows, n in train.batches(blocks, a.micro_batch, device):
                loss = summed_loss(model, rows, n, device, bf16)
                (loss / count).backward()
                total_loss += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                p["peak_bytes"] = max(p["peak_bytes"], torch.cuda.max_memory_allocated(device))
            p.update(step=step, next_block=p["next_block"] + len(blocks), tokens=p["tokens"] + count,
                     seconds=p["seconds"] + (time.perf_counter() - start))
            end = p["next_block"] == train.size
            if step == 1 or end or step % a.log_every == 0:
                record(a.out, dict(event="train", epoch=epoch, step=step, tokens=p["tokens"],
                                   epoch_targets=p["tokens"] - (epoch - 1) * train.targets,
                                   seconds=p["seconds"], tokens_per_sec=p["tokens"] / p["seconds"],
                                   peak_bytes=p["peak_bytes"], train_nll=total_loss.item()/count,
                                   grad_norm=norm.item(), lr=lr))
            is_best = False
            if end or step % a.eval_every == 0:
                result = evaluate(model, val, eval_args, device, bf16)
                p["last_eval"] = result
                if end:
                    if p["tokens"] != epoch * train.targets:
                        raise RuntimeError("Epoch target accounting mismatch")
                    p.update(epochs_completed=epoch, next_block=0)
                    score = result["val_nll"]
                    is_best = p["best_nll"] is None or score < p["best_nll"]
                    if is_best:
                        p.update(best_epoch=epoch, best_step=step, best_nll=score)
                    if score < p["improvement_anchor"] and p["improvement_anchor"] - score >= a.min_delta:
                        p.update(improvement_anchor=score, flat_epochs=0)
                    else:
                        p["flat_epochs"] += 1
                        p["scheduled_peak_lr"] *= 0.5
                    if score <= target:
                        p["stop_reason"] = "baseline_reached"
                    elif p["flat_epochs"] >= a.patience:
                        p["stop_reason"] = "plateau"
                    elif epoch >= a.max_epochs:
                        p["stop_reason"] = "max_epochs"
                record(a.out, dict(event="epoch_eval" if end else "eval", epoch=epoch, step=step,
                                   tokens=p["tokens"], flat_epochs=p["flat_epochs"],
                                   next_peak_lr=p["scheduled_peak_lr"], stop_reason=p["stop_reason"],
                                   **result))
            if end or step % a.save_every == 0:
                save_checkpoint(a.out, model, optimizer, signature, p, device)
                if is_best:
                    publish_best(a.out)
            if end:
                break

    summary = dict(**p, **p["last_eval"], cumulative_tokens=p["pilot_tokens"] + p["tokens"],
                   targets_per_epoch=train.targets, target_nll=target, target_ppl=math.exp(target),
                   best_ppl=math.exp(p["best_nll"]), tokens_per_sec=p["tokens"] / p["seconds"])
    durable_json(a.out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    args = parse_args()
    with exclusive_run(args.out):
        run(args)
