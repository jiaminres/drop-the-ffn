"""Train the dynamic TinyStories model on complete shuffled epochs."""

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

from channel_mixer import ChannelMixer
from train_experiment import (
    TokenBlocks, build_model, durable_json, evaluate, file_info, record,
    rollback_log, save_checkpoint, summed_loss,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="Run directory (default depends on training mode)")
    p.add_argument("--story-from-scratch", action="store_true",
                   help="Initialize new weights and train on story-packed blocks for a fixed number of epochs")
    p.add_argument("--variant", choices=("dynamic", "dynamic_global54"), default="dynamic",
                   help="Select shared local 32-wide keys or token-global 54-wide keys")
    p.add_argument("--story-only-validation", action="store_true",
                   help="Score all held-out story targets at each validation and select the best epoch by story NLL")
    p.add_argument("--story-reference", type=Path,
                   help="Official story-packed score (default runs/story_reference/official.json)")
    p.add_argument("--model-dir", type=Path, default=Path("assets/model"))
    p.add_argument("--train-data", type=Path, default=Path("assets/processed_full/train.bin"))
    p.add_argument("--val-data", type=Path, default=Path("assets/processed/valid.bin"))
    p.add_argument("--pilot", type=Path, help="Checkpoint to continue in flat-block mode")
    p.add_argument("--baseline", type=Path, default=Path("runs/pretrained/summary.json"),
                   help="Official evaluation summary next to its run.json")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--eval-tokens", type=int, default=131072)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--batch-sequences", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-epochs", type=int, help="Defaults to 10 story-packed epochs or 20 pilot-continuation epochs")
    p.add_argument("--pause-after-epoch", type=int,
                   help="Save and exit after this complete epoch. Omit on the next --resume to continue.")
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
    if a.story_only_validation and not a.story_from_scratch:
        p.error("--story-only-validation requires --story-from-scratch")
    if a.story_from_scratch and a.pilot is not None:
        p.error("--story-from-scratch starts with fresh weights and cannot take --pilot")
    if a.variant == "dynamic_global54" and not a.story_from_scratch:
        p.error("The global-key experiment starts from scratch; use --story-from-scratch")
    if a.out is None:
        a.out = Path("runs") / (f"{a.variant}_story10" if a.story_from_scratch else "dynamic_full")
    if a.max_epochs is None:
        a.max_epochs = 10 if a.story_from_scratch else 20
    if not a.story_from_scratch and a.pilot is None:
        a.pilot = Path("runs/dynamic/checkpoint.pt")
    if a.pause_after_epoch is not None and a.pause_after_epoch < 1:
        p.error("--pause-after-epoch must be a positive epoch number")
    if min(a.seq_len, a.eval_tokens, a.micro_batch, a.batch_sequences, a.max_epochs,
           a.patience, a.save_every, a.eval_every, a.log_every) < 1:
        p.error("Batch sizes, lengths, budgets and intervals must be positive")
    if (a.seq_len > 2048 or a.seed < 0 or a.warmup_steps < 0 or not math.isfinite(a.min_delta)
            or a.min_delta < 0 or not math.isfinite(a.lr) or a.lr <= 0):
        p.error("Invalid context length, seed, warmup, improvement threshold or learning rate")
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


@contextmanager
def reference_validation(model):
    """Score checkpoints with the same numerical path used for the original experiments."""
    mixers = [(m, m.backend) for m in model.modules() if isinstance(m, ChannelMixer)]
    try:
        for m, _ in mixers:
            m.backend = "eager"
        yield
    finally:
        for m, backend in mixers:
            m.backend = backend


def verified_story_target(path, val_path, seq_len, targets, bf16):
    ref = read_json(path)
    expected = dict(variant="pretrained", seq_len=seq_len, micro_batch=4, bf16=bf16,
                    validation_sha256=hashlib.sha256(val_path.read_bytes()).hexdigest(),
                    story_eval_targets=targets)
    if any(ref.get(k) != v for k, v in expected.items()):
        raise ValueError("Official packed reference and this run have different validation settings")
    nll = ref["story_val_nll"]
    if not math.isfinite(nll) or nll <= 0 or not math.isclose(math.exp(nll), ref["story_val_ppl"]):
        raise ValueError("Invalid official story-packed score")
    return nll


def can_switch_validation(previous, signature):
    """Only the former dual protocol may transition; all training inputs must match."""
    if (previous.get("training_mode") != "story_from_scratch" or "validation_protocol" in previous
            or signature.get("validation_protocol") != "story_only"):
        return False
    legacy = dict(signature)
    for k in ("validation_protocol", "story_target_nll", "story_eval_targets"):
        del legacy[k]
    legacy.update(target_nll=previous.get("target_nll"), eval_tokens=previous.get("eval_tokens"))
    return legacy == previous


def migrate_best_story(out, progress, previous_signature, targets):
    score = None
    if progress["best_step"] is not None:
        best = torch.load(out / "best.pt", map_location="cpu", weights_only=True, mmap=True)
        b = best["progress"]
        if (best["signature"] != previous_signature or b["step"] != progress["best_step"]
                or b["epochs_completed"] != progress["best_epoch"] or b["next_block"] != 0
                or b["last_eval"].get("story_eval_targets") != targets):
            raise ValueError("Existing best checkpoint does not contain its expected epoch-end story score")
        score = b["last_eval"]["story_val_nll"]
        if not math.isfinite(score) or score <= 0:
            raise ValueError("Invalid story score on the existing best epoch")
    progress.pop("best_nll")
    progress.pop("improvement_anchor")
    progress["best_story_val_nll"] = score
    last = progress.get("last_eval") or {}
    progress["last_eval"] = {k: v for k, v in last.items() if k.startswith("story_")} or None


def run(a):
    device = torch.device(a.device)
    bf16 = a.precision == "bf16" or (a.precision == "auto" and device.type == "cuda")
    if device.type == "cuda" and (not torch.cuda.is_available()
                                  or (bf16 and not torch.cuda.is_bf16_supported())):
        raise RuntimeError("CUDA device does not support the selected precision")
    manifest = a.out / "run.json"
    previous_manifest = read_json(manifest) if a.resume and manifest.is_file() else {}
    if previous_manifest.get("signature", {}).get("validation_protocol") == "story_only":
        if not a.story_from_scratch:
            raise ValueError("Resume this run with --story-from-scratch")
        a.story_only_validation = True
    story_only = a.story_only_validation
    if a.story_from_scratch:
        from story_packing import StoryBlocks
        from story_validation import evaluate_packed, packed_loss

        train = StoryBlocks(a.train_data, a.seq_len, a.seed + 200000, pad_to_context=device.type == "cuda")
        story_val = StoryBlocks(a.val_data, a.seq_len, 1701)
        loss_fn = packed_loss
    else:
        train = EpochBlocks(a.train_data, a.seq_len, a.seed + 200000)
        loss_fn = summed_loss
    config_hash = hashlib.sha256((a.model_dir / "config.json").read_bytes()).hexdigest()
    protocol = dict(validation=file_info(a.val_data), seq_len=a.seq_len,
                    config_sha256=config_hash, val_order_seed=1701, bf16=bf16)
    if story_only:
        ref_path = a.story_reference or Path(previous_manifest.get("story_reference", "runs/story_reference/official.json"))
        target = verified_story_target(ref_path, a.val_data, a.seq_len, story_val.targets, bf16)
        eval_settings = dict(validation_protocol="story_only", story_target_nll=target,
                             story_eval_targets=story_val.targets, eval_micro_batch=4)
    else:
        val = TokenBlocks(a.val_data, a.seq_len, 1701)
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
        eval_settings = dict(target_nll=target, eval_tokens=a.eval_tokens, eval_micro_batch=eval_args.micro_batch)
    signature = dict(format_version=1, variant=a.variant, **protocol, training=file_info(a.train_data),
                     **eval_settings,
                     train_order_seed=train.seed, batch_sequences=a.batch_sequences,
                     lr=a.lr, warmup_steps=a.warmup_steps, max_epochs=a.max_epochs)
    if a.story_from_scratch:
        signature.update(training_mode="story_from_scratch", initialization_seed=a.seed,
                         packing_version=1, story_validation_version=1,
                         lr_schedule="linear_warmup_then_constant", stop_policy="fixed_epochs")
        if a.variant == "dynamic_global54":
            signature.update(qk_width=54, local_group_width=64, key_input_width=512,
                             key_vectors_per_token=64, query_groups_per_key_set=8)
    else:
        signature.update(pilot=file_info(a.pilot), patience=a.patience, min_delta=a.min_delta)
    latest = a.out / "checkpoint.pt"
    if not a.resume and any(p.exists() for p in (latest, manifest, a.out / "metrics.jsonl")):
        raise FileExistsError(f"{a.out} already contains a run. Use --resume.")
    if a.resume and not latest.exists():
        if (previous_manifest.get("signature") != signature and
                not can_switch_validation(previous_manifest.get("signature", {}), signature)):
            raise ValueError("No matching full-corpus run to resume")

    torch.manual_seed(a.seed)
    model = build_model(a).to(device)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.1},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ], lr=a.lr, betas=(0.9, 0.95), fused=device.type == "cuda")
    resume = a.resume and latest.exists()
    changing_validation = False
    pilot_tokens = 0
    start_lr = 0.0
    if resume or not a.story_from_scratch:
        source = torch.load(latest if resume else a.pilot, map_location="cpu", weights_only=True)
        if resume:
            previous_signature = source["signature"]
            changing_validation = can_switch_validation(previous_signature, signature)
            if previous_signature != signature and not changing_validation:
                raise ValueError("Full-corpus resume settings or input files differ")
            p = source["progress"]
        else:
            if (source["signature"].get("variant") != "dynamic"
                    or source["signature"].get("config_sha256") != config_hash
                    or source["progress"]["tokens"] != source["signature"].get("tokens")):
                raise ValueError("Expected a completed dynamic pilot with the same model configuration")
            pilot_tokens = source["progress"]["tokens"]
            start_lr = source["optimizer"]["param_groups"][0]["lr"]
        model.load_state_dict(source["model"])
        optimizer.load_state_dict(source["optimizer"])
        torch.set_rng_state(source["rng"])
        if device.type == "cuda" and "cuda_rng" in source:
            torch.cuda.set_rng_state(source["cuda_rng"], device)
        del source
    if resume:
        rollback_log(a.out, p["step"])
        # Recover a crash between committing latest and publishing the best epoch.
        if p["best_step"] == p["step"]:
            publish_best(a.out)
        elif p["best_step"] is not None and not (a.out / "best.pt").exists():
            raise FileNotFoundError("Best epoch checkpoint is missing")
        if changing_validation:
            migrate_best_story(a.out, p, previous_signature, story_val.targets)
            previous_manifest.pop("target_ppl", None)
            previous_manifest.update(signature=signature, story_reference=str(ref_path.resolve()),
                                     story_target_ppl=math.exp(target), story_only_since_step=p["step"])
            # Publish metadata first so a restart during conversion can repeat it safely.
            durable_json(manifest, previous_manifest)
            save_checkpoint(a.out, model, optimizer, signature, p, device)
            if p["best_step"] == p["step"]:
                publish_best(a.out)
    else:
        p = dict(step=0, tokens=0, epochs_completed=0, next_block=0, seconds=0.0,
                 peak_bytes=0, pilot_tokens=pilot_tokens,
                 start_lr=start_lr, scheduled_peak_lr=a.lr,
                 flat_epochs=0, best_epoch=None, best_step=None, best_nll=None,
                 improvement_anchor=None, last_eval=None, stop_reason=None)
        if story_only:
            p.pop("best_nll")
            p.pop("improvement_anchor")
            p["best_story_val_nll"] = None

    def validation(at_epoch_end=False):
        with reference_validation(model):
            if story_only:
                return evaluate_packed(model, story_val, device, bf16, 4)
            result = evaluate(model, val, eval_args, device, bf16)
            if at_epoch_end and a.story_from_scratch:
                result.update(evaluate_packed(model, story_val, device, bf16, eval_args.micro_batch))
            return result

    score_key = "story_val_nll" if story_only else "val_nll"
    best_key = "best_story_val_nll" if story_only else "best_nll"
    if not resume:
        details = dict(signature=signature, targets_per_epoch=train.targets,
                       blocks_per_epoch=train.size, pilot_tokens=p["pilot_tokens"],
                       target_ppl=math.exp(target), micro_batch=a.micro_batch,
                       parameters=sum(x.numel() for x in model.parameters()),
                       device_name=(torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"))
        if a.story_from_scratch:
            details.update(training_packing=train.stats, validation_packing=story_val.stats)
        if story_only:
            details["story_target_ppl"] = details.pop("target_ppl")
            details["story_reference"] = str(ref_path.resolve())
        durable_json(manifest, details)
        rollback_log(a.out, -1)
        result = validation()
        p["last_eval"] = result
        if not story_only:
            p["improvement_anchor"] = result["val_nll"]
        record(a.out, dict(event="init_eval" if a.story_from_scratch else "pilot_eval",
                           step=0, tokens=0, **result))
        save_checkpoint(a.out, model, optimizer, signature, p, device)

    record(a.out, dict(event="execution", step=p["step"], tokens=p["tokens"],
                       micro_batch=a.micro_batch, effective_batch=a.batch_sequences,
                       channel_backend=next(m.backend for m in model.modules() if isinstance(m, ChannelMixer)),
                       validation_backend="eager", resumed=resume,
                       **(dict(validation_protocol="story_only", story_eval_targets=story_val.targets,
                               eval_micro_batch=4) if story_only else {})))
    while not p["stop_reason"]:
        if a.pause_after_epoch is not None and p["epochs_completed"] >= a.pause_after_epoch:
            print(f"Paused with {p['epochs_completed']} complete epochs at step {p['step']}.", flush=True)
            return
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
            for inputs, targets in train.batches(blocks, a.micro_batch, device):
                loss = loss_fn(model, inputs, targets, device, bf16)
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
                result = validation(at_epoch_end=end)
                p["last_eval"] = result
                if end:
                    if p["tokens"] != epoch * train.targets:
                        raise RuntimeError("Epoch target accounting mismatch")
                    p.update(epochs_completed=epoch, next_block=0)
                    score = result[score_key]
                    is_best = p[best_key] is None or score < p[best_key]
                    if is_best:
                        p.update(best_epoch=epoch, best_step=step)
                        p[best_key] = score
                    if not a.story_from_scratch:
                        if score < p["improvement_anchor"] and p["improvement_anchor"] - score >= a.min_delta:
                            p.update(improvement_anchor=score, flat_epochs=0)
                        else:
                            p["flat_epochs"] += 1
                            p["scheduled_peak_lr"] *= 0.5
                        if score <= target:
                            p["stop_reason"] = "baseline_reached"
                        elif p["flat_epochs"] >= a.patience:
                            p["stop_reason"] = "plateau"
                    if p["stop_reason"] is None and epoch >= a.max_epochs:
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

    reference = (dict(story_target_nll=target, story_target_ppl=math.exp(target),
                      best_story_val_ppl=math.exp(p[best_key]), validation_protocol="story_only")
                 if story_only else dict(target_nll=target, target_ppl=math.exp(target), best_ppl=math.exp(p[best_key])))
    summary = dict(**p, **p["last_eval"], **reference, cumulative_tokens=p["pilot_tokens"] + p["tokens"],
                   targets_per_epoch=train.targets, tokens_per_sec=p["tokens"] / p["seconds"])
    durable_json(a.out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    args = parse_args()
    with exclusive_run(args.out):
        run(args)
