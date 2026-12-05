"""Train the 256-slot column-attention model on complete shuffled TinyStories epochs."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch

from channel_mixer import ChannelMixer
from offload_adamw import CPUOffloadAdamW
from rotary_row_attention import RotaryRowAttention
from story_packing import StoryBlocks
from story_validation import EXACT_FILTER, evaluate_packed, packed_loss, prepare_validation_overlap
from train_experiment import (
    WIDE_ROPE, WIDE_ROPE_ARCHITECTURE, build_model, durable_json, file_info,
    record, rollback_log, save_checkpoint,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/dynamic_global54_sharedv_256_rope_story20"))
    p.add_argument("--model-dir", type=Path, default=Path("assets/model"))
    p.add_argument("--train-data", type=Path, default=Path("assets/processed_full/train.bin"))
    p.add_argument("--val-data", type=Path, default=Path("assets/processed/valid.bin"))
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--micro-batch", type=int, help="Sequences per forward pass (default 32 or the resumed setting)")
    p.add_argument("--batch-sequences", type=int,
                   help="Sequences per optimizer update (default 32 or the resumed setting)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-epochs", type=int, help="Epoch budget (default 20 or the resumed budget)")
    p.add_argument("--pause-after-epoch", type=int, help="Save and exit after this complete epoch")
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    p.add_argument("--cpu-optimizer", action="store_true",
                   help="Use BF16 working weights and update FP32 master weights with CPU AdamW")
    p.add_argument("--resume", action="store_true")
    # Existing invocations spell out these fixed properties of the production experiment.
    p.add_argument("--variant", choices=[WIDE_ROPE], default=WIDE_ROPE, help=argparse.SUPPRESS)
    p.add_argument("--story-from-scratch", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--story-only-validation", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--exclude-overlapping-stories", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if min(a.seq_len, a.save_every, a.eval_every, a.log_every) < 1:
        p.error("Lengths and intervals must be positive")
    if any(n is not None and n < 1 for n in (a.batch_sequences, a.micro_batch, a.max_epochs, a.pause_after_epoch)):
        p.error("Batch sizes and epoch counts must be positive")
    if a.seq_len > 2048 or a.seed < 0 or a.warmup_steps < 0 or not math.isfinite(a.lr) or a.lr <= 0:
        p.error("Invalid context length, seed, warmup or learning rate")
    return a


@contextmanager
def exclusive_run(out, *, create=True):
    """The OS releases this lock on normal exit and after process death."""
    if create:
        out.mkdir(parents=True, exist_ok=True)
    elif not out.is_dir():
        raise FileNotFoundError(f"No saved run to resume in {out}")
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


def record_pause(out, progress):
    """Report the step only after its complete training state is on disk."""
    record(out, dict(event="paused", step=progress["step"], tokens=progress["tokens"],
                     worker_pid=os.getpid(), worker_announced_at=time.time()))


@contextmanager
def reference_validation(model, *, bf16_training_weights=False):
    """Score the saved working weights with eager arithmetic and an FP32 residual stream."""
    if bf16_training_weights:
        # Independent validation and generation rebuild an FP32 model from the saved working weights.
        model = deepcopy(model).float()
    attention = [(m, m.backend) for m in model.modules() if isinstance(m, (ChannelMixer, RotaryRowAttention))]
    try:
        for m, _ in attention:
            m.backend = "eager"
        yield model
    finally:
        for m, backend in attention:
            m.backend = backend


def reopen_completed_run(out, old_limit, progress):
    if (progress["stop_reason"] != "max_epochs" or progress["epochs_completed"] != old_limit
            or progress["next_block"] != 0):
        raise ValueError("Only a fixed run stopped at its exact epoch budget can be reopened")
    summary = out / "summary.json"
    if summary.is_file():
        finished = read_json(summary)
        if (finished.get("stop_reason") != "max_epochs" or finished.get("step") != progress["step"]
                or finished.get("epochs_completed") != old_limit):
            raise ValueError("Existing summary differs from the completed checkpoint")
        archived = out / f"summary.epoch-{old_limit}.json"
        if archived.exists() and archived.read_bytes() != summary.read_bytes():
            raise ValueError(f"Conflicting historical summary at {archived}")
        summary.replace(archived)
    progress["stop_reason"] = None


def save_resume_settings(out, manifest, signature, micro_batch, step):
    """Commit the batch sizes together so a restart can finish updating the checkpoint."""
    old = manifest["signature"]
    old_micro = manifest.get("micro_batch", 32)
    if old == signature and old_micro == micro_batch:
        return
    if old["max_epochs"] != signature["max_epochs"]:
        manifest.setdefault("epoch_budget_changes", []).append(
            dict(step=step, from_epochs=old["max_epochs"], to_epochs=signature["max_epochs"]))
    if old["batch_sequences"] != signature["batch_sequences"]:
        manifest.setdefault("batch_sequences_changes", []).append(
            dict(step=step, from_batch_sequences=old["batch_sequences"], to_batch_sequences=signature["batch_sequences"]))
    if old_micro != micro_batch:
        manifest.setdefault("initial_micro_batch", old_micro)
        manifest.setdefault("micro_batch_changes", []).append(
            dict(step=step, from_micro_batch=old_micro, to_micro_batch=micro_batch))
    manifest.update(signature=signature, micro_batch=micro_batch)
    durable_json(out / "run.json", manifest)


def training_signature(a, train, overlap, bf16, cpu_optimizer):
    meta = overlap.metadata
    signature = dict(
        format_version=1, variant=WIDE_ROPE, training_mode="story_from_scratch",
        training=file_info(a.train_data), validation=file_info(a.val_data),
        config_sha256=hashlib.sha256((a.model_dir / "config.json").read_bytes()).hexdigest(),
        seq_len=a.seq_len, initialization_seed=a.seed, train_order_seed=train.seed, val_order_seed=1701,
        batch_sequences=a.batch_sequences, lr=a.lr, warmup_steps=a.warmup_steps, max_epochs=a.max_epochs,
        lr_schedule="linear_warmup_then_constant", stop_policy="fixed_epochs", bf16=bf16,
        packing_version=1, story_validation_version=1, validation_protocol="story_only",
        eval_micro_batch=4, story_eval_targets=overlap.targets, validation_filter=EXACT_FILTER,
        story_filter_sha256=meta["mask_sha256"], story_filter_train_sha256=meta["train_sha256"],
        story_filter_val_sha256=meta["validation_sha256"], **WIDE_ROPE_ARCHITECTURE,
    )
    if cpu_optimizer:
        signature.update(optimizer_device="cpu", training_weight_dtype="bfloat16",
                         gradient_accumulation="cpu_fp32_per_microbatch")
    return signature


def run(a):
    manifest = a.out / "run.json"
    latest = a.out / "checkpoint.pt"
    pause_request = a.out / "pause.request"
    if a.resume and not manifest.is_file() and not latest.is_file():
        raise FileNotFoundError(f"No saved run to resume in {a.out}")
    if not a.resume and any(p.exists() for p in (latest, manifest, a.out / "metrics.jsonl")):
        raise FileExistsError(f"{a.out} already contains a run. Use --resume.")
    if a.resume and latest.is_file() and pause_request.is_file():
        progress = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)["progress"]
        if progress["stop_reason"] is None:
            record_pause(a.out, progress)
            return

    device = torch.device(a.device)
    bf16 = a.precision == "bf16" or (a.precision == "auto" and device.type == "cuda")
    if device.type == "cuda" and (not torch.cuda.is_available()
                                  or (bf16 and not torch.cuda.is_bf16_supported())):
        raise RuntimeError("CUDA device does not support the selected precision")

    resume = a.resume and latest.is_file()
    previous_manifest = read_json(manifest) if a.resume and manifest.is_file() else {}
    source = torch.load(latest, map_location="cpu", weights_only=True) if resume else None
    saved = previous_manifest.get("signature", source["signature"] if resume else {})
    cpu_optimizer = a.cpu_optimizer or saved.get("optimizer_device") == "cpu"
    if cpu_optimizer and not bf16:
        raise ValueError("--cpu-optimizer requires BF16; select --precision bf16")
    if a.max_epochs is None:
        a.max_epochs = saved.get("max_epochs", 20)
    if a.max_epochs < saved.get("max_epochs", 0):
        raise ValueError("--max-epochs cannot reduce the saved epoch budget")
    if a.micro_batch is None:
        a.micro_batch = previous_manifest.get("micro_batch", 32)
    if a.batch_sequences is None:
        a.batch_sequences = saved.get("batch_sequences", 32)

    train = StoryBlocks(a.train_data, a.seq_len, a.seed + 200000, pad_to_context=device.type == "cuda")
    story_val = StoryBlocks(a.val_data, a.seq_len, 1701)
    overlap = prepare_validation_overlap(a.train_data, story_val)
    signature = training_signature(a, train, overlap, bf16, cpu_optimizer)
    # Format-1 checkpoints may include a reporting-only reference score in their signature.
    if "story_target_nll" in saved:
        signature["story_target_nll"] = saved["story_target_nll"]

    if a.resume and not resume:
        if saved != signature:
            raise ValueError("Cannot resume initialization with different settings")
        log = a.out / "metrics.jsonl"
        if log.is_file():
            with log.open(encoding="utf-8") as rows:
                if any('"event": "train"' in row for row in rows):
                    raise FileNotFoundError("Training progress exists but checkpoint.pt is missing")
    # A manifest with an initial evaluation but no checkpoint can be recovered by replaying step zero.
    torch.manual_seed(a.seed)
    model = build_model(a)
    if not cpu_optimizer:
        model.to(device)
    if resume:
        previous = source["signature"]
        allowed = dict(previous, max_epochs=a.max_epochs, batch_sequences=a.batch_sequences)
        if saved not in (previous, signature) or allowed != signature or a.max_epochs < previous["max_epochs"]:
            raise ValueError("The run manifest, checkpoint, settings or input data differ")
        if saved != previous and saved["batch_sequences"] != previous["batch_sequences"]:
            # Only the old checkpoint at the exact recorded transition can replay a pending write.
            changes = previous_manifest.get("batch_sequences_changes", [])
            pending = dict(step=source["progress"]["step"], from_batch_sequences=previous["batch_sequences"],
                           to_batch_sequences=saved["batch_sequences"])
            if not changes or changes[-1] != pending:
                raise ValueError("Checkpoint does not match the recorded batch-size transition")
        model.load_state_dict(source["model"])
        p = source["progress"]
    else:
        p = dict(step=0, tokens=0, epochs_completed=0, next_block=0, seconds=0.0, peak_bytes=0,
                 best_epoch=None, best_step=None, best_story_val_nll=None, last_eval=None, stop_reason=None)

    if cpu_optimizer:
        optimizer = CPUOffloadAdamW(model, device, a.lr)
    else:
        optimizer = torch.optim.AdamW([
            {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.1},
            {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
        ], lr=a.lr, betas=(0.9, 0.95), fused=device.type == "cuda")

    def validation():
        with reference_validation(model, bf16_training_weights=cpu_optimizer) as scoring_model:
            return evaluate_packed(scoring_model, story_val, device, bf16, 4, overlap)

    if not previous_manifest:
        previous_manifest = dict(
            signature=source["signature"] if resume else signature,
            targets_per_epoch=train.targets, blocks_per_epoch=train.size,
            micro_batch=a.micro_batch, parameters=sum(x.numel() for x in model.parameters()),
            device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            training_packing=train.stats, validation_packing=story_val.stats, story_filter=overlap.metadata,
        )
        durable_json(manifest, previous_manifest)
    if resume:
        if cpu_optimizer and "fp32_master_weights" not in source["optimizer"]:
            raise ValueError("CPU optimizer checkpoint is missing its FP32 master weights")
        optimizer.load_state_dict(source["optimizer"])
        torch.set_rng_state(source["rng"])
        if device.type == "cuda" and "cuda_rng" in source:
            torch.cuda.set_rng_state(source["cuda_rng"], device)
        del source
        rollback_log(a.out, p["step"])
        if p["best_step"] == p["step"]:
            publish_best(a.out)
        elif p["best_step"] is not None and not (a.out / "best.pt").exists():
            raise FileNotFoundError("Best epoch checkpoint is missing")
        if previous["max_epochs"] < a.max_epochs and p["stop_reason"] is not None:
            reopen_completed_run(a.out, previous["max_epochs"], p)
        save_resume_settings(a.out, previous_manifest, signature, a.micro_batch, p["step"])
        if previous != signature:
            save_checkpoint(a.out, model, optimizer, signature, p, device)
    else:
        rollback_log(a.out, -1)
        result = validation()
        p["last_eval"] = result
        record(a.out, dict(event="init_eval", step=0, tokens=0, **result))
        save_checkpoint(a.out, model, optimizer, signature, p, device)

    mixer = next(m for m in model.modules() if isinstance(m, ChannelMixer))
    row_backend = model.transformer.h[0].attn.backend if device.type == "cuda" and bf16 else "eager"
    record(a.out, dict(event="execution", step=p["step"], tokens=p["tokens"], micro_batch=a.micro_batch,
                       effective_batch=a.batch_sequences, channel_backend=mixer.backend,
                       row_training_backend=row_backend,
                       triton_recompute_q=mixer.recompute_q, validation_backend="eager", resumed=resume,
                       pause_control="checkpoint_v1", worker_pid=os.getpid(), worker_announced_at=time.time(),
                       validation_protocol="story_only", story_eval_targets=overlap.targets, eval_micro_batch=4,
                       validation_filter=EXACT_FILTER, story_filter_sha256=overlap.metadata["mask_sha256"]))
    last_saved_step = p["step"]
    while not p["stop_reason"]:
        if a.pause_after_epoch is not None and p["epochs_completed"] >= a.pause_after_epoch:
            print(f"Paused with {p['epochs_completed']} complete epochs at step {p['step']}.", flush=True)
            return
        epoch = p["epochs_completed"] + 1
        order = train.order(epoch - 1)
        while p["next_block"] < train.size:
            # Check between complete updates, after any validation and best-checkpoint publication.
            # The controller clears this marker only when the user requests resume.
            if pause_request.is_file():
                if p["step"] != last_saved_step:
                    save_checkpoint(a.out, model, optimizer, signature, p, device)
                record_pause(a.out, p)
                return
            model.train()
            blocks = order[p["next_block"]:p["next_block"] + a.batch_sequences]
            count = train.count(blocks)
            step = p["step"] + 1
            fraction = min(1.0, step / a.warmup_steps) if a.warmup_steps else 1.0
            lr = fraction * a.lr
            for group in optimizer.param_groups:
                group["lr"] = lr
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device)
            for inputs, targets in train.batches(blocks, a.micro_batch, device):
                loss = packed_loss(model, inputs, targets, device, bf16)
                (loss / count).backward()
                if cpu_optimizer:
                    optimizer.collect_gradients()
                total_loss += loss.detach()
            if cpu_optimizer:
                norm = optimizer.clip_and_step(1.0)
            else:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            step_peak = None
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                step_peak = torch.cuda.max_memory_allocated(device)
                p["peak_bytes"] = max(p["peak_bytes"], step_peak)
            p.update(step=step, next_block=p["next_block"] + len(blocks), tokens=p["tokens"] + count,
                     seconds=p["seconds"] + (time.perf_counter() - start))
            end = p["next_block"] == train.size
            if step == 1 or end or step % a.log_every == 0:
                record(a.out, dict(event="train", epoch=epoch, step=step, tokens=p["tokens"],
                                   epoch_targets=p["tokens"] - (epoch - 1) * train.targets,
                                   seconds=p["seconds"], tokens_per_sec=p["tokens"] / p["seconds"],
                                   peak_bytes=p["peak_bytes"], step_peak_bytes=step_peak, train_nll=total_loss.item()/count,
                                   grad_norm=norm.item(), lr=lr))
            is_best = False
            if end or step % a.eval_every == 0:
                result = validation()
                p["last_eval"] = result
                if end:
                    if p["tokens"] != epoch * train.targets:
                        raise RuntimeError("Epoch target accounting mismatch")
                    p.update(epochs_completed=epoch, next_block=0)
                    score = result["story_val_nll"]
                    is_best = p["best_story_val_nll"] is None or score < p["best_story_val_nll"]
                    if is_best:
                        p.update(best_epoch=epoch, best_step=step, best_story_val_nll=score)
                    if epoch >= a.max_epochs:
                        p["stop_reason"] = "max_epochs"
                record(a.out, dict(event="epoch_eval" if end else "eval", epoch=epoch, step=step,
                                   tokens=p["tokens"],
                                   stop_reason=p["stop_reason"],
                                   **result))
            if end or step % a.save_every == 0:
                save_checkpoint(a.out, model, optimizer, signature, p, device)
                last_saved_step = p["step"]
                if is_best:
                    publish_best(a.out)
            if end:
                break

    summary = dict(**p, **p["last_eval"], best_story_val_ppl=math.exp(p["best_story_val_nll"]),
                   cumulative_tokens=p["tokens"], targets_per_epoch=train.targets,
                   tokens_per_sec=p["tokens"] / p["seconds"])
    durable_json(a.out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    args = parse_args()
    with exclusive_run(args.out, create=not args.resume):
        run(args)
