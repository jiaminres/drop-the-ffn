"""Score a fixed validation corpus in story-aligned causal blocks."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoModelForCausalLM

from channel_mixer import ChannelMixer
from rotary_row_attention import RotaryRowAttention
from download_assets import FILES, REFERENCE_REV, TOKENIZER, verified
from train_experiment import WIDE_ROPE, build_model, durable_json
from story_packing import EOS_ID, IGNORE_INDEX, StoryBlocks


EXACT_FILTER = "exclude_exact_train_matches"
OFFICIAL_MODEL = "roneneldan/TinyStories-2Layers-33M"


@dataclass(frozen=True)
class ValidationOverlap:
    """True entries flag validation token positions belonging to a matched story."""

    excluded: np.ndarray
    targets: int
    metadata: dict


def _story_ranges(ids):
    """Yield half-open token ranges including each story's closing EOS."""
    if len(ids) == 0 or ids[-1] != EOS_ID:
        raise ValueError("Story overlap requires a stream ending in EOS")
    start = 0
    for offset in range(0, len(ids), 4 << 20):
        chunk = ids[offset:offset + (4 << 20)]
        for end in (np.flatnonzero(chunk == EOS_ID) + offset + 1).tolist():
            yield start, end
            start = end


def prepare_validation_overlap(train_path, val_data):
    """Match exact complete uint16 token strings, including EOS, in the full training stream."""
    train = np.memmap(train_path, mode="r", dtype="<u2")
    train_bytes = memoryview(train).cast("B")
    val_bytes = memoryview(val_data.ids).cast("B")
    ranges = list(_story_ranges(val_data.ids))
    candidates = {}
    for story_id, (start, end) in enumerate(ranges):
        body = bytes(val_bytes[2 * start:2 * end])
        candidates.setdefault(body, []).append(story_id)

    # Keep only validation stories in the dictionary. Exact byte equality
    # resolves hash collisions. One match excludes all validation copies.
    matched = []
    train_count = 0
    for start, end in _story_ranges(train):
        train_count += 1
        body = bytes(train_bytes[2 * start:2 * end])
        matches = candidates.pop(body, None)
        if matches is not None:
            matched.extend(matches)
    matched.sort()
    excluded = np.zeros(len(val_data.ids), dtype=np.bool_)
    for story_id in matched:
        start, end = ranges[story_id]
        excluded[start:end] = True
    # Flat position 0 is an input only. Every subsequent position, including
    # a story's final EOS or a new story's first token, is scored exactly once.
    matched_targets = int(excluded[1:].sum())
    retained = val_data.targets - matched_targets
    excluded.flags.writeable = False
    metadata = dict(protocol="exclude_exact_training_stories_v1",
                    train_sha256=hashlib.sha256(train_bytes).hexdigest(),
                    validation_sha256=hashlib.sha256(val_bytes).hexdigest(),
                    mask_sha256=hashlib.sha256(excluded).hexdigest(),
                    train_stories=train_count, validation_stories=len(ranges),
                    exactly_matched_stories=len(matched), unmatched_stories=len(ranges) - len(matched),
                    validation_targets=val_data.targets, matched_targets=matched_targets,
                    unmatched_targets=retained, matched_story_ids_1based=[i + 1 for i in matched])
    return ValidationOverlap(excluded, retained, metadata)


def packed_loss(model, inputs, labels, device, bf16):
    # Padding is on the right. The causal mask prevents it from reaching real inputs.
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(input_ids=inputs, use_cache=False).logits
        return F.cross_entropy(logits.flatten(0, 1).float(), labels.reshape(-1),
                               reduction="sum", ignore_index=-100)


@torch.no_grad()
def evaluate_packed(model, data, device, bf16, micro_batch, overlap):
    model.eval()
    targets = overlap.targets
    if targets < 1:
        raise ValueError("There are no retained next-token validation targets")
    if hashlib.sha256(data.ids).hexdigest() != overlap.metadata["validation_sha256"]:
        raise ValueError("The overlap filter belongs to a different validation stream")
    total = torch.zeros((), device=device, dtype=torch.float64)
    for batch_id, (inputs, labels) in enumerate(data.batches(np.arange(data.size), micro_batch, device)):
        first = batch_id * micro_batch
        starts = data.starts[first:first + len(labels)]
        positions = starts[:, None] + 1 + np.arange(labels.shape[1])
        # Existing padding labels already carry IGNORE_INDEX, including
        # right padding that would index past the end of the corpus.
        flags = overlap.excluded[np.minimum(positions, len(overlap.excluded) - 1)]
        labels = labels.masked_fill(torch.from_numpy(flags).to(device), IGNORE_INDEX)
        total += packed_loss(model, inputs, labels, device, bf16)
    nll = total.item() / targets
    if not math.isfinite(nll):
        raise FloatingPointError("Nonfinite story-aligned validation loss")
    return dict(story_val_nll=nll, story_val_ppl=math.exp(nll), story_eval_targets=targets,
                validation_filter=EXACT_FILTER, story_filter_sha256=overlap.metadata["mask_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--official", action="store_true", help=f"Score the released {OFFICIAL_MODEL}")
    source.add_argument("--checkpoint", type=Path, help="Score the 256-slot model")
    parser.add_argument("--model-dir", type=Path, help="Local config and tokenizer, or official model directory")
    parser.add_argument("--val-data", type=Path, default=Path("assets/processed/valid.bin"))
    parser.add_argument("--train-data", type=Path, default=Path("assets/processed_full/train.bin"))
    parser.add_argument("--exclude-overlapping-stories", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--threads", type=int, default=6, help="CPU intra-op threads")
    parser.add_argument("--micro-batch", type=int, default=4)
    a = parser.parse_args()
    if min(a.micro_batch, a.threads) < 1:
        parser.error("Batch size and thread count must be positive")
    if a.model_dir is None:
        a.model_dir = Path("assets/model_2layers_33m" if a.official else "assets/model")
    dev = torch.device(a.device)
    bf16 = a.precision == "bf16"
    if dev.type == "cuda" and (not torch.cuda.is_available() or (bf16 and not torch.cuda.is_bf16_supported())):
        parser.error("CUDA device does not support the selected precision")
    torch.set_num_threads(a.threads)
    tokenizer_sha = hashlib.sha256((a.model_dir / "tokenizer.json").read_bytes()).hexdigest()
    if tokenizer_sha != TOKENIZER[1]:
        raise ValueError("Tokenizer does not match the vocabulary used to encode the validation stream")
    info = dict(context_length=512, micro_batch=a.micro_batch, bf16=bf16, device=dev.type,
                attention_backend="eager", tokenizer_sha256=tokenizer_sha)
    if a.official:
        for name in ("config.json", "pytorch_model.bin"):
            if not verified(a.model_dir / name, "model_2layers_33m/" + name):
                raise ValueError(f"{name} differs from {OFFICIAL_MODEL} at {REFERENCE_REV}")
        model = AutoModelForCausalLM.from_pretrained(
            a.model_dir, local_files_only=True, attn_implementation="eager")
        info.update(model=OFFICIAL_MODEL, revision=REFERENCE_REV,
                    weights_sha256=FILES["model_2layers_33m/pytorch_model.bin"][1])
    else:
        payload = torch.load(a.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        conf = hashlib.sha256((a.model_dir / "config.json").read_bytes()).hexdigest()
        if payload["signature"]["variant"] != WIDE_ROPE or payload["signature"]["config_sha256"] != conf:
            raise ValueError("Unexpected checkpoint architecture or configuration")
        a.variant = WIDE_ROPE
        model = build_model(a)
        model.load_state_dict(payload["model"], strict=True)
        info.update(model=WIDE_ROPE, checkpoint=a.checkpoint.name, step=payload["progress"]["step"],
                    epochs_completed=payload["progress"].get("epochs_completed"))
        del payload
        # Use the same arithmetic as the training run's periodic validation.
        for module in model.modules():
            if isinstance(module, (ChannelMixer, RotaryRowAttention)):
                module.backend = "eager"
    info.update(parameters=sum(p.numel() for p in model.parameters()), weight_dtype=str(model.dtype))
    data = StoryBlocks(a.val_data, 512, 1701)
    overlap = prepare_validation_overlap(a.train_data, data)
    info.update(validation_sha256=overlap.metadata["validation_sha256"], story_filter=overlap.metadata)
    info.update(evaluate_packed(model.to(dev), data, dev, bf16, a.micro_batch, overlap))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    durable_json(a.out, info)
    print(json.dumps({key: info[key] for key in ("model", "parameters", "story_eval_targets",
                                                "story_val_nll", "story_val_ppl")}), flush=True)


if __name__ == "__main__":
    main()
