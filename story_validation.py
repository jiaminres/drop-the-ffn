"""Score a fixed validation corpus in story-aligned causal blocks."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_experiment import build_model, durable_json


def packed_loss(model, inputs, labels, device, bf16):
    # Padding is on the right. The causal mask prevents it from reaching real inputs.
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(input_ids=inputs, use_cache=False).logits
        return F.cross_entropy(logits.flatten(0, 1).float(), labels.reshape(-1),
                               reduction="sum", ignore_index=-100)


@torch.no_grad()
def evaluate_packed(model, data, device, bf16, micro_batch):
    model.eval()
    total = torch.zeros((), device=device, dtype=torch.float64)
    for inputs, labels in data.batches(np.arange(data.size), micro_batch, device):
        total += packed_loss(model, inputs, labels, device, bf16)
    nll = total.item() / data.targets
    if not math.isfinite(nll):
        raise FloatingPointError("Nonfinite story-aligned validation loss")
    return dict(story_val_nll=nll, story_val_ppl=math.exp(nll), story_eval_targets=data.targets)


def main():
    from story_packing import StoryBlocks

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--official", action="store_true")
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("assets/model"))
    parser.add_argument("--val-data", type=Path, default=Path("assets/processed/valid.bin"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--micro-batch", type=int, default=4)
    a = parser.parse_args()
    if a.micro_batch < 1:
        parser.error("micro-batch must be positive")
    dev = torch.device(a.device)
    bf16 = dev.type == "cuda"
    a.variant = "pretrained" if a.official else "dynamic"
    info = dict(variant=a.variant, seq_len=512, micro_batch=a.micro_batch, bf16=bf16,
                validation_sha256=hashlib.sha256(a.val_data.read_bytes()).hexdigest())
    if a.checkpoint:
        payload = torch.load(a.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        conf = hashlib.sha256((a.model_dir / "config.json").read_bytes()).hexdigest()
        if payload["signature"]["variant"] not in ("dynamic", "dynamic_global54") or payload["signature"]["config_sha256"] != conf:
            raise ValueError("Unexpected checkpoint architecture or configuration")
        a.variant = info["variant"] = payload["signature"]["variant"]
        model = build_model(a)
        model.load_state_dict(payload["model"], strict=True)
        info.update(checkpoint=a.checkpoint.name, step=payload["progress"]["step"],
                    epochs_completed=payload["progress"].get("epochs_completed"))
        del payload
    else:
        model = build_model(a)
    data = StoryBlocks(a.val_data, 512, 1701)
    info.update(evaluate_packed(model.to(dev), data, dev, bf16, a.micro_batch))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    durable_json(a.out, info)
    print(info, flush=True)


if __name__ == "__main__":
    main()
