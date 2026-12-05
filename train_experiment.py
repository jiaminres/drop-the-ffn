"""Build the 256-slot column-attention model and persist its training state."""

import json
import os

import torch
from transformers import GPTNeoConfig

from channel_mixer import ChannelMixer
from rotary_row_attention import build_global_rope_model


WIDE_ROPE = "dynamic_global54_sharedv_256_rope"
WIDE_ROPE_ARCHITECTURE = dict(
    qk_width=54, local_group_width=64, key_input_width=512, key_vectors_per_token=256,
    query_groups_per_key_set=8, value_input_width=512, value_scalars_per_token=256,
    query_groups_per_value_set=8, queries_per_group=256, output_projection_input=2048,
    residual_width=512, row_attention="global_causal", row_attention_layers=8,
    row_position_encoding="rope", rope_theta=10_000.0, row_rotary_dim=32,
)


def build_model(args):
    config = GPTNeoConfig.from_pretrained(args.model_dir, local_files_only=True)
    if (config.num_layers, config.hidden_size, config.num_heads) != (8, 512, 16):
        raise ValueError("The model requires 8 layers, 512 hidden features and 16 attention heads")
    config.use_cache = False
    model = build_global_rope_model(config)
    for block in model.transformer.h:
        block.mlp = ChannelMixer()
    return model


def durable_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(temp, path)


def record(out, obj):
    line = json.dumps(obj, allow_nan=False)
    with (out / "metrics.jsonl").open("a", encoding="utf-8") as file:
        file.write(line + "\n")
    print(line, flush=True)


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
