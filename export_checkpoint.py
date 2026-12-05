"""Export inference weights from a saved 256-slot training checkpoint."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from train_experiment import WIDE_ROPE


def export_checkpoint(checkpoint, output):
    checkpoint = checkpoint.resolve(strict=True)
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        snapshot = Path(staging) / "source.pt"
        # The trainer atomically replaces checkpoint.pt. Pin one generation before reading it.
        try:
            os.link(checkpoint, snapshot)
        except OSError:
            shutil.copyfile(checkpoint, snapshot)
        source = torch.load(snapshot, map_location="cpu", mmap=True, weights_only=True)
        signature = {key: source["signature"][key] for key in ("variant", "config_sha256")}
        if signature["variant"] != WIDE_ROPE:
            raise ValueError(f"Expected the {WIDE_ROPE} model")
        progress = {key: source["progress"][key] for key in ("step", "epochs_completed", "next_block", "tokens")}
        progress["pilot_tokens"] = source["progress"].get("pilot_tokens", 0)
        model = source["model"]
        # PyTorch includes the serialized file's basename inside its ZIP archive.
        export_dir = Path(staging) / "export"
        export_dir.mkdir()
        temporary_output = export_dir / output.name
        torch.save({"model": model, "signature": signature, "progress": progress}, temporary_output)
        verify_weights(temporary_output, model)
        del model, source
        with temporary_output.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        # Publish only complete files, including when two exporters choose the same name.
        if os.name == "nt":
            os.rename(temporary_output, output)
        else:
            os.link(temporary_output, output)
    return digest


def verify_weights(path, expected):
    weights = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["model"]
    if weights["transformer.wte.weight"].data_ptr() != weights["lm_head.weight"].data_ptr():
        raise ValueError("Exported embedding and output weights must share storage")
    if weights.keys() != expected.keys():
        raise ValueError("Exported weight names differ from the source")
    for name, tensor in weights.items():
        source = expected[name]
        if (tensor.dtype != source.dtype or tensor.shape != source.shape or
                not torch.equal(tensor.contiguous().reshape(-1).view(torch.uint8),
                                source.contiguous().reshape(-1).view(torch.uint8))):
            raise ValueError(f"Exported tensor differs from the source: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Source training checkpoint")
    parser.add_argument("--out", required=True, type=Path, help="New inference weights file")
    args = parser.parse_args()
    print(f"{export_checkpoint(args.checkpoint, args.out)}  {args.out.name}")
