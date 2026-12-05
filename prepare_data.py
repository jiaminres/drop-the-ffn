"""Build reproducible, little-endian uint16 TinyStories token streams."""

import argparse
from contextlib import closing
import hashlib
import json
from itertools import islice
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer

from download_assets import FILES, TOKENIZER


ASSETS = Path(__file__).resolve().parent / "assets"
DEFAULT_OUTPUT = ASSETS / "processed_full"
EOS = "<|endoftext|>"
MARKER = EOS.encode("ascii")
VALIDATION_TOKENS = 262_144


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_source(path):
    full_size, expected_digest = FILES["data/" + path.name]
    size = path.stat().st_size
    if size != full_size:
        raise ValueError(f"{path} is {size:,} bytes; expected the complete original {full_size:,}-byte file.")
    if sha256(path) != expected_digest:
        raise ValueError(f"SHA-256 mismatch for {path}.")
    return {"file": path.name, "bytes": size, "complete": True, "sha256": expected_digest}


def iter_stories(path):
    # A whole story can span multiple physical lines.
    story = bytearray()
    with path.open("rb") as stream:
        for line in stream:
            pieces = line.split(MARKER)
            for piece in pieces[:-1]:
                story.extend(piece)
                body = story.strip()
                if body:
                    yield body.decode("utf-8")
                story.clear()
            story.extend(pieces[-1])
    if story.strip():
        yield story.strip().decode("utf-8")


def write_split(source, target, tokenizer, eos_id, limit, vocab_size):
    written = stories = 0
    digest = hashlib.sha256()
    with target.open("xb") as output, closing(iter_stories(source)) as texts:
        while (batch := list(islice(texts, 256))):
            token_ids = []
            for encoding in tokenizer.encode_batch(batch, add_special_tokens=False):
                token_ids.extend(encoding.ids)
                token_ids.append(eos_id)
                stories += 1
                if limit and written + len(token_ids) >= limit:
                    break
            values = np.asarray(token_ids, dtype=np.int64)
            if values.min() < 0 or values.max() >= vocab_size:
                raise ValueError(f"Out-of-vocabulary token in {source}.")
            chunk = values.astype("<u2").tobytes()
            output.write(chunk)
            digest.update(chunk)
            written += len(token_ids)
            if limit and written >= limit:
                break
    if not stories or written < limit:
        raise ValueError(f"{source}: found {written:,} usable tokens; requested {limit:,}.")
    return {"stories": stories, "tokens": written, "bytes": written * 2, "sha256": digest.hexdigest()}


def verify_existing(output, settings):
    meta = json.loads((output / "meta.json").read_text(encoding="utf-8"))
    if any(meta.get(key) != value for key, value in settings.items()):
        raise ValueError(f"Inputs or preparation settings differ from {output}/meta.json. Choose another --output-dir.")
    for split in ("train", "valid"):
        recorded = meta["splits"][split]
        path = output / f"{split}.bin"
        if path.stat().st_size != recorded["tokens"] * 2 or sha256(path) != recorded["sha256"]:
            raise ValueError(f"Existing token file fails integrity checks: {path}")
    return meta


def publish_validation(source, destination, digest):
    """Publish the verified validation stream at the path used by the trainer and evaluator."""
    if destination.exists():
        if sha256(destination) != digest:
            raise ValueError(f"Existing validation stream differs from the prepared split: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "valid.bin"
        shutil.copyfile(source, staged)
        staged.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ASSETS / "model")
    parser.add_argument("--data-dir", type=Path, default=ASSETS / "data")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Destination for train.bin, valid.bin and meta.json")
    args = parser.parse_args()
    limits = {"train": 0, "valid": VALIDATION_TOKENS}
    paths = {split: args.data_dir / f"TinyStories-{split}.txt" for split in limits}
    sources = {split: verify_source(path) for split, path in paths.items()}
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    tokenizer_file = args.model_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    eos_id = tokenizer.token_to_id(EOS)
    vocab_size = config["vocab_size"]
    tokenizer_hash = sha256(tokenizer_file)
    if tokenizer_hash != TOKENIZER[1] or eos_id != config["eos_token_id"] or eos_id != 50256 or vocab_size != 50257:
        raise ValueError("Expected the pinned TinyStories tokenizer and its matching GPT-Neo vocabulary.")

    settings = {
        "format_version": 1,
        "dtype": "<u2",
        "vocab_size": vocab_size,
        "eos_token_id": eos_id,
        "tokenizer_sha256": tokenizer_hash,
        "sources": sources,
        "minimum_tokens": limits,
        "packing": "UTF-8 stories in source order; strip outer ASCII whitespace, preserve internal line breaks, append one EOS per nonempty story. No padding or truncation.",
    }
    output = args.output_dir
    if (output / "meta.json").is_file():
        meta = verify_existing(output, settings)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
            stage = Path(temp) / "ready"
            stage.mkdir()
            splits = {}
            for split in paths:
                print(f"Encoding {split}...", flush=True)
                splits[split] = write_split(paths[split], stage / f"{split}.bin", tokenizer, eos_id,
                                            limits[split], vocab_size)
            meta = {**settings, "splits": splits}
            (stage / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            if output.is_dir() and not any(output.iterdir()):
                output.rmdir()
            try:
                stage.rename(output)
            except OSError:
                if not (output / "meta.json").is_file():
                    raise
                meta = verify_existing(output, settings)
    if output.resolve() == DEFAULT_OUTPUT:
        publish_validation(output/"valid.bin", ASSETS/"processed"/"valid.bin", meta["splits"]["valid"]["sha256"])
    for split, info in meta["splits"].items():
        print(f"{split}: {info['tokens']:,} tokens, {info['stories']:,} stories, {info['sha256']}")


if __name__ == "__main__":
    main()
