"""Build reproducible, little-endian uint16 TinyStories token streams."""

import argparse
from contextlib import closing
import hashlib
import json
from itertools import islice
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer


ASSETS = Path(__file__).resolve().parent / "assets"
EOS = "<|endoftext|>"
MARKER = EOS.encode("ascii")
# Hugging Face LFS pointers for the original two text files (not the V2 corpus).
SOURCES = {
    "train": (1924281556, "c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f"),
    "valid": (19447282, "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source(path, split, prefix_manifest):
    full_size, expected_digest = SOURCES[split]
    size = path.stat().st_size
    info = {"file": path.name, "bytes": size, "complete": prefix_manifest is None}
    if prefix_manifest is not None:
        receipt = json.loads(prefix_manifest.read_text(encoding="utf-8-sig"))
        url_pattern = r"https://huggingface\.co/datasets/roneneldan/TinyStories/resolve/[0-9a-f]{40}/TinyStories-train\.txt"
        if not re.fullmatch(url_pattern, receipt["url"]):
            raise ValueError(f"Unexpected dataset or unpinned training prefix URL: {receipt['url']}")
        if not 0 < size < full_size or receipt["content_range"] != f"bytes 0-{size - 1}/{full_size}":
            raise ValueError("Training prefix byte range does not match its actual file length.")
        expected_digest = receipt["sha256"]
        info.update(url=receipt["url"], content_range=receipt["content_range"])
    elif size != full_size:
        raise ValueError(f"{path} is {size:,} bytes; expected the complete original {full_size:,}-byte file.")
    if sha256(path) != expected_digest:
        raise ValueError(f"SHA-256 mismatch for {path}.")
    info["sha256"] = expected_digest
    return info


def iter_stories(path, complete):
    # Join text across physical lines. A ranged download may end mid-UTF-8
    # character, so decode only after the story delimiter has been seen.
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
    if complete and story.strip():
        yield story.strip().decode("utf-8")


def write_split(source, target, tokenizer, eos_id, limit, complete, vocab_size):
    written = stories = 0
    digest = hashlib.sha256()
    with target.open("xb") as output, closing(iter_stories(source, complete)) as texts:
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
    for split in SOURCES:
        recorded = meta["splits"][split]
        path = output / f"{split}.bin"
        if path.stat().st_size != recorded["tokens"] * 2 or sha256(path) != recorded["sha256"]:
            raise ValueError(f"Existing token file fails integrity checks: {path}")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ASSETS / "model")
    parser.add_argument("--data-dir", type=Path, default=ASSETS / "data")
    parser.add_argument("--output-dir", type=Path, default=ASSETS / "processed")
    parser.add_argument("--train-tokens", type=int, default=21_000_000, help="Minimum tokens, rounded up to a story boundary; 0 selects all stories.")
    parser.add_argument("--valid-tokens", type=int, default=262_144, help="Minimum number of tokens from the start of the fixed validation split; 0 selects all.")
    parser.add_argument("--train-prefix-manifest", type=Path, help="Receipt for an intentional byte-range download: pinned url, content_range and sha256.")
    args = parser.parse_args()
    limits = {"train": args.train_tokens, "valid": args.valid_tokens}
    if min(limits.values()) < 0:
        parser.error("Token limits must be nonnegative.")

    paths = {split: args.data_dir / f"TinyStories-{split}.txt" for split in SOURCES}
    sources = {split: verify_source(path, split, args.train_prefix_manifest if split == "train" else None)
               for split, path in paths.items()}
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    tokenizer_file = args.model_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    eos_id = tokenizer.token_to_id(EOS)
    vocab_size = config["vocab_size"]
    if eos_id != config["eos_token_id"] or eos_id != 50256 or vocab_size != 50257:
        raise ValueError("Expected the TinyStories-28M tokenizer and matching GPT-Neo model configuration.")

    settings = {
        "format_version": 1,
        "dtype": "<u2",
        "vocab_size": vocab_size,
        "eos_token_id": eos_id,
        "tokenizer_sha256": sha256(tokenizer_file),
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
            for split in SOURCES:
                print(f"Encoding {split}...", flush=True)
                splits[split] = write_split(paths[split], stage / f"{split}.bin", tokenizer, eos_id,
                                            limits[split], sources[split]["complete"], vocab_size)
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
    for split, info in meta["splits"].items():
        print(f"{split}: {info['tokens']:,} tokens, {info['stories']:,} stories, {info['sha256']}")


if __name__ == "__main__":
    main()
