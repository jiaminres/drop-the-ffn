"""Download the pinned corpus, training configuration, tokenizer and official comparison weights."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import os
from pathlib import Path
import time

import httpx


ROOT = Path(__file__).resolve().parent / "assets"
CONFIG_REV = "52dabea9997faf578489d619249616926e54ed18"
REFERENCE_REV = "f9cb5b1e9f9664843c179b9f7115d610c6df1be0"
DATA_REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
ENDPOINTS = ("https://huggingface.co", "https://hf-mirror.com")
TOKENIZER = (2107652, "f6ed3d307010c244c22aeffbde05f419cf277c23e64cf98b673cac5449cfeff5")
FILES = {
    "model/config.json": (1161, "a35a45b75a087a859ba85369a7721a229813810c6c8059641fe753e7b53aeed1"),
    "model/tokenizer.json": TOKENIZER,
    "model_2layers_33m/config.json": (1080, "41f0a4379377483f1577e52137bcc1acdae5677b1cc50b8a4e85f26dad50ee91"),
    "model_2layers_33m/tokenizer.json": TOKENIZER,
    "model_2layers_33m/pytorch_model.bin": (323394263, "b75ab0c9fbac45c194f14751616514c86dea23dd380891f5135a3adb664bbb43"),
    "data/TinyStories-train.txt": (1924281556, "c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f"),
    "data/TinyStories-valid.txt": (19447282, "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4"),
}


def verified(path, relative):
    size, digest = FILES[relative]
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def probe(endpoint, client):
    """Measure time to the first 256 KiB of real corpus bytes, including connection setup."""
    url = f"{endpoint}/datasets/roneneldan/TinyStories/resolve/{DATA_REV}/TinyStories-valid.txt"
    start = time.monotonic()
    try:
        with client.stream("GET", url, headers={"Range": "bytes=0-262143"}, timeout=8) as response:
            response.raise_for_status()
            if "html" in response.headers.get("content-type", "").lower():
                raise ValueError("received an HTML page instead of the corpus")
            size = 0
            for chunk in response.iter_bytes(chunk_size=32768):
                size += len(chunk)
                if size >= 262144:
                    break
            if size < 262144:
                raise ValueError("incomplete speed sample")
        elapsed = time.monotonic() - start
        print(f"{endpoint}: 256 KiB in {elapsed:.2f}s", flush=True)
        return elapsed
    except (OSError, ValueError, httpx.HTTPError) as exc:
        print(f"{endpoint}: probe failed ({type(exc).__name__}: {str(exc).split('?')[0][:180]})", flush=True)
        return float("inf")


def direct_download(client, url, relative):
    """Resume a pinned file in 4 MiB ranges and publish it only after a full hash check."""
    from filelock import FileLock

    target = ROOT / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    size = FILES[relative][0]
    with FileLock(str(part) + ".lock"):
        if verified(target, relative):
            return
        if part.exists() and part.stat().st_size > size:
            part.unlink()
        with part.open("ab") as stream:
            while stream.tell() < size:
                start = stream.tell()
                end = min(start + (4 << 20), size) - 1
                # A distinct URL per byte range also works with caching mirrors.
                with client.stream("GET", url, params={"range_start": start, "range_end": end},
                                   headers={"Range": f"bytes={start}-{end}"}) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        if response.headers.get("content-range") != f"bytes {start}-{end}/{size}":
                            raise ValueError(f"Unexpected Content-Range for {relative}")
                        limit = end + 1
                    elif response.status_code == 200:
                        # Some servers ignore Range. Safely restart with the full entity.
                        stream.seek(0)
                        stream.truncate()
                        limit = size
                    else:
                        raise ValueError(f"Unexpected status {response.status_code} for {relative}")
                    for chunk in response.iter_bytes(chunk_size=1 << 18):
                        if stream.tell() + len(chunk) > limit:
                            raise ValueError(f"Oversized response for {relative}")
                        stream.write(chunk)
                    if stream.tell() != limit:
                        raise ValueError(f"Incomplete response for {relative}")
        if not verified(part, relative):
            part.unlink()
            raise ValueError(f"SHA-256 mismatch for {relative}")
        os.replace(part, target)


def fetch(args, client, missing):
    endpoints = (args.endpoint,) if args.endpoint else ENDPOINTS
    if len(endpoints) > 1 and not args.inference_only:
        with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
            probes = list(pool.map(lambda endpoint: probe(endpoint, client), endpoints))
        endpoints = sorted(endpoints, key=dict(zip(endpoints, probes)).get)
    repos = [
        # These two small files define the tokenizer and initialization template for the trained model.
        ("roneneldan/TinyStories-28M", "model", CONFIG_REV, "model"),
        ("roneneldan/TinyStories-2Layers-33M", "model", REFERENCE_REV, "model_2layers_33m"),
        ("roneneldan/TinyStories", "dataset", DATA_REV, "data"),
    ]
    for repo, kind, rev, folder in repos:
        pending = [f for f in missing if f.startswith(folder + "/")]
        if not pending:
            continue
        for endpoint in endpoints:
            if not (args.direct or args.no_proxy):
                from huggingface_hub import snapshot_download

                print(f"Fetching {repo} via Hub at {endpoint}", flush=True)
                try:
                    snapshot_download(repo, repo_type=kind, revision=rev, endpoint=endpoint,
                                      local_dir=ROOT/folder, allow_patterns=[Path(f).name for f in pending],
                                      token=False, max_workers=4, etag_timeout=10)
                except Exception as exc:
                    print(f"Hub download failed ({type(exc).__name__}); checking remaining files", flush=True)
                pending = [f for f in pending if not verified(ROOT/f, f)]
            for relative in pending.copy():
                url_repo = "datasets/" + repo if kind == "dataset" else repo
                url = f"{endpoint}/{url_repo}/resolve/{rev}/{Path(relative).name}"
                print(f"Fetching {relative} via HTTP at {endpoint}", flush=True)
                try:
                    direct_download(client, url, relative)
                    pending.remove(relative)
                except (OSError, ValueError, httpx.HTTPError) as exc:
                    print(f"HTTP download failed for {relative} ({type(exc).__name__})", flush=True)
            if not pending:
                break
        if pending:
            raise SystemExit(f"Could not verify {', '.join(pending)}. Rerun to resume partial downloads.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", choices=ENDPOINTS, help="Use only this host; default probes both")
    parser.add_argument("--direct", action="store_true", help="Skip the Hub client and use HTTP ranges")
    parser.add_argument("--no-proxy", action="store_true", help="Use direct HTTP with environment proxies disabled")
    parser.add_argument("--verify-only", action="store_true", help="Check all local files offline")
    parser.add_argument("--inference-only", action="store_true",
                        help="Prepare only the configuration and tokenizer needed with the release weights")
    args = parser.parse_args()
    required = ("model/config.json", "model/tokenizer.json") if args.inference_only else FILES
    missing = [f for f in required if not verified(ROOT/f, f)]
    if missing and args.verify_only:
        raise SystemExit("Missing or invalid: " + ", ".join(missing))
    if missing:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        with httpx.Client(follow_redirects=True, trust_env=not args.no_proxy, timeout=30,
                          headers={"Accept-Encoding": "identity"}) as client:
            fetch(args, client, missing)
    print(f"Verified all {len(required)} requested TinyStories files.", flush=True)


if __name__ == "__main__":
    main()
