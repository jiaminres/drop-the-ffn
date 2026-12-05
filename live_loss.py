"""Serve an auto-updating view of a training metrics.jsonl file on the LAN."""

import argparse
import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
DEFAULT_LOG = ROOT / "runs/dynamic_global54_sharedv_256_rope_story20/metrics.jsonl"


class LossLog:
    def __init__(self, path):
        self.path = path
        self.lock = Lock()
        self.reset()

    def reset(self):
        self.identity = None
        self.offset = 0
        self.generation = uuid4().hex
        self.train = []
        self.validation = []
        self.updated_at = None

    def add_record(self, line):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            return
        if not isinstance(row, dict):
            return
        event = row.get("event")
        if event == "train":
            points, value = self.train, row.get("train_nll")
        elif (event in ("init_eval", "eval", "epoch_eval")
              and row.get("validation_filter") == "exclude_exact_train_matches"):
            points, value = self.validation, row.get("story_val_nll")
        else:
            return
        step = row.get("step")
        if type(step) is not int or step < 0 or type(value) not in (int, float) or not math.isfinite(value):
            return
        if points and step <= points[-1][0]:
            # A replay or a revised evaluation can supersede an already displayed point.
            while points and step <= points[-1][0]:
                points.pop()
            self.generation = uuid4().hex
        points.append((step, value))

    def refresh(self):
        try:
            stream = self.path.open("rb")
        except FileNotFoundError:
            if self.identity is not None:
                self.reset()
            return
        with stream:
            stat = os.fstat(stream.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if self.identity != identity or stat.st_size < self.offset:
                self.reset()
            self.identity = identity
            self.updated_at = stat.st_mtime
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # Retry an in-progress append at the same offset on the next poll.
                self.add_record(line)
                self.offset += len(line)

    def snapshot(self, cursor):
        with self.lock:
            self.refresh()
            generation, _, counts = cursor.partition(":")
            train_count, _, validation_count = counts.partition(":")
            reset = True
            if (generation == self.generation and len(counts) < 64
                    and train_count.isdecimal() and validation_count.isdecimal()):
                start, val_start = int(train_count), int(validation_count)
                reset = start > len(self.train) or val_start > len(self.validation)
            if reset:
                start = val_start = 0
            return dict(
                name=self.path.parent.name, reset=reset, updated_at=self.updated_at,
                cursor=f"{self.generation}:{len(self.train)}:{len(self.validation)}",
                train=self.train[start:], validation=self.validation[val_start:],
            )


class Dashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/":
            body = (ROOT / "live_loss.html").read_bytes()
            content_type = "text/html; charset=utf-8"
        elif url.path == "/api/loss":
            cursor = parse_qs(url.query).get("cursor", [""])[0]
            result = self.server.loss_log.snapshot(cursor)
            body = json.dumps(result, separators=(",", ":")).encode()
            content_type = "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # The tab was closed or reloaded.

    def log_request(self, code="-", size="-"):
        if int(code) >= 400:
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="Training metrics.jsonl to follow")
    parser.add_argument("--host", default="0.0.0.0", help="IPv4 address to listen on (default: all IPv4 interfaces)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), Dashboard) as server:
        server.loss_log = LossLog(args.log.resolve())
        print(f"Listening on {server.server_address[0]}:{server.server_port}  {server.loss_log.path}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
