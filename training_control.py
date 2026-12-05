"""Pause and resume the loss dashboard's existing checkpointed training run."""

import errno
import json
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path


def _process_alive(pid, announced):
    """Check the original process, including the interval after it releases its run lock."""
    if not isinstance(pid, int) or pid <= 0 or not isinstance(announced, (float, int)):
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        handle = kernel.OpenProcess(0x1000 | 0x100000, False, pid)  # QUERY_LIMITED_INFORMATION | SYNCHRONIZE
        if not handle:
            err = ctypes.get_last_error()
            if err == 87:  # ERROR_INVALID_PARAMETER (PID no longer exists)
                return False
            raise ctypes.WinError(err)
        handle = wintypes.HANDLE(handle)
        try:
            wait = kernel.WaitForSingleObject(handle, 0)
            if wait == 0:  # the process exited
                return False
            if wait != 258:
                raise ctypes.WinError(ctypes.get_last_error())
            times = [ctypes.c_uint64() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                raise ctypes.WinError(ctypes.get_last_error())
            created = times[0].value / 10_000_000 - 11_644_473_600
            return created <= announced + 0.01
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    proc = Path(f"/proc/{pid}/stat")
    if proc.is_file():
        try:
            fields = proc.read_text().rsplit(")", 1)[1].split()
            boot = next(float(s.split()[1]) for s in Path("/proc/stat").read_text().splitlines()
                        if s.startswith("btime "))
            created = boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")
            return fields[0] != "Z" and created <= announced + 1
        except FileNotFoundError:
            return False
    return True


@contextmanager
def _file_lock(path, mode):
    with path.open(mode) as file:
        try:
            if os.name == "nt":
                import msvcrt
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EDEADLK):
                raise
            yield False
        else:
            yield True
        # Closing the descriptor releases the lock, including after exceptions.


def _run_locked(path):
    if not path.is_file():
        return False
    if os.name == "nt":
        # The trainer exclusively locks byte zero, even on its empty lock file.
        # Reading this byte on Windows tests the lock without racing the startup lock acquisition.
        with path.open("rb", buffering=0) as file:
            try:
                file.read(1)
            except PermissionError:
                return True
        return False
    with _file_lock(path, "rb") as available:
        return not available


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class TrainingControl:
    def __init__(self, project_root, run_dir, python_executable, *, progress):
        self.root = Path(project_root).resolve()
        self.run_dir = Path(run_dir).resolve()
        self.python = Path(python_executable).resolve()
        self.progress = progress
        self.pause_path = self.run_dir / "pause.request"
        self.launch_path = self.run_dir / ".dashboard-launch.json"
        self.lock = threading.Lock()
        self.child = None
        self.failure = ""

    def _status(self):
        event, step = self.progress()
        status = dict(state="stopped", step=step, can_pause=False, can_resume=False, message="")
        if not (self.run_dir / "run.json").is_file():
            return dict(status, message="此目录中没有可以继续的训练。")
        is_locked = _run_locked(self.run_dir / ".train.lock")
        event_alive = _process_alive(event.get("worker_pid"), event.get("worker_announced_at"))
        launch = _read(self.launch_path) if self.launch_path.is_file() else {}
        child_exit = self.child.poll() if self.child is not None else None
        launched = (self.child is not None and child_exit is None) or _process_alive(
            launch.get("pid"), launch.get("announced_at"))
        native = event_alive and event.get("pause_control") == "checkpoint_v1"
        if is_locked or event_alive or launched:
            if ((self.pause_path.is_file() and (native or launched))
                    or (event_alive and event.get("event") == "paused")):
                return dict(status, state="pausing", message="正在保存断点并退出训练进程。")
            if native:
                return dict(status, state="running", can_pause=True)
            if launched:
                return dict(status, state="starting", can_pause=True, message="正在加载训练状态。")
            return dict(status, state="running", message="训练正在运行，等待可暂停的训练进程就绪。")

        if (self.run_dir / "summary.json").is_file():
            summary = _read(self.run_dir / "summary.json")
            if summary.get("stop_reason") == "max_epochs":
                return dict(status, state="finished", step=summary["step"], message="本轮训练计划已完成。")
        checkpoint = (self.run_dir / "checkpoint.pt").is_file()
        status["can_resume"] = checkpoint and self.python.is_file()
        child_failed = (child_exit not in (None, 0) and self.child.pid == launch.get("pid"))
        start_failed = launch.get("announced_at", 0) > event.get("worker_announced_at", 0)
        if self.failure or child_failed or start_failed:
            return dict(status, state="error", message=self.failure or
                        "训练进程已退出。可检查 dashboard-training.log，再从断点重试。")
        if not checkpoint:
            return dict(status, message="未找到可恢复的 checkpoint.pt。")
        if not self.python.is_file():
            return dict(status, state="error", message="训练 Python 解释器不可用。")
        if event.get("event") == "paused" and self.pause_path.is_file():
            return dict(status, state="paused", step=event["step"], message="断点已保存，训练进程已退出。")
        return dict(status, message="可从最新的完整训练断点继续。")

    def status(self):
        with self.lock:
            try:
                return self._status()
            except (OSError, ValueError, KeyError) as exc:
                return dict(state="error", step=None, can_pause=False, can_resume=False,
                            message=f"暂时无法读取训练状态：{exc}")

    def _resume(self, batch_size=None):
        sig = _read(self.run_dir / "run.json")["signature"]
        if sig["variant"] != "dynamic_global54_sharedv_256_rope" or sig.get("optimizer_device") != "cpu":
            raise ValueError("训练配置与当前 256 槽 CPU AdamW 实验不符。")
        if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
            raise ValueError("批量必须为正整数。")
        args = [str(self.python), "-u", str(self.root / "train_full_epochs.py"),
                "--resume", "--cpu-optimizer", "--device", "cuda", "--precision", "bf16",
                "--out", str(self.run_dir),
                "--seq-len", str(sig["seq_len"]), "--seed", str(sig["initialization_seed"]),
                "--lr", str(sig["lr"]), "--warmup-steps", str(sig["warmup_steps"]), "--log-every", "5"]
        if batch_size is not None:
            args.extend(["--micro-batch", str(batch_size), "--batch-sequences", str(batch_size)])
        flags = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == "nt" else dict(start_new_session=True)
        paused = self.pause_path.is_file()
        self.failure = ""
        try:
            with (self.run_dir / "dashboard-training.log").open("ab") as log:
                self.pause_path.unlink(missing_ok=True)
                self.child = subprocess.Popen(args, cwd=self.root, stdin=subprocess.DEVNULL,
                                              stdout=log, stderr=subprocess.STDOUT,
                                              env=dict(os.environ, CHANNEL_MIXER_BACKEND="triton"), **flags)
        except OSError:
            if paused:
                self.pause_path.touch()
            raise
        # Bridge the time between spawning Python and its first execution event.
        # This also lets a restarted dashboard find a trainer that is still initializing.
        tmp = self.launch_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(pid=self.child.pid, announced_at=time.time())), encoding="utf-8")
        os.replace(tmp, self.launch_path)
        (self.run_dir / "worker.pid").write_text(str(self.child.pid), encoding="ascii")

    def action(self, action, *, batch_size=None):
        if action not in ("pause", "resume"):
            raise ValueError("未知训练操作。")
        if not self.run_dir.is_dir():
            return self.status()
        with self.lock, _file_lock(self.run_dir / ".dashboard-control.lock", "a+b") as available:
            status = self._status()
            if not available:
                return dict(status, message="已有训练操作正在处理。")
            try:
                if action == "pause" and status["can_pause"]:
                    self.pause_path.touch(exist_ok=True)
                if action == "resume" and status["can_resume"]:
                    self._resume(batch_size)
            except (OSError, ValueError, KeyError) as exc:
                self.failure = f"训练操作失败：{exc}"
                return dict(status, message=self.failure)
            return self._status()
