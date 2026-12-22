"""Run one shell command safely: bounded memory, a real timeout, and no orphans.

Used by the bash tool and by verification. Compared with `Popen.communicate(timeout=...)`:
- output is read by a thread into a head + tail buffer, so `yes` or a huge log cannot fill memory;
- a timeout, the Stop button (`should_stop`) or Ctrl-C kills the command's whole process group;
- a detached child that keeps the output pipe open cannot block the harness: after the shell has
  exited (or was killed) the reader gets a short grace period and the result is returned.
"""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .env import loaded_keys

KEEP_HEAD = KEEP_TAIL = 2_000_000  # bytes kept from each end of the output
GRACE = 1.0  # seconds to wait for the pipe to close once the shell itself is gone


@dataclass
class ShellResult:
    output: bytes
    code: int
    timed_out: bool = False
    stopped: bool = False


class _HeadTail:
    """The first and last bytes of a stream; the middle is counted and dropped."""

    def __init__(self, head: int = KEEP_HEAD, tail: int = KEEP_TAIL) -> None:
        self.max_head, self.max_tail = head, tail
        self.head, self.tail = bytearray(), bytearray()
        self.total = 0
        self.lock = threading.Lock()

    def add(self, data: bytes) -> None:
        with self.lock:
            self.total += len(data)
            room = self.max_head - len(self.head)
            if room > 0:
                self.head += data[:room]
                data = data[room:]
            if data:
                self.tail += data
                if len(self.tail) > 2 * self.max_tail:  # trim in big steps, not on every read
                    del self.tail[: len(self.tail) - self.max_tail]

    def value(self) -> bytes:
        with self.lock:
            tail = bytes(self.tail[-self.max_tail:])
            dropped = self.total - len(self.head) - len(tail)
            note = f"\n[... {dropped} bytes of output dropped ...]\n".encode() if dropped else b""
            return bytes(self.head) + note + tail


def child_env(**extra: str) -> dict[str, str]:
    """The environment for commands the model runs: the user's own, without the API keys that Anvil
    itself loaded (from .env or Settings), so `printenv` cannot put them in the transcript."""
    hidden = loaded_keys()
    return {**{k: v for k, v in os.environ.items() if k not in hidden}, **extra}


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_shell(command: str, cwd: Path, env: dict[str, str], timeout: float,
              should_stop: Callable[[], bool] | None = None) -> ShellResult:
    proc = subprocess.Popen(["bash", "-c", command], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    assert proc.stdout is not None
    pipe = proc.stdout
    buf = _HeadTail()

    def pump() -> None:  # keeps draining for a background child, so it never blocks on a full pipe
        with pipe:
            while data := os.read(pipe.fileno(), 65536):
                buf.add(data)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout
    timed_out = stopped = False
    try:
        while True:
            try:
                proc.wait(timeout=max(min(deadline - time.monotonic(), 0.2), 0))
                break
            except subprocess.TimeoutExpired:
                stopped = bool(should_stop and should_stop())
                timed_out = not stopped and time.monotonic() >= deadline
                if stopped or timed_out:
                    _kill_group(proc)
                    proc.wait()
                    break
    except BaseException:  # Ctrl-C: the command runs in its own session, so it must be killed here
        _kill_group(proc)
        proc.wait()
        raise
    reader.join(GRACE)
    return ShellResult(buf.value(), proc.returncode, timed_out, stopped)
