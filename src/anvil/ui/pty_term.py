"""Real terminals for the UI: a login shell on a pseudo-terminal, like VS Code's terminal panel.

Each `Terminal` runs the user's shell on a PTY, so programs see a TTY: colors, prompts,
`npm run dev`, watchers, REPLs, Ctrl+C and full-screen tools all behave as in a normal terminal.
A reader thread keeps the most recent output in a buffer indexed by byte offset, so a page
can stream from where it left off, reconnect after a reload, and lose nothing.

POSIX only (macOS, Linux). `available()` says whether this machine can run one.
"""
from __future__ import annotations

import os
import signal
import struct
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

try:  # not on Windows
    import fcntl
    import termios
except ImportError:  # pragma: no cover
    fcntl = termios = None  # type: ignore[assignment]

KEEP = 1 << 20  # bytes of scrollback a page can replay after reconnecting
MAX_TERMINALS = 8


def available() -> bool:
    return fcntl is not None and hasattr(os, "openpty")


def default_shell() -> str:
    shell = os.environ.get("SHELL", "")
    if shell and os.path.exists(shell):
        return shell
    for s in ("/bin/zsh", "/bin/bash", "/bin/sh"):
        if os.path.exists(s):
            return s
    return "/bin/sh"


def _set_size(fd: int, cols: int, rows: int) -> None:
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def _clamp(n: object, lo: int, hi: int, default: int) -> int:
    try:
        return min(max(int(n), lo), hi)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


class Terminal:
    def __init__(self, cwd: Path, cols: int = 80, rows: int = 24, shell: list[str] | None = None,
                 on_line: Callable[[str], None] | None = None) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.cwd = Path(cwd)
        self.on_line = on_line  # told each line the user enters (roughly: keystrokes up to Enter)
        self._line = ""
        self._buf = bytearray()
        self._end = 0  # offset just past the last byte ever produced
        self._cond = threading.Condition()
        self.exit_code: int | None = None
        self.title = ""
        master, slave = os.openpty()
        _set_size(master, cols, rows)
        env = dict(os.environ, TERM="xterm-256color", COLORTERM="truecolor", TERM_PROGRAM="anvil",
                   BASH_SILENCE_DEPRECATION_WARNING="1")  # macOS bash's "default shell is now zsh" notice
        for k in ("NO_COLOR", "PAGER", "GIT_PAGER"):  # set for the agent's own shell, not this one
            env.pop(k, None)
        cmd = shell or [default_shell(), "-l"]  # login shell: PATH from the user's profile (nvm, Homebrew)
        self.name = os.path.basename(cmd[0])

        def make_controlling() -> None:  # in the child, after setsid: the PTY becomes its terminal
            # A process started in the background (`anvil --ui &`, some launchers) ignores SIGINT, and
            # children inherit that: Ctrl+C would do nothing in this terminal.
            for sig in (signal.SIGINT, signal.SIGQUIT, signal.SIGTSTP, signal.SIGTTIN, signal.SIGTTOU):
                signal.signal(sig, signal.SIG_DFL)
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

        try:
            self.proc = subprocess.Popen(cmd, cwd=self.cwd, env=env, stdin=slave, stdout=slave, stderr=slave,
                                         start_new_session=True, preexec_fn=make_controlling, close_fds=True)
        finally:
            os.close(slave)
        self.fd = master
        threading.Thread(target=self._pump, daemon=True, name=f"pty-{self.id}").start()

    # ---- output ----
    def _pump(self) -> None:
        while True:
            try:
                data = os.read(self.fd, 65536)
            except OSError:  # EIO once the shell and everything on the PTY has gone
                data = b""
            if not data:
                break
            with self._cond:
                self._buf += data
                self._end += len(data)
                if len(self._buf) > KEEP:
                    del self._buf[: len(self._buf) - KEEP]
                self._cond.notify_all()
        code = self.proc.wait()
        with self._cond:
            self.exit_code = code
            fd, self.fd = self.fd, -1  # the number may be reused at once, e.g. by the next terminal
            self._cond.notify_all()
        try:
            os.close(fd)
        except OSError:
            pass

    @property
    def alive(self) -> bool:
        return self.exit_code is None

    def read(self, offset: int, timeout: float) -> tuple[bytes, int]:
        """Output from `offset` on (from the oldest kept byte if that is gone), and the new offset.
        Waits up to `timeout` seconds for something new; returns b"" when nothing came."""
        with self._cond:
            if offset >= self._end and self.alive:
                self._cond.wait(timeout)
            start = self._end - len(self._buf)
            offset = min(max(offset, start), self._end)
            return bytes(self._buf[offset - start:]), self._end

    # ---- input ----
    def write(self, data: str) -> None:
        if not self.alive:
            return
        raw = data.encode("utf-8", "surrogateescape")
        while raw:
            try:
                n = os.write(self.fd, raw)
            except BlockingIOError:
                time.sleep(0.01)
                continue
            except OSError:
                return
            raw = raw[n:]
        self._track(data)

    def _track(self, data: str) -> None:
        for ch in data:
            if ch in "\r\n":
                line, self._line = self._line.strip(), ""
                if line and self.on_line:
                    self.on_line(line)
            elif ch in "\x7f\b":
                self._line = self._line[:-1]
            elif ch in "\x03\x15":  # Ctrl+C, Ctrl+U
                self._line = ""
            elif ch >= " ":
                self._line = self._line[-4000:] + ch

    def resize(self, cols: int, rows: int) -> None:
        if self.alive:
            try:
                _set_size(self.fd, cols, rows)  # the kernel sends SIGWINCH to the program in front
            except OSError:
                pass

    def close(self) -> None:
        """Hang up, like closing a terminal window: the shell and its jobs get SIGHUP, then SIGKILL."""
        if not self.alive:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGHUP)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def info(self) -> dict[str, object]:
        return {"id": self.id, "name": self.name, "alive": self.alive, "exit_code": self.exit_code}


class Terminals:
    """The UI's open terminals, by id."""

    def __init__(self) -> None:
        self._all: dict[str, Terminal] = {}
        self._lock = threading.Lock()

    def open(self, cwd: Path, cols: object = 80, rows: object = 24, on_line: Callable[[str], None] | None = None,
             shell: list[str] | None = None) -> Terminal:
        if not available():
            raise OSError("real terminals need macOS or Linux")
        with self._lock:
            for tid in [t for t, term in self._all.items() if not term.alive]:
                del self._all[tid]  # finished ones go once a new one is asked for
            if len(self._all) >= MAX_TERMINALS:
                raise OSError(f"at most {MAX_TERMINALS} terminals; close one first")
            term = Terminal(cwd, _clamp(cols, 2, 1000, 80), _clamp(rows, 1, 500, 24), shell=shell, on_line=on_line)
            self._all[term.id] = term
            return term

    def get(self, tid: str) -> Terminal:
        term = self._all.get(tid)
        if term is None:
            raise KeyError("no such terminal")
        return term

    def list(self) -> list[dict[str, object]]:
        return [t.info() for t in self._all.values()]

    def resize(self, tid: str, cols: object, rows: object) -> None:
        self.get(tid).resize(_clamp(cols, 2, 1000, 80), _clamp(rows, 1, 500, 24))

    def close(self, tid: str) -> None:
        with self._lock:
            term = self._all.pop(tid, None)
        if term:
            term.close()

    def close_all(self) -> None:
        with self._lock:
            terms, self._all = list(self._all.values()), {}
        for t in terms:
            t.close()
