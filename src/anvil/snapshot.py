"""See what a shell command did to the project's files, by comparing the tree before and after it.

Guessing from the command text misses most writers (`python gen.py`, `make`, `perl -pi`), and a missed
write skips the verification gate and leaves nothing to undo. Comparing the tree does not guess.

Cost is kept low: files are listed with `git ls-files` (ignored files are left out), and contents are
cached by (mtime, ctime, size), so after the first scan only changed files are read again. Projects
over MAX_FILES fall back to the text guess; binary and very large files are noticed but not undoable.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .index.walker import list_files

MAX_FILES = 20_000
MAX_FILE_BYTES = 1_000_000
MAX_TOTAL_BYTES = 64_000_000
MAX_UNDOABLE = 200  # more changed files than this is a bulk operation: use git to go back

Entry = tuple[tuple[int, int, int], "str | None"]  # (signature, text; None when it cannot be kept)


@dataclass
class TreeChange:
    undoable: list[tuple[str, str | None, str | None]] = field(default_factory=list)  # (rel, before, after)
    other: list[str] = field(default_factory=list)  # changed, but the old content was not kept


class TreeSnapshot:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._cache: dict[str, Entry] = {}

    def _head(self) -> str:
        try:
            r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return ""
        return r.stdout.strip() if r.returncode == 0 else ""

    def scan(self) -> tuple[str, dict[str, Entry]] | None:
        """The current state, or None when the project is too big to track."""
        files = list_files(self.root)
        if len(files) > MAX_FILES:
            return None
        out: dict[str, Entry] = {}
        kept = 0
        for rel in files:
            p = self.root / rel
            try:
                if p.is_symlink():
                    continue
                st = p.stat()
                sig = (st.st_mtime_ns, st.st_ctime_ns, st.st_size)
                old = self._cache.get(rel)
                text: str | None = None
                if old and old[0] == sig:
                    text = old[1]
                elif st.st_size <= MAX_FILE_BYTES and kept + st.st_size <= MAX_TOTAL_BYTES:
                    data = p.read_bytes()
                    if b"\x00" not in data:
                        text = data.decode("utf-8", "surrogateescape")
            except OSError:
                continue
            kept += st.st_size if text is not None else 0
            out[rel] = (sig, text)
        self._cache = out
        return self._head(), out

    @staticmethod
    def compare(before: tuple[str, dict[str, Entry]], after: tuple[str, dict[str, Entry]]) -> TreeChange:
        change = TreeChange()
        old, new = before[1], after[1]
        for rel in sorted(old.keys() | new.keys()):
            a, b = old.get(rel), new.get(rel)
            if a == b or (a and b and a[1] is not None and a[1] == b[1]):
                continue  # untouched, or only its timestamps moved
            if (a and a[1] is None) or (b and b[1] is None):
                change.other.append(rel)
            else:
                change.undoable.append((rel, a[1] if a else None, b[1] if b else None))
        if before[0] != after[0] or len(change.undoable) > MAX_UNDOABLE:
            # a checkout, pull or merge moved HEAD (git holds the old state), or a bulk change
            change.other += [rel for rel, _, _ in change.undoable]
            change.undoable = []
        return change
