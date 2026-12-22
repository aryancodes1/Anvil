"""List project files fast, honoring .gitignore.

In a git repo `git ls-files` is used (fast and exact on huge repos). Outside
git, a directory walk skips well-known heavy folders and simple .gitignore
patterns.
"""
from __future__ import annotations

import fnmatch
import os
import subprocess
from pathlib import Path

def split_lines(text: str) -> list[str]:
    """Lines as editors, grep and git count them. str.splitlines() also splits on form feeds, U+2028
    and others, which shifts every later line number."""
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [l[:-1] if l.endswith("\r") else l for l in lines]


SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "env", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", "dist", "build", "target", ".next", ".nuxt", ".cache", ".idea",
    ".gradle", "Pods", "DerivedData", ".anvil", ".tox", "coverage", ".terraform",
}


def _git_files(root: Path) -> list[str] | None:
    try:
        res = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root, capture_output=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    files = [f for f in res.stdout.decode("utf-8", "replace").split("\0") if f]
    return [f for f in files if not any(part in SKIP_DIRS for part in Path(f).parts[:-1])
            and (root / f).is_file()]


def _gitignore_patterns(root: Path) -> list[str]:
    gi = root / ".gitignore"
    if not gi.is_file():
        return []
    pats = []
    for line in gi.read_text(errors="replace").splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "!")):
            pats.append(line.rstrip("/").lstrip("/"))
    return pats


def _ignored(rel: str, name: str, pats: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(rel, p) for p in pats)


MAX_WALK_FILES = 50_000  # outside git, stop walking huge folders (e.g. a whole Desktop)


def _walk_files(root: Path, limit: int = MAX_WALK_FILES) -> list[str]:
    pats = _gitignore_patterns(root)
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        if len(out) >= limit:
            break
        rel_dir = os.path.relpath(dirpath, root)
        rel_dir = "" if rel_dir == "." else rel_dir
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIRS and not _ignored(os.path.join(rel_dir, d), d, pats)
        )
        for f in sorted(filenames):
            rel = os.path.join(rel_dir, f) if rel_dir else f
            if not _ignored(rel, f, pats):
                out.append(rel)
    return out


def list_files(root: Path, use_git: bool = True) -> list[str]:
    """Project files as paths relative to root, sorted."""
    root = Path(root)
    files = _git_files(root) if use_git and (root / ".git").exists() else None
    if files is None:
        files = _walk_files(root)
    return sorted(files)
