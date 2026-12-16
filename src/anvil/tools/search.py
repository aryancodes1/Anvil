"""grep and glob, built for big repos: results are capped, grouped, and tell the
model how to narrow the search instead of flooding the context."""
from __future__ import annotations

import fnmatch
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ..index.walker import list_files
from .base import Tool, ToolContext, ToolError, ToolResult

MAX_LINE = 300


def _glob_variants(pattern: str) -> set[str]:
    """`**/` matches zero or more folders: every way of dropping `**/` segments from the pattern."""
    out, todo = {pattern}, [pattern]
    while todo:
        p = todo.pop()
        start = 0
        while (i := p.find("**/", start)) != -1:
            if i == 0 or p[i - 1] == "/":
                v = p[:i] + p[i + 3:]
                if v not in out:
                    out.add(v)
                    todo.append(v)
            start = i + 1
    return out


def _glob_match(rel: str, pattern: str) -> bool:
    if any(fnmatch.fnmatch(rel, v) for v in _glob_variants(pattern)):
        return True
    if "/" not in pattern and fnmatch.fnmatch(Path(rel).name, pattern):
        return True
    return False


def python_grep(root: Path, base: Path, regex: re.Pattern[str], glob: str | None,
                limit: int) -> tuple[list[tuple[str, int, str]], int]:
    """Returns (matches[:limit], total_match_count)."""
    hits: list[tuple[str, int, str]] = []
    total = 0
    if base.is_file():
        candidates = [str(base.relative_to(root)) if base.is_relative_to(root) else str(base)]
    elif base.is_relative_to(root):
        prefix = "" if base == root else str(base.relative_to(root)) + "/"
        candidates = [f for f in list_files(root) if f.startswith(prefix)]
    else:  # a folder outside the project (reads may go anywhere): report absolute paths
        candidates = [str(base / f) for f in list_files(base)]
    for rel in candidates:
        shown = str(Path(rel).relative_to(base)) if Path(rel).is_absolute() and base.is_dir() else rel
        if glob and not _glob_match(shown, glob):
            continue
        p = root / rel if not Path(rel).is_absolute() else Path(rel)
        try:
            data = p.read_bytes()
        except OSError:
            continue
        if b"\x00" in data[:8192]:
            continue
        for n, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            if regex.search(line):
                total += 1
                if len(hits) < limit:
                    hits.append((rel, n, line))
    return hits, total


def rg_grep(root: Path, base: Path, pattern: str, glob: str | None, ignore_case: bool,
            limit: int) -> tuple[list[tuple[str, int, str]], int] | None:
    rg = shutil.which("rg")
    if not rg:
        return None
    cmd = [rg, "--line-number", "--with-filename", "--no-heading", "--color", "never", "--max-columns", "1000"]
    if ignore_case:
        cmd.append("-i")
    if glob:
        cmd += ["--glob", glob]
    cmd += ["-e", pattern, str(base)]
    try:
        res = subprocess.run(cmd, cwd=root, capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode not in (0, 1):
        return None
    hits, total = [], 0
    for line in res.stdout.decode("utf-8", "replace").splitlines():
        parts = line.split(":", 2)
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        total += 1
        if len(hits) < limit:
            path = Path(parts[0])
            rel = str(path.relative_to(root)) if path.is_absolute() and path.is_relative_to(root) else parts[0]
            hits.append((rel, int(parts[1]), parts[2]))
    return hits, total


class Grep(Tool):
    name = "grep"
    description = (
        "Search file contents with a regular expression across the project (respects .gitignore). "
        "output: 'content' (matching lines, default), 'files' (just file paths) or 'count' (matches per file). "
        "Narrow with path and glob (e.g. glob='*.py') in large repos."
    )
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regular expression."},
            "path": {"type": "string", "description": "Directory or file to search. Default: project root."},
            "glob": {"type": "string", "description": "Only files matching this glob, e.g. '*.ts' or 'src/**/*.py'."},
            "ignore_case": {"type": "boolean"},
            "output": {"type": "string", "enum": ["content", "files", "count"]},
            "max_results": {"type": "integer", "description": "Default 100."},
        },
        "required": ["pattern"],
    }

    def summary(self, args: dict[str, Any]) -> str:
        return f"{args.get('pattern')} {args.get('path') or ''} {args.get('glob') or ''}".strip()

    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        pattern = args["pattern"]
        ignore_case = bool(args.get("ignore_case"))
        try:
            regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error as e:
            raise ToolError(f"invalid regex: {e}")
        base = ctx.resolve(args.get("path") or ".")
        if not base.exists():
            raise ToolError(f"path not found: {args.get('path')}")
        mode = args.get("output") or "content"
        limit = max(int(args.get("max_results") or 100), 1)
        scan_limit = limit if mode == "content" else 100_000
        found = rg_grep(ctx.root, base, pattern, args.get("glob"), ignore_case, scan_limit)
        if found is None:
            found = python_grep(ctx.root, base, regex, args.get("glob"), scan_limit)
        hits, total = found
        if total == 0:
            return ToolResult("no matches")
        if mode in ("files", "count"):
            counts: dict[str, int] = {}
            for rel, _, _ in hits:
                counts[rel] = counts.get(rel, 0) + 1
            items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            shown = items[:limit]
            lines = [f"{c:>5}  {f}" if mode == "count" else f for f, c in shown]
            more = f"\n({len(items) - limit} more files)" if len(items) > limit else ""
            return ToolResult(f"{total} matches in {len(items)} files\n" + "\n".join(lines) + more)
        out = [f"{rel}:{n}: {line.strip()[:MAX_LINE]}" for rel, n, line in hits]
        header = f"{total} matches" + (f" (showing first {len(hits)}; narrow with path/glob or use output='files')"
                                        if total > len(hits) else "")
        return ToolResult(header + "\n" + "\n".join(out))


class Glob(Tool):
    name = "glob"
    description = "Find files by name pattern (e.g. '**/*.py', 'src/**/test_*.ts', '*config*'). Respects .gitignore."
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "max_results": {"type": "integer", "description": "Default 200."},
        },
        "required": ["pattern"],
    }

    def summary(self, args: dict[str, Any]) -> str:
        return args.get("pattern", "")

    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        pattern = args["pattern"]
        limit = max(int(args.get("max_results") or 200), 1)
        matches = [f for f in list_files(ctx.root) if _glob_match(f, pattern)]
        if not matches:
            return ToolResult("no files match")
        shown = matches[:limit]
        more = f"\n({len(matches) - limit} more; refine the pattern)" if len(matches) > limit else ""
        return ToolResult(f"{len(matches)} files\n" + "\n".join(shown) + more)
