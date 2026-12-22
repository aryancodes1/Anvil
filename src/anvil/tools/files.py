"""read_file, write_file, edit_file.

Edit reliability rules:
- A file must be read before it is edited or overwritten, and must not have
  changed on disk since (stale-read guard).
- old_string must match exactly once, unless replace_all. On no exact match a
  whitespace-tolerant line match is tried; on several matches the line numbers
  are returned so the model can add context.
- Line endings (CRLF/LF) are preserved.
- Every change is checkpointed for /undo, and the result shows a small diff.
"""
from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from ..index.walker import split_lines
from .base import Tool, ToolContext, ToolError, ToolResult, decode
from .base import write_file as write_text  # re-exported for the UI

MAX_LINE_CHARS = 2000
DEFAULT_READ_LINES = 400


def read_text(path: Path) -> str:
    data = path.read_bytes()
    if b"\x00" in data[:8192]:
        raise ToolError(f"{path} looks like a binary file ({len(data)} bytes); not shown")
    return decode(data)


def restore_line_endings(before: str, updated: str) -> str:
    """Give `updated` (all LF) the line endings of `before`: every untouched line keeps its own, and
    changed lines get the file's most common one. Files that mix CRLF and LF are not normalised."""
    crlf, total = before.count("\r\n"), before.count("\n")
    if crlf == 0:
        return updated
    if crlf == total:
        return updated.replace("\n", "\r\n")
    main = "\r\n" if crlf * 2 > total else "\n"
    old = [l + "\n" for l in before.split("\n")]  # "x\r\n" or "x\n"
    old_plain = [l.replace("\r\n", "\n") for l in old]
    new = [l + "\n" for l in updated.split("\n")]
    out = [l[:-1] + main for l in new]
    for a, b, size in difflib.SequenceMatcher(None, old_plain, new, autojunk=False).get_matching_blocks():
        out[b:b + size] = old[a:a + size]
    last = out[-1]
    out[-1] = last[:-2] if last.endswith("\r\n") else last[:-1]
    return "".join(out)


def short_diff(before: str, after: str, name: str, max_lines: int = 60) -> str:
    lines = list(difflib.unified_diff(before.splitlines(), after.splitlines(),
                                      f"a/{name}", f"b/{name}", n=2, lineterm=""))
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} more diff lines)"]
    return "\n".join(lines)


class ReadFile(Tool):
    name = "read_file"
    description = (
        "Read a text file with line numbers. Reads 400 lines by default; use offset (1-based line) and "
        "limit to page through large files. Prefer find_symbol/grep to locate the right lines first."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path, relative to the project root or absolute."},
            "offset": {"type": "integer", "description": "First line to read (1-based). Default 1."},
            "limit": {"type": "integer", "description": "Max lines to return. Default 400."},
        },
        "required": ["path"],
    }

    def summary(self, args: dict[str, Any]) -> str:
        return args.get("path", "")

    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = ctx.resolve(args["path"])
        if not path.exists():
            raise ToolError(f"file not found: {args['path']}")
        if path.is_dir():
            raise ToolError(f"{args['path']} is a directory; use glob or bash ls")
        ctx.check_read(path)
        text = read_text(path)
        ctx.file_state.mark(path, text)
        lines = split_lines(text)
        total = len(lines)
        offset = max(int(args.get("offset") or 1), 1)
        limit = max(int(args.get("limit") or DEFAULT_READ_LINES), 1)
        if total == 0:
            return ToolResult("(empty file)")
        if offset > total:
            raise ToolError(f"offset {offset} is past the end of the file ({total} lines)")
        end = min(offset + limit - 1, total)
        out = []
        for n in range(offset, end + 1):
            line = lines[n - 1]
            if len(line) > MAX_LINE_CHARS:
                line = line[:MAX_LINE_CHARS] + f"... [{len(line) - MAX_LINE_CHARS} chars cut]"
            out.append(f"{n:>6}\t{line}")
        if end < total:
            out.append(f"\n(lines {offset}-{end} of {total}; continue with offset={end + 1})")
        return ToolResult("\n".join(out))


class WriteFile(Tool):
    name = "write_file"
    description = (
        "Create a new file or fully replace one. An existing file must be read first. "
        "For changes to part of a file use edit_file instead."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string", "description": "The complete new file content."},
        },
        "required": ["path", "content"],
    }
    read_only = False

    def summary(self, args: dict[str, Any]) -> str:
        return f"write {args.get('path', '')} ({len(args.get('content', ''))} chars)"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = ctx.resolve_edit(args["path"])
        previous = None
        if path.exists():
            previous = read_text(path)
            if not ctx.file_state.is_fresh(path, previous):
                raise ToolError(f"{args['path']} exists and has not been read (or changed since it was read). "
                                "Read it first so you do not overwrite work.")
        write_text(path, args["content"])
        ctx.file_state.checkpoint(path, previous)
        ctx.file_state.wrote(path, args["content"])
        verb = "updated" if previous is not None else "created"
        return ToolResult(f"{verb} {ctx.rel(path)} ({len(args['content'].splitlines())} lines)")


def _fuzzy_line_matches(text_lines: list[str], old_lines: list[str]) -> list[int]:
    """Start indexes where old_lines match ignoring leading/trailing whitespace on each line."""
    target = [l.strip() for l in old_lines]
    while target and not target[-1]:
        target.pop()
    if not target:
        return []
    n = len(target)
    stripped = [l.strip() for l in text_lines]
    return [i for i in range(len(stripped) - n + 1) if stripped[i:i + n] == target]


def _reindent(new: str, old_first_line: str, file_first_line: str) -> str:
    """When the fuzzy match differs only in indentation, shift new_string by the same amount."""
    old_indent = len(old_first_line) - len(old_first_line.lstrip())
    file_indent = len(file_first_line) - len(file_first_line.lstrip())
    delta = file_indent - old_indent
    if delta == 0:
        return new
    pad = file_first_line[:file_indent][:1] or " "
    out = []
    for line in new.split("\n"):
        if not line.strip():
            out.append(line)
        elif delta > 0:
            out.append(pad * delta + line)
        else:
            cut = min(-delta, len(line) - len(line.lstrip()))
            out.append(line[cut:])
    return "\n".join(out)


def apply_edit(text: str, old: str, new: str, replace_all: bool = False) -> tuple[str, str]:
    """Return (new_text, how). Raises ToolError with a useful message when the edit is ambiguous."""
    if old == new:
        raise ToolError("old_string and new_string are identical")
    if old == "":
        raise ToolError("old_string is empty; use write_file to create a file")
    count = text.count(old)
    if count == 1 or (count > 1 and replace_all):
        return text.replace(old, new), f"replaced {count} occurrence(s)"
    if count > 1:
        lines_at = []
        start = 0
        while (i := text.find(old, start)) != -1:
            lines_at.append(text.count("\n", 0, i) + 1)
            start = i + 1
        raise ToolError(f"old_string matches {count} places (lines {', '.join(map(str, lines_at[:20]))}). "
                        "Add surrounding lines to make it unique, or set replace_all.")
    text_lines = text.split("\n")
    old_lines = old.split("\n")
    matches = _fuzzy_line_matches(text_lines, old_lines)
    if len(matches) == 1:
        i = matches[0]
        n = len([l for l in old_lines])
        while n > 0 and not old_lines[n - 1].strip():
            n -= 1
        k = next(k for k, l in enumerate(old_lines) if l.strip())  # a blank first line has no indentation to compare
        new_lines = _reindent(new, old_lines[k], text_lines[i + k]).split("\n")
        # the matched span excludes old_string's trailing blank lines; drop new_string's the same way,
        # or a trailing "\n" on both would add an empty line
        trailing_old = len(old_lines) - n
        for _ in range(trailing_old):
            if len(new_lines) > 1 and not new_lines[-1].strip():
                new_lines.pop()
        result = "\n".join(text_lines[:i] + new_lines + text_lines[i + n:])
        return result, "replaced 1 occurrence (matched ignoring whitespace differences)"
    if len(matches) > 1:
        raise ToolError(f"old_string matches {len(matches)} places when whitespace is ignored "
                        f"(lines {', '.join(str(m + 1) for m in matches[:20])}). Add context to make it unique.")
    hint = ""
    first = old_lines[0].strip()
    if first:
        near = [str(n + 1) for n, l in enumerate(text_lines) if first in l][:5]
        if near:
            hint = f" The first line of old_string appears at line(s) {', '.join(near)}; re-read around there."
    raise ToolError("old_string was not found in the file." + hint)


class EditFile(Tool):
    name = "edit_file"
    description = (
        "Replace an exact snippet in a file. old_string must match the file exactly once (copy it from "
        "read_file output without the line-number prefix) unless replace_all is true. Read the file first."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old_string": {"type": "string", "description": "Exact text to replace, with enough context to be unique."},
            "new_string": {"type": "string", "description": "Replacement text."},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence. Default false."},
        },
        "required": ["path", "old_string", "new_string"],
    }
    read_only = False

    def summary(self, args: dict[str, Any]) -> str:
        return f"edit {args.get('path', '')}"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = ctx.resolve_edit(args["path"])
        if not path.exists():
            raise ToolError(f"file not found: {args['path']} (use write_file to create it)")
        raw = read_text(path)
        if not ctx.file_state.was_read(path):
            raise ToolError(f"read {args['path']} before editing it")
        if not ctx.file_state.is_fresh(path, raw):
            raise ToolError(f"{args['path']} changed on disk since you read it; read it again before editing")
        text = raw.replace("\r\n", "\n")
        old = args["old_string"].replace("\r\n", "\n")
        new = args["new_string"].replace("\r\n", "\n")
        updated, how = apply_edit(text, old, new, bool(args.get("replace_all")))
        out = restore_line_endings(raw, updated)
        write_text(path, out)
        ctx.file_state.checkpoint(path, raw)
        ctx.file_state.wrote(path, out)
        return ToolResult(f"{how} in {ctx.rel(path)}\n{short_diff(text, updated, ctx.rel(path))}")
