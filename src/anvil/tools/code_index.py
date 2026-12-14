"""repo_map and find_symbol tools over the cached RepoIndex."""
from __future__ import annotations

from typing import Any

from ..index.repomap import RepoIndex
from .base import Tool, ToolContext, ToolResult


class _IndexTool(Tool):
    def __init__(self, index: RepoIndex | None = None) -> None:
        self._index = index

    def index(self, ctx: ToolContext) -> RepoIndex:
        if self._index is None or self._index.root != ctx.root:
            self._index = RepoIndex(ctx.root, ctx.state_dir / "index.json")
        self._index.refresh()  # incremental: only changed files are re-parsed
        return self._index


class RepoMap(_IndexTool):
    name = "repo_map"
    description = (
        "Show the files most relevant to a topic, each with its top-level classes and functions and their "
        "line numbers. Use this first in a large or unfamiliar repo, before grep or read_file. "
        "Query with words from the task (e.g. 'invoice refund api'); empty query gives a general map."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "max_chars": {"type": "integer", "description": "Size budget, default 6000."},
        },
    }

    def summary(self, args: dict[str, Any]) -> str:
        return args.get("query", "") or "(overview)"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        idx = self.index(ctx)
        return ToolResult(idx.repo_map(args.get("query") or "", int(args.get("max_chars") or 6000)))


class FindSymbol(_IndexTool):
    name = "find_symbol"
    description = (
        "Find where a class, function, method or type is defined (file and line). Exact name matches come "
        "first, then case-insensitive and partial matches. Then read_file with an offset near that line."
    )
    parameters = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    def summary(self, args: dict[str, Any]) -> str:
        return args.get("name", "")

    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        hits = self.index(ctx).find_symbol(args["name"])
        if not hits:
            return ToolResult(f"no definition named like {args['name']!r}; try grep")
        return ToolResult("\n".join(f"{rel}:{s.line}  {s.kind} {s.name}" for rel, s in hits))
