"""The default tool set."""
from __future__ import annotations

from .base import FileState, Tool, ToolContext, ToolError, ToolRegistry, ToolResult
from .bash import Bash
from .code_index import FindSymbol, RepoMap
from .files import EditFile, ReadFile, WriteFile
from .search import Glob, Grep


def default_registry() -> ToolRegistry:
    return ToolRegistry([
        RepoMap(), FindSymbol(), Grep(), Glob(), ReadFile(), EditFile(), WriteFile(), Bash(),
    ])


__all__ = ["FileState", "Tool", "ToolContext", "ToolError", "ToolRegistry", "ToolResult", "default_registry"]
