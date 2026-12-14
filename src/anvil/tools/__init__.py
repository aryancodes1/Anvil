"""The default tool set."""
from __future__ import annotations

from .base import FileState, Tool, ToolContext, ToolError, ToolRegistry, ToolResult
from .bash import Bash
from .code_index import FindSymbol, RepoMap
from .files import EditFile, ReadFile, WriteFile
from .search import Glob, Grep
from .workflow import UpdatePlan, Verify


def default_registry() -> ToolRegistry:
    return ToolRegistry([
        UpdatePlan(), RepoMap(), FindSymbol(), Grep(), Glob(), ReadFile(), EditFile(), WriteFile(), Bash(), Verify(),
    ])


__all__ = ["FileState", "Tool", "ToolContext", "ToolError", "ToolRegistry", "ToolResult", "default_registry"]
