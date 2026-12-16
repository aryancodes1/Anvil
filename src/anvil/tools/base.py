"""Tool interface, shared context, and the registry that validates and runs calls."""
from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..context import truncate_output
from ..messages import ToolCall
from ..permissions import Permissions
from ..providers.base import ToolSpec


@dataclass
class ToolResult:
    content: str
    is_error: bool = False


class ToolError(Exception):
    """Raised inside a tool for an expected failure; becomes an error result."""


class FileState:
    """Remembers what the agent has read, so edits on stale or unread files are refused,
    and keeps the pre-edit content of every changed file for /undo."""

    def __init__(self) -> None:
        self._seen: dict[str, str] = {}
        self.checkpoints: list[tuple[str, str | None]] = []  # (path, previous content or None if new)
        self.changes = 0  # bumps on every write, undo, or file-changing shell command

    @staticmethod
    def digest(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8", "surrogateescape")).hexdigest()

    def mark(self, path: Path, text: str) -> None:
        self._seen[str(path)] = self.digest(text)

    def forget(self, path: Path) -> None:
        self._seen.pop(str(path), None)

    def was_read(self, path: Path) -> bool:
        return str(path) in self._seen

    def is_fresh(self, path: Path, current_text: str) -> bool:
        return self._seen.get(str(path)) == self.digest(current_text)

    def checkpoint(self, path: Path, previous: str | None) -> None:
        self.checkpoints.append((str(path), previous))
        self.changes += 1

    def undo(self) -> str | None:
        """Restore the most recent change. Returns the path restored, or None.
        Refuses (ToolError) when the file was changed after the agent's edit, e.g. by the user, so
        undo never throws away work the agent did not do."""
        if not self.checkpoints:
            return None
        path, previous = self.checkpoints[-1]
        p = Path(path)
        if p.is_file():
            current = p.read_text(encoding="utf-8", errors="surrogateescape")
            if not self.is_fresh(p, current):
                raise ToolError(f"{path} changed after the agent's edit; not undoing it (that would lose "
                                "the later changes). Edit it by hand instead.")
        self.checkpoints.pop()
        self.changes += 1
        p = Path(path)
        if previous is None:
            if p.exists():
                p.unlink()
            self._seen.pop(path, None)
        else:
            p.write_text(previous, encoding="utf-8", errors="surrogateescape", newline="")
            self.mark(p, previous)
        return path


@dataclass
class ToolContext:
    root: Path
    permissions: Permissions = field(default_factory=Permissions)
    file_state: FileState = field(default_factory=FileState)
    output_limit: int = 30_000  # chars of tool output the model sees; the rest spills to a file
    cwd: Path | None = None  # bash working directory, persists across calls
    state_dir: Path | None = None  # .anvil/ for spills, index, sessions
    config_checks: list | None = None  # `verify` commands from config, if set
    plan: list[dict[str, str]] = field(default_factory=list)
    learned_checks: list = field(default_factory=list)  # verify commands the model proved useful
    last_verification: list = field(default_factory=list)
    verified_changes: int = -1  # file_state.changes value at the last passing verification

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        if self.cwd is None:
            self.cwd = self.root
        if self.state_dir is None:
            self.state_dir = self.root / ".anvil"

    def project_checks(self) -> list:
        """The project's own checks: from config if set, else detected."""
        from ..verify import detect_checks
        if self.config_checks:
            return list(self.config_checks)
        return detect_checks(self.root)

    def checks(self) -> list:
        """Every check the gate runs: the project's own checks, plus any the model added with verify.
        Learned checks are added, never substituted, so `verify(["true"])` cannot hide failing tests."""
        checks = self.project_checks()
        known = {c.command for c in checks}
        return checks + [c for c in self.learned_checks if c.command not in known]

    def remember_checks(self, checks: list) -> None:
        known = {c.command for c in self.learned_checks}
        self.learned_checks += [c for c in checks if c.command not in known]

    def record_verification(self, results: list) -> None:
        from ..verify import all_passed
        self.last_verification = results
        if all_passed(results):
            self.verified_changes = self.file_state.changes

    @property
    def is_verified(self) -> bool:
        return self.verified_changes == self.file_state.changes

    def resolve(self, path: str, *, for_write: bool = False) -> Path:
        """Resolve a model-supplied path against the project root.
        Reads may go anywhere on disk; writes must stay inside the root."""
        if not path:
            raise ToolError("path is required")
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = self.root / p
        p = p.resolve()
        if for_write and not p.is_relative_to(self.root):
            raise ToolError(f"refusing to write outside the project root ({self.root}): {p}")
        return p

    def rel(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)


class Tool(ABC):
    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {}
    read_only: bool = True

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.parameters)

    def summary(self, args: dict[str, Any]) -> str:
        """One-line description for the terminal and for permission prompts."""
        return json.dumps(args)[:120]

    @abstractmethod
    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult: ...


_JSON_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


def validate_args(schema: dict[str, Any], args: dict[str, Any]) -> str | None:
    """Minimal JSON Schema check: required keys and top-level types. Returns an error or None."""
    for key in schema.get("required", []):
        if key not in args:
            return f"missing required argument {key!r}"
    props = schema.get("properties", {})
    for key, val in args.items():
        if key not in props:
            if schema.get("additionalProperties") is False:
                return f"unknown argument {key!r}"
            continue
        expected = props[key].get("type")
        py = _JSON_TYPES.get(expected) if isinstance(expected, str) else None
        if py is None:
            continue
        if expected in ("integer", "number") and isinstance(val, bool):
            return f"argument {key!r} must be {expected}"
        if not isinstance(val, py):
            return f"argument {key!r} must be {expected}, got {type(val).__name__}"
    return None


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None) -> None:
        self.tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self.tools[tool.name] = tool

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self.tools.values()]

    def execute(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        tool = self.tools.get(call.name)
        if tool is None:
            return ToolResult(f"unknown tool {call.name!r}; available: {', '.join(self.tools)}", True)
        if call.parse_error:
            return ToolResult(f"could not parse arguments: {call.parse_error}", True)
        err = validate_args(tool.parameters, call.arguments)
        if err:
            return ToolResult(err, True)
        if not tool.read_only:
            decision = ctx.permissions.check_tool(tool.name, tool.summary(call.arguments), call.arguments)
            if decision != "allow":
                return ToolResult(f"permission denied: {decision}", True)
        try:
            result = tool.run(call.arguments, ctx)
        except ToolError as e:
            return ToolResult(str(e), True)
        except Exception as e:  # a tool bug must not kill the session
            return ToolResult(f"{type(e).__name__}: {e}", True)
        result.content = truncate_output(result.content, ctx.output_limit, ctx.state_dir / "spill")
        return result
