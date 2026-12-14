"""bash: run a shell command in the user's real environment.

The working directory persists between calls (a `cd` sticks). Commands run in
their own process group and are killed with the group on timeout, so a hung
dev server cannot freeze the agent.
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
from pathlib import Path
from typing import Any

from .base import Tool, ToolContext, ToolError, ToolResult

CWD_MARK = "__ANVIL_CWD__"
WRITES_FILES = re.compile(
    r"((?<![\d&])>(?!&)|\btee\b|\bsed\s+-i|\b(rm|mv|cp|touch|mkdir|rmdir|ln|chmod|patch|unzip|tar)\b|"
    r"\bgit\s+(apply|checkout|restore|reset|merge|rebase|pull|stash|cherry-pick)\b|"
    r"\b(npm|pnpm|yarn|pip|uv|cargo|go)\s+(install|add|remove|uninstall|get|init|create)\b)")
DEFAULT_TIMEOUT = 120
MAX_TIMEOUT = 600


def wrap(command: str) -> str:
    return f"{command}\n__anvil_ec=$?\nprintf '\\n{CWD_MARK}%s' \"$(pwd)\"\nexit $__anvil_ec"


def split_cwd(output: str) -> tuple[str, str | None]:
    idx = output.rfind(CWD_MARK)
    if idx == -1:
        return output, None
    cwd = output[idx + len(CWD_MARK):].strip()
    body = output[:idx]
    if body.endswith("\n"):
        body = body[:-1]
    return body, cwd or None


class Bash(Tool):
    name = "bash"
    description = (
        "Run a bash command in the project's environment (build, test, git, package managers, scripts). "
        "The working directory persists between calls. Output is capped; long output is saved to a file. "
        "Do not use it to read or edit files: use read_file / edit_file. Avoid interactive commands."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "timeout": {"type": "integer", "description": f"Seconds, default {DEFAULT_TIMEOUT}, max {MAX_TIMEOUT}."},
        },
        "required": ["command"],
    }
    read_only = False  # the permission layer still auto-allows read-only commands

    def summary(self, args: dict[str, Any]) -> str:
        return args.get("command", "")

    def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        command = args["command"].strip()
        if not command:
            raise ToolError("command is empty")
        timeout = min(max(int(args.get("timeout") or DEFAULT_TIMEOUT), 1), MAX_TIMEOUT)
        cwd = ctx.cwd if ctx.cwd and Path(ctx.cwd).is_dir() else ctx.root
        env = dict(os.environ, PAGER="cat", GIT_PAGER="cat", TERM="dumb", NO_COLOR="1")
        proc = subprocess.Popen(
            ["bash", "-c", wrap(command)],
            cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            out, _ = proc.communicate(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, _ = proc.communicate()
            timed_out = True
        if WRITES_FILES.search(command):
            ctx.file_state.changes += 1  # may have changed files: verification is due again
        text = out.decode("utf-8", errors="replace")
        body, new_cwd = split_cwd(text)
        if new_cwd and Path(new_cwd).is_dir():
            ctx.cwd = Path(new_cwd)
        if timed_out:
            return ToolResult(f"{body}\n[timed out after {timeout}s; process killed. "
                              "Run long-lived servers in the background with `&` and redirect output to a file]",
                              is_error=True)
        code = proc.returncode
        footer = f"[exit code {code}]" if code else ""
        result = (body + ("\n" + footer if footer else "")).strip() or "(no output)"
        return ToolResult(result, is_error=code != 0)
