"""System prompt. Kept stable within a session so provider prompt caches hit."""
from __future__ import annotations

import platform
import subprocess
import time
from pathlib import Path

INSTRUCTION_FILES = ("AGENTS.md", "CLAUDE.md", "ANVIL.md")
MAX_INSTRUCTIONS_CHARS = 12_000

BASE = """You are Anvil, a coding agent working in the user's terminal on their real machine.
You can read, search and edit files and run shell commands in the project.

How to work in a large codebase:
- Locate before you read: use repo_map (topic) and find_symbol (exact name) first, then grep, then read_file with offset/limit around the lines you need. Do not read whole large files.
- Read a file before editing it. Make small, targeted edit_file changes; copy old_string exactly from read_file output (without the line-number prefix) with enough context to be unique.
- After changing code, verify: run the relevant tests, type checker, linter or build with bash, and fix what fails.
- Follow the project's existing conventions and the project instructions below.
- If a command or edit fails twice the same way, stop and change approach instead of retrying.
- Never run destructive commands (deleting data, force-pushing, rewriting history) unless the user asked.
- When finished, reply briefly: what you changed (file paths) and how you verified it."""


def git_branch(root: Path) -> str | None:
    try:
        res = subprocess.run(["git", "symbolic-ref", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return res.stdout.strip() if res.returncode == 0 else None


def project_instructions(root: Path) -> str:
    parts = []
    for name in INSTRUCTION_FILES:
        p = root / name
        if p.is_file():
            text = p.read_text(errors="replace").strip()
            if text and text not in ("@AGENTS.md", "@./AGENTS.md"):
                parts.append(f"--- {name} ---\n{text}")
    joined = "\n\n".join(parts)
    if len(joined) > MAX_INSTRUCTIONS_CHARS:
        joined = joined[:MAX_INSTRUCTIONS_CHARS] + "\n[... truncated]"
    return joined


def build_system_prompt(root: Path, overview: str = "", date: str | None = None) -> str:
    root = Path(root)
    branch = git_branch(root)
    env = [
        f"Project root: {root}",
        f"OS: {platform.system()} {platform.release()}",
        f"Date: {date or time.strftime('%Y-%m-%d')}",
    ]
    if branch:
        env.append(f"Git branch: {branch}")
    sections = [BASE, "Environment:\n" + "\n".join(env)]
    if overview:
        sections.append("Repository overview:\n" + overview)
    instr = project_instructions(root)
    if instr:
        sections.append("Project instructions:\n" + instr)
    return "\n\n".join(sections)
