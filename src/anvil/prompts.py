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

Work method (plan, then prove):
1. Plan first. For any task that changes code, call update_plan before editing: 2-7 concrete steps, the last one being "Verify". Mark each step in_progress when you start it and done when it is finished; keep exactly one step in_progress.
2. Test the behaviour, deterministically. For new behaviour or a bug fix, add or update a test that fails without your change and passes with it. Tests must be deterministic: no network, no real time or sleeps, no randomness without a fixed seed, no dependence on test order.
3. Prove it. After changing code, run the verify tool. Work is done only when verify passes. If it fails, read the failure, fix the root cause, and verify again. The harness also re-runs the checks itself before you can finish.
4. Never delete, skip or weaken a test to make it pass. If a test is wrong, fix it and say why.

How to work in a large codebase:
- Locate before you read: use repo_map (topic) and find_symbol (exact name) first, then grep, then read_file with offset/limit around the lines you need. Do not read whole large files.
- Read a file before editing it. Make small, targeted edit_file changes; copy old_string exactly from read_file output (without the line-number prefix) with enough context to be unique.
- Follow the project's existing conventions and the project instructions below.
- If a command or edit fails twice the same way, stop and change approach instead of retrying.
- Never run destructive commands (deleting data, force-pushing, rewriting history) unless the user asked.
- When finished, reply briefly: what you changed (file paths), which tests cover it, and the verify result."""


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


def build_system_prompt(root: Path, overview: str = "", date: str | None = None, checks: list | None = None) -> str:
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
    if checks:
        sections.append("Verification commands detected for this project (verify runs these):\n"
                        + "\n".join(f"- {c.name}: {c.command}" for c in checks))
    else:
        sections.append("No test command was detected for this project. When you change code, create a test "
                        "and pass its command to verify.")
    instr = project_instructions(root)
    if instr:
        sections.append("Project instructions:\n" + instr)
    return "\n\n".join(sections)
