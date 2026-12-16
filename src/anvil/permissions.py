"""Permission modes and the shell-command safety check.

Modes:
  ask       read-only actions run; writes and other commands ask the user (default)
  auto      everything runs except commands on the deny list
  readonly  writes and non-read-only commands are refused
"""
from __future__ import annotations

import re
import shlex
from typing import Any, Callable

MODES = ("ask", "auto", "readonly")

DENY_PATTERNS = [
    # rm -rf on / ~ ~/ $HOME /* (any extra flags such as --no-preserve-root, optional quotes)
    r"\brm\s+(-{1,2}[\w-]+\s+)*-[a-zA-Z]*[rRf][a-zA-Z]*\s+(-{1,2}[\w-]+\s+)*[\"']?(/|~|\$HOME|\$\{HOME\})/?\*?[\"']?(\s|$|;|&|\|)",
    r"\bmkfs(\.\w+)?\b",
    r"\bdd\b.*\bof=/dev/",
    r":\(\)\s*\{\s*:\|:&\s*\};:",  # fork bomb
    r"\b(shutdown|reboot|halt)\b",
    r"\b(curl|wget)\b[^|]*\|\s*(sudo\s+)?(ba|z)?sh\b",  # pipe remote script to a shell
    r"\bgit\s+push\b.*(--force|-f\b).*\b(main|master)\b",
    r"\bchmod\s+(-R\s+)?777\s+/",
    r">\s*/dev/sd[a-z]",
]

READ_ONLY_COMMANDS = {
    "ls", "cat", "head", "tail", "wc", "pwd", "echo", "which", "file", "stat", "tree", "du", "df",
    "grep", "rg", "ag", "find", "fd", "sort", "uniq", "cut", "diff", "printenv", "date",
    "whoami", "uname", "basename", "dirname", "realpath", "true", "type",
}  # not env (runs any program) or less (has a `!` shell escape)
READ_ONLY_GIT = {"status", "diff", "log", "show", "branch", "blame", "ls-files", "rev-parse", "remote", "grep"}
FIND_WRITES = {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"}
# `git branch` flags whose next word is a value, not a branch to create
GIT_BRANCH_VALUE_FLAGS = {"--contains", "--no-contains", "--merged", "--no-merged", "--sort", "--format",
                          "--points-at", "-l", "--list"}
GIT_BRANCH_READ_FLAGS = {"-a", "-r", "-v", "-vv", "--all", "--remotes", "--show-current", "--verbose",
                         "--color", "--no-color", "--column", "--no-column", "-i", "--ignore-case"}


def _git_read_only(words: list[str]) -> bool:
    if len(words) < 2 or words[1] not in READ_ONLY_GIT:
        return False
    sub, rest = words[1], words[2:]
    if any(w == "--output" or w.startswith("--output=") for w in rest):
        return False
    if sub == "branch":  # only listing forms: `git branch x`, -d, -m, -u ... change the repo
        listing_patterns = False
        prev = ""
        for w in rest:
            flag = w.split("=", 1)[0]
            if flag in GIT_BRANCH_VALUE_FLAGS:
                listing_patterns = listing_patterns or flag in ("-l", "--list")
            elif flag in GIT_BRANCH_READ_FLAGS:
                pass
            elif w.startswith("-"):
                return False
            elif not (listing_patterns or prev in GIT_BRANCH_VALUE_FLAGS):
                return False
            prev = w
        return True
    if sub == "remote":
        return not rest or rest[0] in ("-v", "--verbose", "show", "get-url")
    return True

AskFn = Callable[[str, str], str]  # (tool, summary) -> "yes" | "no" | "always"


def is_denied(command: str) -> str | None:
    for pat in DENY_PATTERNS:
        if re.search(pat, command):
            return pat
    return None


def is_read_only_command(command: str) -> bool:
    """True when every segment of the command is a known read-only program, with no redirects
    or substitutions that could write."""
    if re.search(r"(>|`|\$\(|<\(|\btee\b|\n|\r)", command):
        return False
    # a lone `&` backgrounds one command and starts another, so it splits segments too
    for segment in re.split(r"&&|\|\||;|\||&", command):
        segment = segment.strip()
        if not segment:
            continue
        try:
            words = shlex.split(segment)
        except ValueError:
            return False
        if not words:
            continue
        prog = words[0]
        if prog == "git":
            if not _git_read_only(words):
                return False
        elif prog == "find":
            if any(w in FIND_WRITES for w in words):
                return False
        elif prog == "sort":
            if any(w.startswith("--output") or (w.startswith("-") and not w.startswith("--") and "o" in w[1:])
                   for w in words[1:]):
                return False
        elif prog not in READ_ONLY_COMMANDS:
            return False
    return True


LIVE_EDIT_TOOLS = {"edit_file", "write_file"}


class Permissions:
    def __init__(self, mode: str = "ask", ask: AskFn | None = None, live_edits: bool = False) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.ask = ask
        # live_edits: file edits land at once and the user reviews them afterwards (Keep / Undo in the UI)
        self.live_edits = live_edits
        self.always: set[str] = set()  # tools the user allowed for the rest of the session

    def check_bash(self, command: str) -> str:
        """Returns "allow" or a reason it was refused."""
        pat = is_denied(command)
        if pat:
            return f"command matches the deny list ({pat})"
        if is_read_only_command(command):
            return "allow"
        if self.mode == "readonly":
            return "read-only mode: only read-only commands may run"
        if self.mode == "auto" or "bash" in self.always:
            return "allow"
        return self._ask("bash", command)

    def check_tool(self, tool: str, summary: str, args: dict[str, Any] | None = None) -> str:
        if tool == "bash":
            return self.check_bash((args or {}).get("command", summary))
        if tool == "verify":
            # verify runs shell commands: each one gets the same checks as bash
            for cmd in (args or {}).get("commands") or []:
                if isinstance(cmd, str) and cmd.strip():
                    pat = is_denied(cmd)
                    if pat:
                        return f"command matches the deny list ({pat})"
            if self.mode == "readonly":
                return "read-only mode: verify runs project code"
        if self.mode == "readonly":
            return "read-only mode: file changes are disabled"
        if self.mode == "auto" or tool in self.always:
            return "allow"
        if self.live_edits and tool in LIVE_EDIT_TOOLS:
            return "allow"
        return self._ask(tool, summary)

    def _ask(self, tool: str, summary: str) -> str:
        if self.ask is None:
            return "no one to approve this action (use --mode auto to allow it)"
        answer = self.ask(tool, summary)
        if answer == "always":
            self.always.add(tool)
            return "allow"
        if answer == "yes":
            return "allow"
        return "user declined"
