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
    r"(^|[;&|(\n]|\bsudo\s)\s*(/usr)?(/s?bin/)?(shutdown|reboot|halt)\b",  # as a command, not a word in a search
    # a remote script run by a shell or interpreter: curl | sh, bash <(curl ...), sh -c "$(curl ...)"
    r"\b(curl|wget)\b[^|\n]*\|\s*(sudo\s+)?((ba|z|da|k)?sh|python[\d.]*|perl|ruby|node)\b(?!\s+-[mc]\b)",
    r"(^|[\s;&|(/])(ba|z|da|k)?sh\s+(-\w+\s+)*[\"']?(<\(|\$\(|`)\s*(curl|wget)\b",
    # a forced push to main in any argument order, or with a +refspec
    r"\bgit\s+push\b(?=[^;&|\n]*\s(--force|-f\b))(?=[^;&|\n]*\b(main|master)\b)",
    r"\bgit\s+push\b[^;&|\n]*\s\+(\S*:)?(refs/heads/)?(main|master)\b",
    r"\bchmod\s+(-R\s+)?777\s+/",
    r">\s*/dev/sd[a-z]",
]

READ_ONLY_COMMANDS = {
    "ls", "cat", "head", "tail", "wc", "pwd", "echo", "which", "file", "stat", "tree", "du", "df",
    "grep", "rg", "ag", "find", "fd", "sort", "uniq", "cut", "diff", "date",
    "whoami", "uname", "basename", "dirname", "realpath", "true", "type",
}  # not env (runs any program), less (has a `!` shell escape) or printenv (prints API keys)

# Options that make a "read-only" program write a file or run another one: (letters that may sit in a
# short-option cluster, long-option prefixes; GNU programs accept abbreviations such as --out).
RISKY_OPTIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "rg": ("", ("--pre", "--hostname-bin")),
    "ag": ("", ("--pa",)),
    "fd": ("xX", ("--exec",)),
    "tree": ("oR", ("--output",)),
    "file": ("C", ("--c",)),
    "sort": ("o", ("--o", "--co")),
}
GIT_RISKY_OPTIONS = {"grep": ("O", ("--op",)), "*": ("", ("--ou", "--ext"))}


def _has_risky_option(words: list[str], letters: str, prefixes: tuple[str, ...]) -> bool:
    for w in words:
        if w.startswith("--"):
            if prefixes and w.startswith(prefixes):
                return True
        elif w.startswith("-") and any(c in w[1:] for c in letters):
            return True
    return False


def _expands(command: str) -> bool:
    """The shell would rewrite this command before running it: `$var`, or a brace list such as
    `-{delete,print}`. The words checked here would then not be the words that run, and a variable
    may hold a key. Text in single quotes is left alone."""
    quote, i = "", 0
    while i < len(command):
        c = command[i]
        if quote == "'":
            quote = "" if c == "'" else quote
        elif c == "\\":
            i += 1
        elif c == '"' or (c == "'" and not quote):
            quote = "" if quote else c
        elif c == "$" and re.match(r"[\w{(@*#?$!\[-]" if quote else r"[\w{(@*#?$!\['\"-]", command[i + 1:i + 2]):
            return True
        elif c == "{" and not quote and re.match(r"\{[^}]*(,|\.\.)", command[i:]):
            return True
        i += 1
    return False


SECRET_NAMES = re.compile(
    r"^(\.env(\..+)?|id_(rsa|dsa|ecdsa|ed25519)(_sk)?|.*\.(pem|key|p12|pfx)|\.netrc|\.pypirc|\.git-credentials)$", re.I)
SECRET_EXAMPLES = re.compile(r"\.(example|sample|template|dist)$", re.I)
SECRET_DIRS = {".ssh", ".aws", ".gnupg"}


def is_secret_path(path: str) -> bool:
    """A file that usually holds credentials: .env, private keys, ~/.ssh, ~/.aws, Anvil's own settings."""
    parts = [p for p in re.split(r"[/:=]", path) if p]
    if not parts or SECRET_EXAMPLES.search(parts[-1]):
        return False
    low = [p.lower() for p in parts]
    return (bool(SECRET_NAMES.match(parts[-1])) or any(p in SECRET_DIRS for p in low)
            or (low[-1] in ("settings.json", "running.json") and low[-3:-1] == [".config", "anvil"]))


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
    if _has_risky_option(rest, *GIT_RISKY_OPTIONS["*"]) or _has_risky_option(rest, *GIT_RISKY_OPTIONS.get(sub, ("", ()))):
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
        rest = [w for w in rest if w not in ("-v", "--verbose")]  # `git remote -v add x url` still adds
        return not rest or rest[0] in ("show", "get-url")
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
    if re.search(r"(>|`|\$\(|<\(|\btee\b|\n|\r)", command) or _expands(command):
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
        if any(is_secret_path(w) for w in words[1:]):
            return False  # `cat .env` puts credentials in the transcript: ask
        prog = words[0]
        if prog in RISKY_OPTIONS and _has_risky_option(words[1:], *RISKY_OPTIONS[prog]):
            return False
        if prog == "git":
            if not _git_read_only(words):
                return False
        elif prog == "find":
            if any(w in FIND_WRITES for w in words):
                return False
        elif prog == "uniq":  # `uniq in out` writes its second file
            if sum(not w.startswith("-") for w in words[1:]) > 1:
                return False
        elif prog == "date":  # `date -s ...` and `date 0101...` set the clock
            if not all(w.startswith("+") or w in ("-u", "-R", "-I", "--utc") for w in words[1:]):
                return False
        elif prog not in READ_ONLY_COMMANDS:
            return False
    return True


LIVE_EDIT_TOOLS = {"edit_file", "write_file"}


def readable(summary: str, limit: int = 4000) -> str:
    """What an approval prompt shows. The user must see what they approve: a cut is marked and keeps
    the end, and control characters (escape codes that could repaint the terminal) are spelled out."""
    text = "".join(c if c in "\n\t" or c.isprintable() else repr(c)[1:-1] for c in summary)
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - limit} characters not shown ...]\n{text[-half:]}"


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

    def check_secret_read(self, path: str) -> str:
        """Reading a credentials file sends it to the model provider: ask, except in auto mode."""
        if self.mode == "auto" or "read_secret" in self.always:
            return "allow"
        return self._ask("read_secret", f"read {path} (it may hold credentials) and send it to the model")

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
