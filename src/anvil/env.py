"""Load API keys from .env files without overriding variables already set.

Looked up in order: <project>/.env, then ~/.config/anvil/.env.
Values are never printed.

A project's .env comes with the project, so it may be someone else's: only API keys and a few harmless
settings are taken from it. Anything else (OPENAI_BASE_URL, PATH, HTTPS_PROXY ...) could send the
user's keys and code to another server, and is ignored there. The user's own file may set anything.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import MutableMapping

API_KEYS = {"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"}
PROJECT_VARS = API_KEYS | {"ANVIL_GROQ_MIN_INTERVAL", "OLLAMA_NUM_CTX", "OLLAMA_TEXT_TOOLS"}
_loaded_keys: set[str] = set()  # API keys Anvil put into its own environment


def note_loaded_key(name: str) -> None:
    if name in API_KEYS:
        _loaded_keys.add(name)


def loaded_keys() -> set[str]:
    """API keys that Anvil loaded itself, as opposed to ones the user exported in their shell."""
    return set(_loaded_keys)


def parse_dotenv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:]
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        if key:
            out[key] = val
    return out


def load_env(root: Path, env: MutableMapping[str, str] | None = None, home: Path | None = None) -> list[str]:
    """Returns the names of variables that were set."""
    env = os.environ if env is None else env
    home = Path.home() if home is None else home
    loaded: list[str] = []
    project = Path(root) / ".env"
    for path in (project, home / ".config" / "anvil" / ".env"):
        try:
            values = parse_dotenv(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        for k, v in values.items():
            if path == project and k not in PROJECT_VARS:
                continue
            if k not in env and v:
                env[k] = v
                if env is os.environ:
                    note_loaded_key(k)
                loaded.append(k)
    return loaded
