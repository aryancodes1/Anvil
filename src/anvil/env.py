"""Load API keys from .env files without overriding variables already set.

Looked up in order: <project>/.env, then ~/.config/anvil/.env.
Values are never printed.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import MutableMapping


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
    for path in (Path(root) / ".env", home / ".config" / "anvil" / ".env"):
        try:
            values = parse_dotenv(path.read_text())
        except OSError:
            continue
        for k, v in values.items():
            if k not in env and v:
                env[k] = v
                loaded.append(k)
    return loaded
