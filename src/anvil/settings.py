"""User settings saved from the UI: API keys, the Ollama server, recent folders.

Stored on this machine only, in ~/.config/anvil/settings.json (or $ANVIL_CONFIG_DIR), written with
owner-only permissions (0600). Keys never leave this machine except in calls to their own provider,
and the API never sends a key back to the page: only whether one is set and its last 4 characters.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, MutableMapping

KEY_VARS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY"}
MAX_RECENT = 8


def config_dir(env: MutableMapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("ANVIL_CONFIG_DIR") or Path.home() / ".config" / "anvil").expanduser()


class Settings:
    def __init__(self, path: Path | None = None, env: MutableMapping[str, str] | None = None) -> None:
        self.env = os.environ if env is None else env
        self.path = path or config_dir(self.env) / "settings.json"
        self.data: dict[str, Any] = self._load()
        self.from_ui: set[str] = set()  # providers whose key in env came from these settings

    def _load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(self.data, f, indent=2)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)

    def apply(self) -> None:
        """Put saved keys and the Ollama host into the environment. A key typed in the UI wins over one
        exported in the shell, so what the Settings panel shows is what runs."""
        for provider, key in (self.data.get("keys") or {}).items():
            var = KEY_VARS.get(provider)
            if var and key:
                self.env[var] = key
                self.from_ui.add(provider)
        host = self.data.get("ollama_host")
        if host:
            self.env["OLLAMA_HOST"] = host

    # ---- API keys ----
    def set_key(self, provider: str, key: str) -> None:
        if provider not in KEY_VARS:
            raise ValueError(f"no API key for {provider!r}; choose one of {', '.join(KEY_VARS)}")
        key = key.strip()
        if any(c.isspace() for c in key):
            raise ValueError("an API key has no spaces or line breaks")
        keys = self.data.setdefault("keys", {})
        var = KEY_VARS[provider]
        if key:
            keys[provider] = key
            self.env[var] = key
            self.from_ui.add(provider)
        else:
            keys.pop(provider, None)
            if provider in self.from_ui:
                self.env.pop(var, None)
                self.from_ui.discard(provider)
        self._save()

    def key_status(self) -> dict[str, dict[str, Any]]:
        out = {}
        for provider, var in KEY_VARS.items():
            value = self.env.get(var, "")
            source = "ui" if provider in self.from_ui else ("environment" if value else None)
            out[provider] = {"set": bool(value), "hint": ("…" + value[-4:]) if len(value) >= 12 else ("set" if value else ""),
                             "source": source, "variable": var}
        return out

    # ---- Ollama ----
    def set_ollama_host(self, host: str) -> str:
        host = host.strip().rstrip("/")
        if host and not host.startswith(("http://", "https://")):
            host = "http://" + host
        if host:
            self.data["ollama_host"] = host
            self.env["OLLAMA_HOST"] = host
        else:
            self.data.pop("ollama_host", None)
            self.env.pop("OLLAMA_HOST", None)
        self._save()
        return host

    # ---- recent folders ----
    def add_recent(self, path: str) -> None:
        recent = [p for p in self.data.get("recent", []) if p != path]
        self.data["recent"] = [path] + recent[: MAX_RECENT - 1]
        self._save()

    def recent(self) -> list[str]:
        return [p for p in self.data.get("recent", []) if Path(p).is_dir()]


# ---- native folder dialog ----
def _pick_command(platform: str, which: Callable[[str], str | None]) -> list[str] | None:
    if platform == "darwin":
        script = ('set p to POSIX path of (choose folder with prompt "Open a folder in Anvil" '
                  'default location (path to desktop folder))\nreturn p')
        return ["osascript", "-e", "tell me to activate", "-e", script]
    if platform.startswith("win"):
        ps = ("Add-Type -AssemblyName System.Windows.Forms;"
              "$f = New-Object System.Windows.Forms.FolderBrowserDialog;"
              "$f.Description = 'Open a folder in Anvil';"
              "if ($f.ShowDialog() -eq 'OK') { $f.SelectedPath }")
        return ["powershell", "-NoProfile", "-STA", "-Command", ps]
    if which("zenity"):
        return ["zenity", "--file-selection", "--directory", "--title=Open a folder in Anvil"]
    if which("kdialog"):
        return ["kdialog", "--getexistingdirectory", str(Path.home())]
    return None


def pick_folder(run: Callable[..., Any] = subprocess.run, platform: str = sys.platform,
                which: Callable[[str], str | None] | None = None) -> str | None:
    """Show the system's folder chooser. Returns the chosen path, or None when the user cancels.
    Raises RuntimeError when this system has no folder dialog."""
    import shutil
    cmd = _pick_command(platform, which or shutil.which)
    if cmd is None:
        raise RuntimeError("no system folder dialog here (install zenity); type the folder's path instead")
    try:
        r = run(cmd, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"could not open the folder dialog: {e}") from None
    path = (r.stdout or "").strip()
    if r.returncode != 0 or not path:
        return None  # cancelled
    return path.rstrip("/") or "/"


__all__ = ["KEY_VARS", "Settings", "config_dir", "pick_folder"]
