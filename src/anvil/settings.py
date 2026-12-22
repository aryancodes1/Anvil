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

from .env import note_loaded_key

KEY_VARS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY",
            "gemini": "GEMINI_API_KEY"}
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
                self._set_env_key(var, key)
                self.from_ui.add(provider)
        host = self.data.get("ollama_host")
        if host:
            self.env["OLLAMA_HOST"] = host

    # ---- API keys ----
    def _set_env_key(self, var: str, key: str) -> None:
        self.env[var] = key
        if self.env is os.environ:
            note_loaded_key(var)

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
            self._set_env_key(var, key)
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


# ---- local models that fit this machine ----
# (tag, download GB, RAM needed GB, what it is). Best first; every tag is an exact `ollama pull` name.
# RAM needed leaves room for the OS, the editor and a 32k-token context (a Mac lets the GPU use only
# about 2/3 of memory, so a 14 GB model on a 16 GB Mac would spill to the slow CPU).
MODEL_PICKS: list[tuple[str, float, int, str]] = [
    ("gpt-oss:120b", 65, 96, "OpenAI's open model, strongest local option for agent work"),
    ("qwen3-coder:30b", 19, 32, "Qwen's coding model, fast (mixture of experts), long context"),
    ("devstral:24b", 14, 24, "Mistral's model built for coding agents"),
    ("gpt-oss:20b", 14, 24, "OpenAI's open model, reliable tool calls"),
    ("qwen3:14b", 9.3, 16, "best fit for 16 GB: clean tool calls"),
    ("qwen2.5-coder:14b", 9.0, 16, "strong code writer for 16 GB"),
    ("qwen3:8b", 5.2, 12, "good all-rounder with tool calls"),
    ("qwen2.5-coder:7b", 4.7, 8, "classic 8 GB coder; shaky at multi-step tool use"),
    ("qwen3:4b", 2.5, 8, "small, still calls tools"),
    ("qwen2.5-coder:3b", 1.9, 6, "for small laptops"),
    ("qwen2.5-coder:1.5b", 1.0, 4, "tiny: quick edits only"),
]


def total_ram_gb(platform: str = sys.platform, run: Callable[..., Any] = subprocess.run) -> float | None:
    """Physical memory in GB, or None when it can't be read."""
    try:
        if platform == "darwin":
            out = run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout
            return int(out.strip()) / 1024 ** 3
        if platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024 ** 2
        if platform.startswith("win"):
            import ctypes

            class MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MemStatus()
            st.dwLength = ctypes.sizeof(MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[attr-defined]
            return st.ullTotalPhys / 1024 ** 3
    except Exception:
        return None
    return None


def recommend_models(ram_gb: float | None, installed: list[str] = (), limit: int = 4) -> list[dict[str, Any]]:
    """The best models that fit in this much RAM, best first. Unknown RAM: assume 8 GB."""
    ram = round(ram_gb) if ram_gb else 8
    fits = [m for m in MODEL_PICKS if m[2] <= ram][:limit]
    have = set(installed) | {i.removesuffix(":latest") for i in installed}
    return [{"name": tag, "size_gb": size, "ram_gb": need, "note": note, "installed": tag in have,
             "best": i == 0} for i, (tag, size, need, note) in enumerate(fits)]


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


__all__ = ["KEY_VARS", "MODEL_PICKS", "Settings", "config_dir", "pick_folder", "recommend_models", "total_ram_gb"]
