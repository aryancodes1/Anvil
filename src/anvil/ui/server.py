"""Local VS Code-style web UI for Anvil.

A standard-library HTTP server bound to 127.0.0.1. Every API call must carry
the per-launch token (X-Anvil-Token header), so other web pages open in the
browser cannot drive the agent or read files through localhost.

API
  GET  /                      the page (token injected)
  GET  /api/info              model, root, mode, providers
  GET  /api/tree?path=        one directory level (lazy explorer)
  GET  /api/file?path=        file text
  GET  /api/browse?path=      sub-folders, for Open Folder
  POST /api/open              {path}  switch the workspace folder
  PUT  /api/file              {path, content}  save from the editor
  POST /api/run               {command}  one-shot command (fallback terminal where there is no PTY)
  POST /api/term/open         {cols, rows}  start a login shell on a real PTY -> {id}
  GET  /api/term/stream?id=&from=  its output from byte offset `from`, streamed as Server-Sent Events
                              ({o: next offset, d: base64 bytes} ... then {exit: code})
  POST /api/term/input        {id, data}  keystrokes (Ctrl+C is "\x03")
  POST /api/term/resize       {id, cols, rows}
  POST /api/term/close        {id}  hang up: the shell and what it runs get SIGHUP
  GET  /api/term/list         open terminals
  POST /api/chat              {text}  agent turn, streamed as Server-Sent Events
  POST /api/approve           {id, answer}  answer a permission request
  POST /api/model             {spec}  switch provider/model
  POST /api/mode              {mode}
  POST /api/fs {op: create|rename|delete|duplicate|reveal, path, to?, dir?}
  POST /api/review {path, action: keep|undo} | /api/undo | /api/clear
  POST /api/stop              end the running agent turn (also answers open permission requests "no")
  GET  /api/reviews  pending agent edits with their original content
  GET  /api/settings          which API keys are set (never the keys), Ollama host + models, recent folders
  POST /api/keys              {provider, key}  save a key on this machine ("" removes it)
  POST /api/ollama            {host}  set the Ollama server and list its models
  POST /api/ollama/pull       {model}  start downloading a model in the background
  GET  /api/ollama/pulls      progress of each download (bytes done / total, status, error)
  POST /api/ollama/forget     {model}  drop a finished or failed download from the list
  POST /api/pick              show the system folder dialog, return the chosen path
  GET  /api/usage             tokens used: this session (by model), today, last 7 days, all time; context fill
  POST /api/usage/clear       forget the saved history (this session's counts stay)
  GET  /api/hello             no token: lets the hosted page see that Anvil is running

The page can also be served from the hosted site (Vercel). Then it calls this server from another
origin: only origins in `allowed_origins` get CORS headers, and the token is still required.
"""
from __future__ import annotations

import base64
import errno
import json
import os
import queue
import secrets
import shutil
import subprocess
import sys
import threading
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from ..agent import Agent, Event
from ..context import ContextManager
from ..cost import CostTracker, UsageHistory
from ..index.repomap import RepoIndex
from ..index.walker import SKIP_DIRS
from ..permissions import MODES, Permissions, readable
from ..prompts import build_system_prompt
from ..providers import PROVIDERS, ProviderError, list_models, make_provider
from ..providers.ollama_provider import OllamaClient, PullProgress, ollama_host
from ..settings import KEY_VARS, Settings, config_dir, pick_folder, recommend_models, total_ram_gb
from ..session import Session
from ..tools import ToolContext, ToolError, default_registry
from ..tools.base import decode
from ..tools.bash import WRITES_FILES
from ..tools.files import read_text, write_text
from . import pty_term
from ..verify import all_passed, configured_checks, is_test_path, run_checks

STATIC = Path(__file__).parent / "static"
MAX_EDITOR_BYTES = 5_000_000
PERMISSION_TIMEOUT = 600
MAX_OPENED = 5  # editor tabs one tool call may open
HEARTBEAT = 5  # seconds between SSE keep-alive comments; a failed write means the page went away
WEB_URL = os.environ.get("ANVIL_WEB_URL", "https://anvil-ui.vercel.app").rstrip("/")  # the hosted page


def default_origins() -> set[str]:
    extra = [o.strip().rstrip("/") for o in os.environ.get("ANVIL_ALLOWED_ORIGINS", "").split(",") if o.strip()]
    return {WEB_URL, *extra}


def load_config(root: Path) -> dict[str, Any]:
    from ..cli import load_config as _load
    return _load(root)



class UIState:
    """Everything one UI window shares: workspace, agent, and the chat stream."""

    def __init__(self, root: Path, model: str | None = None, mode: str = "ask",
                 provider_factory: Callable[..., Any] = make_provider, compact_at: int = 120_000,
                 verify_rounds: int = 3, settings: Settings | None = None,
                 allowed_origins: set[str] | None = None,
                 picker: Callable[[], str | None] = pick_folder) -> None:
        self.token = secrets.token_urlsafe(24)
        self.settings = settings or Settings()
        self.settings.apply()
        self.allowed_origins = default_origins() if allowed_origins is None else allowed_origins
        self.picker = picker
        self.pulls: dict[str, PullProgress] = {}  # model downloads, newest last
        self.provider_factory = provider_factory
        self.permissions = Permissions(mode, ask=self._ask, live_edits=True)
        self.registry = default_registry()
        self.history = UsageHistory(config_dir() / "usage.json")
        self.cost = CostTracker(on_record=self._usage_recorded)
        self.compact_at = compact_at
        self.verify_rounds = verify_rounds
        self.events: queue.Queue | None = None  # the open chat stream, if any
        self.pending: dict[str, dict[str, Any]] = {}  # permission id -> {"event", "answer"}
        self.busy = threading.Lock()
        self.terminals = pty_term.Terminals()
        self.provider = self._provider(model)
        self._set_root(Path(root))

    def _set_root(self, root: Path) -> None:
        self.reviews: dict[str, str | None] = {}  # abs path -> content before the agent touched it (None: new file)
        self.review_notes: list[str] = []  # undone files, told to the agent on its next turn
        self._ckpt_seen = 0
        self.root = root.expanduser().resolve()
        self.ctx = ToolContext(root=self.root, permissions=self.permissions,
                               config_checks=configured_checks(self.root, load_config(self.root)))
        # the terminal panel has its own working directory; it shares the file memory, so shell
        # changes there still invalidate the agent's reads
        self.term_ctx = ToolContext(root=self.root, file_state=self.ctx.file_state, state_dir=self.ctx.state_dir,
                                    track_shell=False)  # the user's own commands are not the agent's changes
        self.index = RepoIndex(self.root, self.ctx.state_dir / "index.json")
        self.agent = self._new_agent()

    def open_folder(self, path: str) -> None:
        """Switch the workspace (like VS Code's File > Open Folder). Starts a new conversation."""
        target = Path(path).expanduser().resolve()
        if not target.is_dir():
            raise ToolError(f"not a folder: {path}")
        with self.idle("opening another folder"):
            self._set_root(target)
            self.permissions.always.clear()  # "Always allow" was given for the other project
            self.terminals.close_all()  # their shells sit in the old folder
        self.settings.add_recent(str(target))

    def pick(self) -> dict[str, Any]:
        """The system's own folder dialog (Finder on macOS). None when the user cancels."""
        try:
            return {"path": self.picker()}
        except RuntimeError as e:
            raise ToolError(str(e))

    @contextmanager
    def idle(self, what: str):
        """Hold the agent lock for a state change, refusing while a turn runs."""
        if not self.busy.acquire(blocking=False):
            raise ToolError(f"wait for the agent to finish (or press Stop) before {what}")
        try:
            yield
        finally:
            self.busy.release()

    def browse(self, path: str = "") -> dict[str, Any]:
        """Sub-folders of a folder, for the Open Folder dialog."""
        home = Path.home()
        base = Path(path).expanduser().resolve() if path else (home / "Desktop" if (home / "Desktop").is_dir() else home)
        if not base.is_dir():
            raise ToolError(f"not a folder: {path}")
        dirs = []
        try:
            for p in base.iterdir():
                if p.name.startswith(".") or not p.is_dir():
                    continue
                dirs.append({"name": p.name, "path": str(p)})
        except PermissionError:
            raise ToolError(f"no permission to read {base}")
        dirs.sort(key=lambda d: d["name"].lower())
        places = [{"name": n, "path": str(home / n)} for n in ("Desktop", "Documents", "Downloads") if (home / n).is_dir()]
        places.insert(0, {"name": "Home", "path": str(home)})
        recent = [{"name": Path(p).name or p, "path": p} for p in self.settings.recent()]
        return {"path": str(base), "parent": str(base.parent) if base.parent != base else None,
                "dirs": dirs, "places": places, "recent": recent}

    # ---- settings: keys and Ollama, saved on this machine ----
    def settings_info(self, with_models: bool = True) -> dict[str, Any]:
        models = list_models() if with_models else []
        return {"keys": self.settings.key_status(), "ollama": {"host": ollama_host(), "models": models,
                "running": bool(models) or self._ollama_up(), **self.model_picks(models)},
                "recent": self.settings.recent()}

    def model_picks(self, installed: list[str]) -> dict[str, Any]:
        """Models to pull that fit this computer's memory, best first."""
        if not hasattr(self, "_ram"):
            self._ram = total_ram_gb()
        return {"ram_gb": round(self._ram) if self._ram else None, "recommended": recommend_models(self._ram, installed)}

    @staticmethod
    def _ollama_up() -> bool:
        try:
            OllamaClient().models(timeout=1)
            return True
        except Exception:
            return False

    def set_key(self, provider: str, key: str) -> dict[str, Any]:
        try:
            self.settings.set_key(provider, key)
        except ValueError as e:
            raise ToolError(str(e))
        current = getattr(self.provider, "name", "")
        spec = None
        if current == provider:
            spec = f"{provider}:{self.provider.model}"  # rebuild: its client holds the old key
        elif key.strip() and current != "ollama" and not os.environ.get(KEY_VARS.get(current, ""), ""):
            spec = provider  # the model in use has no key: switch to the provider that now has one
        if spec:
            try:
                self.set_model(spec)
            except (ToolError, ProviderError):
                pass
        return self.settings_info(with_models=False)

    def set_ollama(self, host: str) -> dict[str, Any]:
        self.settings.set_ollama_host(host)
        try:
            models = OllamaClient().models(timeout=3)
        except ProviderError as e:
            raise ToolError(str(e))
        return {"host": ollama_host(), "models": models, "running": True, **self.model_picks(models)}

    def pull_model(self, name: str) -> dict[str, Any]:
        """Start downloading a model in the background; follow it with pull_status()."""
        name = name.strip()
        if not name or any(c.isspace() for c in name):
            raise ToolError("type a model name, e.g. qwen2.5-coder:7b")
        current = self.pulls.get(name)
        if current and not current.done and not current.error:
            return current.to_dict()  # already downloading
        progress = self.pulls[name] = PullProgress(name)

        def work() -> None:
            try:
                for chunk in OllamaClient().pull(name):
                    progress.update(chunk)
                if not progress.done:
                    progress.error = "Ollama stopped before the download finished"
            except Exception as e:
                progress.error = str(e)

        threading.Thread(target=work, daemon=True).start()
        return progress.to_dict()

    def pull_status(self) -> dict[str, Any]:
        pulls = [p.to_dict() for p in self.pulls.values()]
        finished = any(p["done"] for p in pulls)
        models = list_models() if finished else []
        return {"pulls": pulls, **({"models": models, **self.model_picks(models)} if finished else {})}

    def forget_pull(self, name: str) -> None:
        p = self.pulls.get(name)
        if p and (p.done or p.error):
            self.pulls.pop(name)

    # ---- token usage ----
    def _usage_recorded(self, model: str, usage: Any, dollars: float | None) -> None:
        self.history.record(model, usage, dollars)
        self._push({"type": "usage", "model": model, "call": {"input": usage.input_tokens, "output": usage.output_tokens,
                    "cache_read": usage.cache_read_tokens, "cache_write": usage.cache_write_tokens},
                    "session": self.cost.to_dict(), "context": {"used": usage.context_tokens, "limit": self.agent.compact_limit}})

    def usage(self) -> dict[str, Any]:
        return {"session": self.cost.to_dict(), "history": self.history.summary(),
                "context": {"used": getattr(self.agent, "last_prompt_tokens", 0), "limit": self.agent.compact_limit}}

    def clear_usage_history(self) -> dict[str, Any]:
        self.history.clear()
        return self.usage()

    # ---- agent wiring ----
    def _provider(self, spec: str | None):
        return self.provider_factory(spec, on_text=lambda t: self._push({"type": "text", "text": t}))

    def _new_agent(self) -> Agent:
        try:
            self.index.refresh()
            overview = self.index.overview()
        except Exception:
            overview = ""
        return Agent(self.provider, self.registry, self.ctx,
                     build_system_prompt(self.root, overview, checks=self.ctx.checks()),
                     context=ContextManager(self.compact_at), cost=self.cost,
                     session=Session(self.ctx.state_dir / "sessions"), on_event=self._on_event,
                     verify_rounds=self.verify_rounds)

    def _push(self, event: dict[str, Any]) -> None:
        q = self.events
        if q is not None:
            q.put(event)

    def _on_event(self, ev: Event) -> None:
        data = dict(ev.data)
        if ev.kind == "tool_start":
            tool = self.registry.tools.get(data["name"])
            data["summary"] = tool.describe(data["args"]) if tool else ""
        if ev.kind == "tool_end":
            data["content"] = data["content"][:4000]
            self._push_file_changes()
        if ev.kind == "summary":
            data["tests"] = [p for p in data["changed"] if is_test_path(p)]
        self._push({"type": ev.kind, **data})

    # ---- live edits: the agent writes real files; the user keeps or undoes them in the editor ----
    def _push_file_changes(self) -> None:
        cps = self.ctx.file_state.checkpoints
        if len(cps) < self._ckpt_seen:
            self._ckpt_seen = len(cps)
        changed = []
        for path, previous in cps[self._ckpt_seen:]:
            self.reviews.setdefault(path, previous)
            if path not in changed:
                changed.append(path)
        self._ckpt_seen = len(cps)
        for path in changed:  # a command may change many files: list them all, but open only a few
            self._push({"type": "file_changed", "open": len(changed) <= MAX_OPENED, **self._review_entry(path)})

    def _review_entry(self, path: str) -> dict[str, Any]:
        p = Path(path)
        original = self.reviews.get(path)
        try:
            content = read_text(p) if p.is_file() else ""
        except (ToolError, OSError):  # turned binary or unreadable: must not end the agent's turn
            content = ""
        return {"path": str(p.relative_to(self.root)), "original": original or "", "new": original is None,
                "deleted": not p.exists(), "content": content}

    def pending_reviews(self) -> list[dict[str, Any]]:
        return [self._review_entry(p) for p in self.reviews]

    def review(self, rel: str, action: str) -> dict[str, Any]:
        with self.idle("reviewing changes"):
            return self._review(rel, action)

    def undo_last(self) -> dict[str, Any]:
        """The Agent panel's Undo: revert the agent's most recent change and tell it on the next turn."""
        with self.idle("undoing"):
            fs = self.ctx.file_state
            restored = fs.undo()
            if restored:
                if not any(c[0] == restored for c in fs.checkpoints):
                    self.reviews.pop(restored, None)
                fs.forget(Path(restored))  # the agent must re-read it before editing again
                rel = str(Path(restored).relative_to(self.root)) if Path(restored).is_relative_to(self.root) else restored
                if rel not in self.review_notes:
                    self.review_notes.append(rel)
            self._ckpt_seen = len(fs.checkpoints)
            return {"restored": restored}

    def stop(self) -> bool:
        """Stop the running turn: answer open permission requests "no" and end before the next step."""
        running = self.busy.locked()
        self.agent.stop()
        for waiter in list(self.pending.values()):
            waiter["answer"] = "no"
            waiter["event"].set()
        return running

    def _review(self, rel: str, action: str) -> dict[str, Any]:
        """Keep or undo the agent's changes to one file (all of them since the last Keep)."""
        path = str(self.ctx.resolve(rel))
        if path not in self.reviews:
            raise ToolError(f"no pending agent changes to {rel}")
        if action not in ("keep", "undo"):
            raise ToolError("action must be keep or undo")
        fs = self.ctx.file_state
        p = Path(path)
        if action == "undo" and p.is_file() and not fs.is_agents(p, decode(p.read_bytes())):
            raise ToolError(f"{rel} was edited after the agent's change; undoing would lose that edit. "
                            "Keep the file and change it by hand instead.")
        original = self.reviews.pop(path)
        if action == "undo":
            if original is None:
                if p.exists():
                    p.unlink()
            else:
                write_text(p, original)
            fs.forget(p)  # the agent must re-read it before editing again
            fs.changes += 1
            self.review_notes.append(rel)
        fs.checkpoints = [c for c in fs.checkpoints if c[0] != path]  # /undo no longer replays these
        self._ckpt_seen = len(fs.checkpoints)
        return {"path": rel, "action": action}

    def _ask(self, tool: str, summary: str) -> str:
        """Called from the agent thread: ask the browser and wait for the answer."""
        if self.events is None or self.agent.stop_requested:
            return "no"
        pid = uuid.uuid4().hex[:10]
        waiter = {"event": threading.Event(), "answer": "no"}
        self.pending[pid] = waiter
        self._push({"type": "permission", "id": pid, "tool": tool, "summary": readable(summary, 20_000)})
        waiter["event"].wait(PERMISSION_TIMEOUT)
        self.pending.pop(pid, None)
        return waiter["answer"]

    def approve(self, pid: str, answer: str) -> bool:
        waiter = self.pending.get(pid)
        if not waiter:
            return False
        waiter["answer"] = answer if answer in ("yes", "no", "always") else "no"
        waiter["event"].set()
        return True

    def chat(self, text: str) -> queue.Queue:
        """Start an agent turn in a worker thread; events arrive on the returned queue."""
        if not self.busy.acquire(blocking=False):
            raise RuntimeError("the agent is already working")
        q: queue.Queue = queue.Queue()
        self.events = q
        self._ckpt_seen = len(self.ctx.file_state.checkpoints)
        if self.review_notes:
            text = (f"[The user undid your changes to: {', '.join(self.review_notes)}. "
                    "Those files are back to their earlier content.]\n\n" + text)
            self.review_notes = []

        def work() -> None:
            last = {"type": "error", "text": "the turn ended unexpectedly"}
            try:
                result = self.agent.run(text)
                last = {"type": "done", "text": result, "cost": self.cost.report()}
            except Exception as e:
                last = {"type": "error", "text": f"{type(e).__name__}: {e}"}
            finally:
                self.events = None
                self.busy.release()  # before "done": the page may send the next message at once
                q.put(last)
                q.put(None)

        threading.Thread(target=work, daemon=True).start()
        return q

    # ---- workspace ----
    def tree(self, rel: str) -> list[dict[str, Any]]:
        base = self.ctx.resolve(rel or ".")
        if not base.is_relative_to(self.root) or not base.is_dir():
            raise ToolError(f"not a folder in the project: {rel}")
        items = []
        for p in base.iterdir():
            if p.name in SKIP_DIRS or p.name == ".DS_Store":
                continue
            items.append({"name": p.name, "path": str(p.relative_to(self.root)), "dir": p.is_dir()})
        items.sort(key=lambda i: (not i["dir"], i["name"].lower()))
        return items

    def read(self, rel: str) -> dict[str, Any]:
        p = self.ctx.resolve(rel)
        if not p.is_relative_to(self.root) or not p.is_file():
            raise ToolError(f"not a file in the project: {rel}")
        if p.stat().st_size > MAX_EDITOR_BYTES:
            raise ToolError("file too large for the editor")
        text = read_text(p)
        return {"path": rel, "content": text}

    def save(self, rel: str, content: str) -> None:
        p = self.ctx.resolve(rel, for_write=True)
        if not isinstance(content, str):
            raise ToolError("content must be text")
        write_text(p, content)
        self.ctx.file_state.user_saved.add(str(p))
        # the agent has not seen the user's version: it must read the file again before editing it,
        # and a passing verification no longer covers the code
        self.ctx.file_state.forget(p)
        self.ctx.file_state.changes += 1

    # ---- Explorer file operations (always inside the workspace) ----
    def _ws_path(self, rel: str, *, allow_root: bool = False) -> Path:
        """A workspace path without following a final symlink (so deleting a link removes the link)."""
        if not rel or not rel.strip():
            if allow_root:
                return self.root
            raise ToolError("path is required")
        if Path(rel).is_absolute():
            raise ToolError("use a path relative to the workspace")
        p = Path(os.path.normpath(self.root / rel))
        if p == self.root:
            if allow_root:
                return p
            raise ToolError("that is the workspace folder itself")
        if not p.is_relative_to(self.root) or not p.parent.resolve().is_relative_to(self.root):
            raise ToolError(f"outside the workspace: {rel}")
        return p

    def _rel(self, p: Path) -> str:
        return str(p.relative_to(self.root))

    def create(self, rel: str, folder: bool = False) -> dict[str, Any]:
        p = self._ws_path(rel)
        if p.exists() or p.is_symlink():
            raise ToolError(f"already exists: {rel}")
        if folder:
            p.mkdir(parents=True)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        return {"path": self._rel(p), "dir": folder}

    def rename(self, src: str, dst: str) -> dict[str, Any]:
        """Rename or move (drag-and-drop). The target must not exist."""
        a, b = self._ws_path(src), self._ws_path(dst)
        if not (a.exists() or a.is_symlink()):
            raise ToolError(f"not found: {src}")
        if b.exists() or b.is_symlink():
            raise ToolError(f"already exists: {dst}")
        if a.is_dir() and not a.is_symlink() and b.is_relative_to(a):
            raise ToolError("cannot move a folder into itself")
        b.parent.mkdir(parents=True, exist_ok=True)
        a.rename(b)
        self._moved(a, b)
        return {"from": self._rel(a), "to": self._rel(b)}

    def delete(self, rel: str) -> dict[str, Any]:
        """Send to the system Trash where there is one (macOS ~/.Trash); else to .anvil/trash."""
        p = self._ws_path(rel)
        if not (p.exists() or p.is_symlink()):
            raise ToolError(f"not found: {rel}")
        trash = self.trash_dir()
        trash.mkdir(parents=True, exist_ok=True)
        target = trash / p.name
        n = 1
        while target.exists() or target.is_symlink():
            target = trash / f"{p.stem} {n}{p.suffix}" if not p.is_dir() else trash / f"{p.name} {n}"
            n += 1
        shutil.move(str(p), str(target))
        self._moved(p, None)
        return {"path": rel, "trash": str(target)}

    def trash_dir(self) -> Path:
        mac = Path.home() / ".Trash"
        return mac if sys.platform == "darwin" and mac.is_dir() else self.ctx.state_dir / "trash"

    def duplicate(self, rel: str) -> dict[str, Any]:
        p = self._ws_path(rel)
        if not p.exists():
            raise ToolError(f"not found: {rel}")
        stem, suffix = (p.name, "") if p.is_dir() else (p.stem, p.suffix)
        n, target = 1, p.with_name(f"{stem} copy{suffix}")
        while target.exists():
            n += 1
            target = p.with_name(f"{stem} copy {n}{suffix}")
        if p.is_dir():
            shutil.copytree(p, target, symlinks=True)
        else:
            shutil.copy2(p, target)
        return {"path": self._rel(target)}

    def reveal(self, rel: str) -> dict[str, Any]:
        p = self._ws_path(rel, allow_root=True)
        if not p.exists():
            raise ToolError(f"not found: {rel}")
        if sys.platform == "darwin":
            cmd = ["open", "-R", str(p)]
        elif sys.platform.startswith("win"):
            cmd = ["explorer", "/select,", str(p)]
        else:
            cmd = ["xdg-open", str(p if p.is_dir() else p.parent)]
        self.launch(cmd)
        return {"path": rel, "absolute": str(p)}

    @staticmethod
    def launch(cmd: list[str]) -> None:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _moved(self, old: Path, new: Path | None) -> None:
        """Keep the agent's file memory and pending reviews in step with a move or delete."""
        fs = self.ctx.file_state
        for key in list(fs._seen):
            if key == str(old) or key.startswith(str(old) + os.sep):
                fs._seen.pop(key)  # the agent must re-read before editing
        for key in list(fs._written):
            if key == str(old) or key.startswith(str(old) + os.sep):
                digest = fs._written.pop(key)
                if new is not None:
                    fs._written[str(new) + key[len(str(old)):]] = digest
        for key in list(self.reviews):
            if key == str(old) or key.startswith(str(old) + os.sep):
                original = self.reviews.pop(key)
                if new is not None:
                    self.reviews[str(new) + key[len(str(old)):]] = original
        fs.checkpoints = [c for c in fs.checkpoints if not (c[0] == str(old) or c[0].startswith(str(old) + os.sep))]
        self._ckpt_seen = len(fs.checkpoints)
        fs.changes += 1

    def run(self, command: str) -> dict[str, Any]:
        # The terminal is the user's own hand on the shell: no permission prompt, deny list still applies.
        from ..permissions import is_denied
        if is_denied(command):
            return {"output": "refused: command matches the deny list", "error": True, "cwd": str(self.term_ctx.cwd)}
        try:
            res = self.registry.tools["bash"].run({"command": command}, self.term_ctx)
        except ToolError as e:
            return {"output": str(e), "error": True, "cwd": str(self.term_ctx.cwd)}
        return {"output": res.content, "error": res.is_error, "cwd": str(self.term_ctx.cwd)}

    def open_terminal(self, cols: Any = 80, rows: Any = 24) -> dict[str, Any]:
        term = self.terminals.open(self.root, cols, rows, on_line=self._terminal_line)
        return term.info()

    def _terminal_line(self, line: str) -> None:
        if WRITES_FILES.search(line):
            self.ctx.file_state.changes += 1  # may have changed files: verification is due again

    def verify_now(self) -> dict[str, Any]:
        """The Verify button: run the project's checks outside any agent turn."""
        checks = self.ctx.checks()
        if not checks:
            return {"passed": False, "results": [], "error": "no checks detected for this project"}
        if not self.busy.acquire(blocking=False):
            raise ToolError("the agent is working; it verifies on its own")
        try:
            results = run_checks(checks, self.root)
            self.ctx.record_verification(results)
        finally:
            self.busy.release()
        return {"passed": all_passed(results), "results": [r.to_dict() for r in results]}

    def info(self) -> dict[str, Any]:
        return {"checks": [{"name": c.name, "command": c.command} for c in self.ctx.checks()],
                "verified": self.ctx.is_verified if self.ctx.file_state.changes else None,
                "root": str(self.root), "name": self.root.name, "model": self.provider.label,
                "mode": self.permissions.mode, "modes": list(MODES), "providers": list(PROVIDERS), "local_models": list_models(),
                "cost": self.cost.report(), "usage": self.cost.to_dict(), "busy": self.busy.locked(), "branch": self.branch(),
                "keys": {p: k["set"] for p, k in self.settings.key_status().items()},
                "pty": pty_term.available()}

    def branch(self) -> str | None:
        """The workspace's current git branch, or None outside a repository."""
        try:
            r = subprocess.run(["git", "symbolic-ref", "--short", "HEAD"], cwd=self.root,
                               capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() or None if r.returncode == 0 else None

    def set_model(self, spec: str) -> None:
        with self.idle("switching model"):
            self.provider = self._provider(spec)
            self.agent.provider = self.provider

    def clear(self) -> None:
        with self.idle("starting a new conversation"):
            self.ctx.plan = []
            self.ctx.learned_checks = []
            self.agent = self._new_agent()


# answered with a 400 and the reason; TypeError and the like are JSON fields of the wrong type
BAD_REQUEST = (ToolError, ProviderError, OSError, TypeError, ValueError, AttributeError)


def make_handler(state: UIState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "anvil-ui"

        def log_message(self, *args: Any) -> None:  # keep the terminal quiet
            pass

        # ---- the hosted page calls from another origin ----
        def _origin(self) -> str:
            return (self.headers.get("Origin") or "").rstrip("/")

        def _origin_ok(self) -> bool:
            """No Origin (same-origin GET, scripts), our own origin, or an allowed hosted page."""
            origin = self._origin()
            if not origin or origin in state.allowed_origins:
                return True
            own = {f"http://{self.headers.get('Host', '')}"}
            if origin in own:
                return True
            self._json(403, {"error": f"origin {origin} is not allowed"})
            return False

        def end_headers(self) -> None:
            origin = self._origin()
            if origin and origin in state.allowed_origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            # no other site may show this page in a frame and trick the user into clicking "Allow"
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.send_header("X-Content-Type-Options", "nosniff")
            super().end_headers()

        def do_OPTIONS(self) -> None:
            if not self._local_host():
                return
            if self._origin() not in state.allowed_origins:
                return self._json(403, {"error": "origin not allowed"})
            self.send_response(204)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Anvil-Token")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        # ---- helpers ----
        def _json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict[str, Any] | None:
            """The JSON object sent, or None after answering 400 for a body that is not one."""
            try:
                n = int(self.headers.get("Content-Length") or 0)
                data = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except (ValueError, UnicodeDecodeError):
                data = None
            if not isinstance(data, dict):
                self._json(400, {"error": "invalid JSON body: send a JSON object"})
                return None
            return data

        def _local_host(self) -> bool:
            """Refuse requests whose Host is not localhost (blocks DNS-rebinding attacks)."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
            if host in ("127.0.0.1", "localhost", "::1"):
                return True
            self._json(403, {"error": "bad host"})
            return False

        def _authorized(self) -> bool:
            if not self._local_host() or not self._origin_ok():
                return False
            if secrets.compare_digest(self.headers.get("X-Anvil-Token", "").encode("utf-8", "replace"),
                                      state.token.encode()):
                return True
            self._json(403, {"error": "missing or wrong token"})
            return False

        def _page(self) -> None:
            html = (STATIC / "index.html").read_text().replace("__ANVIL_TOKEN__", state.token)
            body = html.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        # ---- routes ----
        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self._page() if self._local_host() else None
            if url.path == "/api/hello":
                return self._json(200, {"anvil": True}) if self._local_host() and self._origin_ok() else None
            if not self._authorized():
                return
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/api/info":
                    return self._json(200, state.info())
                if url.path == "/api/tree":
                    return self._json(200, state.tree(q.get("path", "")))
                if url.path == "/api/file":
                    return self._json(200, state.read(q.get("path", "")))
                if url.path == "/api/reviews":
                    return self._json(200, {"reviews": state.pending_reviews()})
                if url.path == "/api/browse":
                    return self._json(200, state.browse(q.get("path", "")))
                if url.path == "/api/usage":
                    return self._json(200, state.usage())
                if url.path == "/api/settings":
                    return self._json(200, state.settings_info())
                if url.path == "/api/ollama/pulls":
                    return self._json(200, state.pull_status())
                if url.path == "/api/term/list":
                    return self._json(200, {"terminals": state.terminals.list()})
                if url.path == "/api/term/stream":
                    return self._stream_term(q.get("id", ""), q.get("from", "0"))
            except KeyError as e:
                return self._json(404, {"error": str(e).strip("'")})
            except BAD_REQUEST as e:
                return self._json(400, {"error": str(e)})
            self._json(404, {"error": "not found"})

        def do_PUT(self) -> None:
            if not self._authorized():
                return
            if urlparse(self.path).path != "/api/file":
                return self._json(404, {"error": "not found"})
            data = self._body()
            if data is None:
                return
            try:
                state.save(data.get("path", ""), data.get("content", ""))
            except BAD_REQUEST as e:
                return self._json(400, {"error": str(e)})
            self._json(200, {"ok": True})

        def do_POST(self) -> None:
            if not self._authorized():
                return
            path = urlparse(self.path).path
            data = self._body()
            if data is None:
                return
            try:
                if path == "/api/chat":
                    return self._stream_chat(data.get("text", ""))
                if path == "/api/run":
                    return self._json(200, state.run(data.get("command", "")))
                if path == "/api/term/open":
                    return self._json(200, state.open_terminal(data.get("cols"), data.get("rows")))
                if path == "/api/term/input":
                    state.terminals.get(str(data.get("id", ""))).write(str(data.get("data", "")))
                    return self._json(200, {"ok": True})
                if path == "/api/term/resize":
                    state.terminals.resize(str(data.get("id", "")), data.get("cols"), data.get("rows"))
                    return self._json(200, {"ok": True})
                if path == "/api/term/close":
                    state.terminals.close(str(data.get("id", "")))
                    return self._json(200, {"ok": True})
                if path == "/api/approve":
                    return self._json(200, {"ok": state.approve(data.get("id", ""), data.get("answer", "no"))})
                if path == "/api/model":
                    state.set_model(data.get("spec", ""))
                    return self._json(200, state.info())
                if path == "/api/mode":
                    if data.get("mode") not in MODES:
                        return self._json(400, {"error": f"mode must be one of {MODES}"})
                    state.permissions.mode = data["mode"]
                    return self._json(200, state.info())
                if path == "/api/open":
                    state.open_folder(data.get("path", ""))
                    return self._json(200, state.info())
                if path == "/api/usage/clear":
                    return self._json(200, state.clear_usage_history())
                if path == "/api/pick":
                    return self._json(200, state.pick())
                if path == "/api/keys":
                    return self._json(200, state.set_key(str(data.get("provider", "")), str(data.get("key", ""))))
                if path == "/api/ollama":
                    return self._json(200, state.set_ollama(str(data.get("host", ""))))
                if path == "/api/ollama/pull":
                    return self._json(200, state.pull_model(str(data.get("model", ""))))
                if path == "/api/ollama/forget":
                    state.forget_pull(str(data.get("model", "")))
                    return self._json(200, {"ok": True})
                if path == "/api/verify":
                    return self._json(200, state.verify_now())
                if path == "/api/stop":
                    return self._json(200, {"stopped": state.stop()})
                if path == "/api/fs" and data.get("op") == "reveal":
                    return self._json(200, state.reveal(data.get("path", "")))
                if path == "/api/fs":
                    with state.idle("changing files"):
                        return self._fs(data)
                if path == "/api/review":
                    return self._json(200, state.review(data.get("path", ""), data.get("action", "")))
                if path == "/api/undo":
                    return self._json(200, state.undo_last())
                if path == "/api/clear":
                    state.clear()
                    return self._json(200, {"ok": True})
            except KeyError as e:
                return self._json(404, {"error": str(e).strip("'")})
            except BAD_REQUEST as e:
                return self._json(400, {"error": str(e)})
            self._json(404, {"error": "not found"})

        def _fs(self, data: dict[str, Any]) -> None:
            op = data.get("op")
            if op == "create":
                return self._json(200, state.create(data.get("path", ""), bool(data.get("dir"))))
            if op == "rename":
                return self._json(200, state.rename(data.get("path", ""), data.get("to", "")))
            if op == "delete":
                return self._json(200, state.delete(data.get("path", "")))
            if op == "duplicate":
                return self._json(200, state.duplicate(data.get("path", "")))
            return self._json(400, {"error": "op must be create, rename, delete, duplicate or reveal"})

        def _stream_term(self, tid: str, start: str) -> None:
            term = state.terminals.get(tid)
            try:
                offset = max(int(start), 0)
            except ValueError:
                offset = 0
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while True:
                data, end = term.read(offset, HEARTBEAT)
                try:
                    if data:
                        offset = end
                        msg = {"o": end, "d": base64.b64encode(data).decode()}
                        self.wfile.write(f"data: {json.dumps(msg)}\n\n".encode())
                    elif not term.alive:
                        self.wfile.write(f"data: {json.dumps({'exit': term.exit_code})}\n\n".encode())
                        self.wfile.flush()
                        return
                    else:
                        self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                except OSError:
                    return  # the page went away; the shell keeps running for when it comes back

        def _stream_chat(self, text: str) -> None:
            if not text.strip():
                return self._json(400, {"error": "empty message"})
            try:
                q = state.chat(text)
            except RuntimeError as e:
                return self._json(409, {"error": str(e)})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while True:
                try:
                    ev = q.get(timeout=HEARTBEAT)
                except queue.Empty:
                    ev = "ping"
                if ev is None:
                    break
                try:
                    if ev == "ping":
                        self.wfile.write(b": ping\n\n")  # SSE comment: finds a closed page within HEARTBEAT s
                    else:
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                except OSError:
                    # the page went away (reload, closed tab, aborted fetch): nobody can answer a
                    # permission card or watch the turn, so stop it instead of blocking for minutes
                    state.stop()
                    break

    return Handler


def serve(state: UIState, host: str = "127.0.0.1", port: int = 7878, tries: int = 1) -> ThreadingHTTPServer:
    """Listen on `port`; when it is taken, try the next `tries - 1` ports, then any free one."""
    candidates = [port + i for i in range(max(tries, 1))] + ([0] if tries > 1 else [])
    for i, p in enumerate(candidates):
        try:
            server = ThreadingHTTPServer((host, p), make_handler(state))
        except OSError as e:
            if e.errno != errno.EADDRINUSE or i == len(candidates) - 1:
                raise
            continue
        server.daemon_threads = True
        return server
    raise OSError(errno.EADDRINUSE, "no free port")


# ---- one running UI per user: a second `anvil --ui` reuses it instead of failing on the port ----
def running_file() -> Path:
    from ..settings import config_dir
    return config_dir() / "running.json"


def record_running(port: int, token: str) -> None:
    path = running_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # holds the token: owner only
    with os.fdopen(fd, "w") as f:
        json.dump({"port": port, "token": token, "pid": os.getpid()}, f)


def clear_running(port: int) -> None:
    try:
        if json.loads(running_file().read_text()).get("port") == port:
            running_file().unlink()
    except (OSError, ValueError, AttributeError):
        pass


def find_running(timeout: float = 2) -> dict[str, Any] | None:
    """The UI this user already has running, if it still answers with its token."""
    import urllib.request
    try:
        info = json.loads(running_file().read_text())
        port, token = int(info["port"]), str(info["token"])
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/info", headers={"X-Anvil-Token": token})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (localhost)
            json.loads(resp.read())
        return {"port": port, "token": token, "pid": info.get("pid")}
    except Exception:
        return None


def open_in_running(running: dict[str, Any], folder: Path, timeout: float = 10) -> str | None:
    """Ask the running UI to open `folder`. Returns an error message, or None when it worked."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{running['port']}/api/open", method="POST",
                                 data=json.dumps({"path": str(folder)}).encode(),
                                 headers={"X-Anvil-Token": running["token"], "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout):  # noqa: S310 (localhost)
            return None
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read()).get("error", str(e))
        except ValueError:
            return str(e)
    except OSError as e:
        return str(e)


__all__ = ["UIState", "serve", "make_handler", "find_running", "record_running", "clear_running", "open_in_running"]
