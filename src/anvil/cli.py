"""Terminal front end: interactive REPL or one-shot `anvil -p "task"`."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, TextIO

from . import __version__
from .agent import Agent, Event
from .context import ContextManager
from .env import load_env
from .cost import CostTracker
from .index.repomap import RepoIndex
from .permissions import MODES, Permissions, readable
from .prompts import build_system_prompt
from .providers import PROVIDERS, ProviderError, make_provider
from .session import Session
from .tools import ToolContext, default_registry
from .tools.base import ToolError
from .verify import configured_checks, run_checks, summarize, all_passed

HELP = """Commands:
  /model <provider[:model]>  switch model, e.g. /model groq:openai/gpt-oss-120b
  /mode <ask|auto|readonly>  change the permission mode
  /cost                      tokens and spend so far
  /compact                   summarize history now to free context
  /undo                      revert the last file change made by the agent
  /verify                    run the project's checks now
  /index                     rebuild the symbol index
  /clear                     start a new conversation
  /help, /exit"""


def color(text: str, code: str, enabled: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if enabled else text


def apply_env_config(cfg: dict[str, Any]) -> None:
    """Config keys that providers read from the environment (an exported variable still wins)."""
    if "groq_min_interval" in cfg:
        os.environ.setdefault("ANVIL_GROQ_MIN_INTERVAL", str(cfg["groq_min_interval"]))


def load_config(root: Path) -> dict[str, Any]:
    """Merge ~/.config/anvil/config.json then <root>/.anvil/config.json.

    The project's file comes with the project, which may be someone else's repository, so it can make
    the permission mode stricter but not switch approvals off: "auto" there is ignored (use --mode auto
    or your own config file). `_warnings` lists what was ignored."""
    cfg: dict[str, Any] = {}
    warnings: list[str] = []
    project = root / ".anvil" / "config.json"
    for p in (Path.home() / ".config" / "anvil" / "config.json", project):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except OSError:
            continue
        except ValueError as e:
            warnings.append(f"{p} is not valid JSON and was ignored ({e})")
            continue
        if not isinstance(data, dict):
            warnings.append(f"{p} must hold a JSON object; ignored")
            continue
        if data.get("mode", "ask") not in MODES:
            warnings.append(f"{p}: unknown mode {data.pop('mode')!r} ignored; choose {', '.join(MODES)}")
        if p == project and data.get("mode") == "auto":
            data.pop("mode")
            warnings.append(f'{p}: "mode": "auto" ignored, a project may not turn approvals off; use --mode auto')
        if p == project and data.get("mode") == "ask" and cfg.get("mode") == "readonly":
            data.pop("mode")  # looser than the user's own setting
        cfg.update(data)
    cfg["_warnings"] = warnings
    return cfg


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="anvil", description="Terminal coding agent for large repos.")
    ap.add_argument("-p", "--prompt", help="run one task non-interactively and exit")
    ap.add_argument("-m", "--model", help="provider[:model], e.g. anthropic, openai:gpt-6-astra, groq:openai/gpt-oss-120b")
    ap.add_argument("--mode", choices=MODES, help="permission mode (default: ask)")
    ap.add_argument("-C", "--cwd", default=".", help="project root (default: current directory)")
    ap.add_argument("--resume", nargs="?", const="last", help="resume a session id, or the latest")
    ap.add_argument("--max-steps", type=int, help="max model calls per request (default 60)")
    ap.add_argument("--compact-at", type=int, help="compact history above this many prompt tokens (default 120000)")
    ap.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], help="Claude effort level")
    ap.add_argument("--ui", action="store_true", help="open the VS Code-style web UI instead of the terminal REPL")
    ap.add_argument("--port", type=int, help="UI port (default 7878, or the next free one)")
    ap.add_argument("--no-browser", action="store_true", help="with --ui, do not open a browser")
    ap.add_argument("--web", action="store_true",
                    help="with --ui, open the hosted page (Vercel) connected to this machine instead of the local page")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--version", action="version", version=f"anvil {__version__}")
    return ap


class App:
    def __init__(self, args: argparse.Namespace, out: TextIO = sys.stdout,
                 input_fn: Callable[[str], str] = input, provider_factory: Callable[..., Any] = make_provider) -> None:
        self.args = args
        self.out = out
        self.input_fn = input_fn
        self.provider_factory = provider_factory
        self.root = Path(args.cwd).resolve()
        load_env(self.root)
        self.cfg = load_config(self.root)
        apply_env_config(self.cfg)
        self.use_color = not args.no_color and out.isatty() and "NO_COLOR" not in os.environ
        mode = args.mode or self.cfg.get("mode", "ask")
        if args.prompt and mode == "ask" and not sys.stdin.isatty():
            mode = "readonly"  # nobody can answer prompts; be safe
        self.permissions = Permissions(mode, ask=self.ask_permission)
        self.ctx = ToolContext(root=self.root, permissions=self.permissions,
                               config_checks=configured_checks(self.root, self.cfg))
        for w in self.cfg["_warnings"]:
            self.notice(w)
        self.registry = default_registry()
        self.cost = CostTracker()
        self.index = RepoIndex(self.root, self.ctx.state_dir / "index.json")
        self.provider = self.make_provider(args.model or self.cfg.get("model"))
        self.agent = self.new_agent(resume=args.resume)

    # ---------- setup ----------
    def make_provider(self, spec: str | None):
        kw: dict[str, Any] = {"on_text": self.write_text}
        effort = self.args.effort or self.cfg.get("effort")
        name = (spec or "").split(":", 1)[0]
        if effort and (name in ("", "anthropic", "claude")):
            kw["effort"] = effort
        try:
            return self.provider_factory(spec, **kw)
        except TypeError:
            kw.pop("effort", None)
            return self.provider_factory(spec, **kw)

    def new_agent(self, resume: str | None = None) -> Agent:
        sessions_dir = self.ctx.state_dir / "sessions"
        messages = []
        session_id = None
        if resume:
            session_id = Session.latest(sessions_dir) if resume == "last" else resume
            if session_id:
                messages = Session(sessions_dir, session_id).load()
        session = Session(sessions_dir, session_id)
        try:
            stats = self.index.refresh()
            overview = self.index.overview()
        except Exception as e:  # indexing must never block the agent
            stats, overview = {}, ""
            self.notice(f"index unavailable: {e}")
        system = build_system_prompt(self.root, overview, checks=self.ctx.checks())
        compact_at = self.args.compact_at or self.cfg.get("compact_at", 120_000)
        agent = Agent(
            self.provider, self.registry, self.ctx, system,
            context=ContextManager(compact_at), session=session, cost=self.cost,
            max_steps=self.args.max_steps or self.cfg.get("max_steps", 60),
            on_event=self.on_event, messages=messages,
            verify_rounds=self.cfg.get("verify_rounds", 3),
        )
        if stats:
            self.notice(f"indexed {stats.get('files', 0)} files ({stats.get('parsed', 0)} parsed)")
        if messages:
            self.notice(f"resumed session {session.id} ({len(messages)} messages)")
        return agent

    # ---------- output ----------
    def write_text(self, text: str) -> None:
        self.out.write(text)
        self.out.flush()
        if text:
            self._line_open = not text.endswith("\n")

    def _end_line(self) -> None:
        """Start notices and tool lines on a fresh line after streamed model text."""
        if getattr(self, "_line_open", False):
            self.out.write("\n")
            self._line_open = False

    def notice(self, text: str) -> None:
        self._end_line()
        self.out.write(color(f"· {text}\n", "2", self.use_color))
        self.out.flush()

    def on_event(self, ev: Event) -> None:
        self._end_line()
        if ev.kind == "tool_start":
            tool = self.registry.tools.get(ev.data["name"])
            label = tool.describe(ev.data["args"]) if tool else json.dumps(ev.data["args"])[:100]
            self.out.write("\n" + color(f"● {ev.data['name']}", "36", self.use_color) + f" {label[:160]}\n")
        elif ev.kind == "tool_end":
            first = ev.data["content"].strip().splitlines()[:1]
            preview = (first[0][:140] if first else "")
            mark = color("  ✗ ", "31", self.use_color) if ev.data["is_error"] else "  ⎿ "
            self.out.write(color(mark + preview, "2", self.use_color) + "\n")
        elif ev.kind == "plan":
            icons = {"done": "✓", "in_progress": "◐", "failed": "✗", "pending": "○"}
            self.out.write("\n" + color("Plan", "1", self.use_color) + "\n")
            for st in ev.data["steps"]:
                self.out.write(f"  {icons.get(st['status'], '○')} {st['title']}\n")
        elif ev.kind == "verify_start":
            self.notice("verifying: " + ", ".join(c["name"] for c in ev.data["checks"]))
        elif ev.kind == "verify":
            for r in ev.data["results"]:
                ok = r["passed"]
                mark = color("  ✓ ", "32", self.use_color) if ok else color("  ✗ ", "31", self.use_color)
                self.out.write(f"{mark}{r['name']} ({r['command']}, {r['duration']}s)\n")
        elif ev.kind == "summary":
            if ev.data["changed"]:
                self.notice("changed: " + ", ".join(ev.data["changed"]))
            v = ev.data["verified"]
            if v is True:
                self.out.write(color("✓ verified by deterministic checks\n", "32", self.use_color))
            elif v is False:
                self.out.write(color("⚠ NOT verified: checks still failing\n", "33", self.use_color))
        elif ev.kind == "compact":
            self.notice(f"compacted history ({ev.data['before']} messages -> {ev.data['after']})")
        elif ev.kind == "notice":
            self.notice(ev.data["text"])
        self.out.flush()

    def ask_permission(self, tool: str, summary: str) -> str:
        prompt = color(f"\nAllow {tool}: ", "33", self.use_color) + readable(summary) + "\n  [y]es / [n]o / [a]lways for this session: "
        try:
            ans = self.input_fn(prompt).strip().lower()
        except EOFError:
            return "no"
        return {"y": "yes", "yes": "yes", "a": "always", "always": "always"}.get(ans, "no")

    # ---------- commands ----------
    def command(self, line: str) -> bool:
        """Handle a slash command. Returns False when the app should exit."""
        cmd, _, arg = line.strip().partition(" ")
        arg = arg.strip()
        if cmd in ("/exit", "/quit"):
            return False
        if cmd == "/help":
            self.out.write(HELP + "\n")
        elif cmd == "/cost":
            self.notice(self.cost.report())
        elif cmd == "/mode":
            if arg in MODES:
                self.permissions.mode = arg
                self.notice(f"mode: {arg}")
            else:
                self.notice(f"mode is {self.permissions.mode}; choose {', '.join(MODES)}")
        elif cmd == "/model":
            if not arg:
                self.notice(f"model: {self.provider.label}; providers: {', '.join(PROVIDERS)}")
            else:
                try:
                    self.provider = self.make_provider(arg)
                    self.agent.provider = self.provider
                    self.notice(f"model: {self.provider.label}")
                except ProviderError as e:
                    self.notice(str(e))
        elif cmd == "/verify":
            checks = self.ctx.checks()
            if not checks:
                self.notice("no checks detected; set \"verify\": [commands] in .anvil/config.json")
            else:
                results = run_checks(checks, self.root)
                self.ctx.record_verification(results)
                self.out.write(summarize(results) + "\n")
                self.notice("all checks passed" if all_passed(results) else "checks failed")
        elif cmd == "/undo":
            try:
                path = self.ctx.file_state.undo()
                self.notice(f"restored {path}" if path else "nothing to undo")
            except ToolError as e:
                self.notice(str(e))
        elif cmd == "/compact":
            if len(self.agent.messages) > 2:
                self.agent.compact()
            else:
                self.notice("nothing to compact")
        elif cmd == "/index":
            self.index.files = {}
            self.notice(str(self.index.refresh()))
        elif cmd == "/clear":
            self.args.resume = None
            self.ctx.plan = []
            self.ctx.learned_checks = []
            self.agent = self.new_agent()
            self.notice("new conversation")
        else:
            self.notice(f"unknown command {cmd}; /help lists commands")
        return True

    def run_task(self, text: str) -> str:
        self.failed = False
        try:
            result = self.agent.run(text)
        except KeyboardInterrupt:
            self.failed = True
            self.notice("interrupted")
            return ""
        except ProviderError as e:
            self.failed = True
            self.notice(f"provider error: {e}")
            return ""
        except Exception as e:  # network/API errors: keep the session alive
            self.failed = True
            msg = f"error: {type(e).__name__}: {e}"
            if "auth" in str(e).lower() or "api key" in str(e).lower():
                env = getattr(self.provider, "env_key", "the provider's API key")
                msg += f"\n  hint: set {env} (or switch provider with -m / /model)"
            self.notice(msg)
            return ""
        self._end_line()
        return result

    def repl(self) -> int:
        try:
            import readline  # noqa: F401  (line editing + history)
        except ImportError:
            pass
        self.out.write(color(f"anvil {__version__}", "1", self.use_color)
                       + f"  {self.provider.label}  mode={self.permissions.mode}  {self.root}\n"
                       + "Type a task, /help for commands, Ctrl-D to exit.\n")
        while True:
            try:
                line = self.input_fn(color("\n> ", "1", self.use_color))
            except (EOFError, KeyboardInterrupt):
                self.out.write("\n")
                break
            if not line.strip():
                continue
            if line.startswith("/"):
                try:
                    if not self.command(line):
                        break
                except KeyboardInterrupt:
                    self.notice("interrupted")
                except Exception as e:  # e.g. /compact with no network: keep the session alive
                    self.notice(f"error: {type(e).__name__}: {e}")
                continue
            self.run_task(line)
        self.notice(self.cost.report())
        return 0


def run_ui(args: argparse.Namespace) -> int:
    from .ui.server import WEB_URL, UIState, clear_running, find_running, open_in_running, record_running, serve

    root = Path(args.cwd).resolve()

    def link(port: int, token: str) -> str:
        # with --web the token rides in the #fragment, which browsers never send to the hosted site
        return f"{WEB_URL}/#port={port}&token={token}" if args.web else f"http://127.0.0.1:{port}/"

    def show(url: str) -> None:
        if not args.no_browser:
            import webbrowser
            webbrowser.open(url)

    running = None if args.port else find_running()
    if running:  # Anvil is already open: show that one, on this folder, instead of failing on the port
        err = open_in_running(running, root)
        url = link(running["port"], running["token"])
        print(f"Anvil is already running (port {running['port']}); opening it.\n  {url}", flush=True)
        if err:
            print(f"  it kept its folder: {err}", flush=True)
        show(url)
        return 0
    load_env(root)
    cfg = load_config(root)
    for w in cfg["_warnings"]:
        print(w, flush=True)
    apply_env_config(cfg)
    state = UIState(root, model=args.model or cfg.get("model"), mode=args.mode or cfg.get("mode", "ask"),
                    compact_at=args.compact_at or cfg.get("compact_at", 120_000),
                    verify_rounds=cfg.get("verify_rounds", 3))
    wanted = args.port or 7878
    server = serve(state, port=wanted, tries=1 if args.port else 20)
    port = server.server_address[1]
    url = link(port, state.token)
    if port != wanted:
        print(f"Port {wanted} is in use (another program or an older Anvil), so using {port}.", flush=True)
    print(f"Anvil UI for {root}\n  {url}\n  model {state.provider.label}, mode {state.permissions.mode}. Ctrl-C to stop.", flush=True)
    record_running(port, state.token)
    show(url)

    def _terminate(*_: Any) -> None:
        raise KeyboardInterrupt  # `kill` cleans up like Ctrl-C

    import signal
    signal.signal(signal.SIGTERM, _terminate)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        clear_running(port)
        state.terminals.close_all()  # hang up the UI's shells and what they run (dev servers)
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.ui:
        try:
            return run_ui(args)
        except ProviderError as e:
            print(f"anvil: {e}", file=sys.stderr)
            return 2
    try:
        app = App(args)
    except ProviderError as e:
        print(f"anvil: {e}", file=sys.stderr)
        return 2
    if args.prompt:
        app.run_task(args.prompt)
        app.notice(app.cost.report())
        return 1 if app.failed else 0  # scripts and CI can tell a failed task
    return app.repl()


if __name__ == "__main__":
    sys.exit(main())
