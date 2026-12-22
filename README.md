# Anvil

Anvil is an open-source coding agent for large repositories. It runs on your own machine, using
your real shell and files, and you can drive it from the terminal or from a VS Code-style editor
in your browser. It works with Claude (Anthropic), OpenAI and Groq models, and with local, offline
models through Ollama.

What sets it apart:

- **It proves its work.** After any change, Anvil runs your project's own tests and checks before
  it is allowed to say it is done. Failures go back to the model to fix.
- **You see the plan.** Every task starts with a checklist that updates as the agent works.
- **Edits are live and reversible.** In the editor, changes land in your real files and show as an
  inline diff, with Keep or Undo for each file.
- **It is built for big repos.** A cached symbol index and repo map find code before reading it,
  long outputs are capped, and the history is compacted before it degrades.

![Anvil UI](docs/ui-screenshot.jpg)

## Contents

- [Quick start](#quick-start)
- [Use it from the website](#use-it-from-the-website)
- [API keys](#api-keys)
- [Models and providers](#models-and-providers)
- [Using the terminal](#using-the-terminal)
- [Using the editor (`anvil --ui`)](#using-the-editor-anvil---ui)
- [Verification first](#verification-first)
- [Safety: permissions and undo](#safety-permissions-and-undo)
- [Configuration](#configuration)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Development](#development)
- [Known limitations](#known-limitations)

## Quick start

You need Python 3.10 or newer, and git. [ripgrep](https://github.com/BurntSushi/ripgrep) is
optional; it makes search faster in large repos.

```bash
git clone https://github.com/aryancodes1/Anvil.git
cd Anvil
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Put `anvil` on your PATH (optional):

```bash
mkdir -p ~/.local/bin && ln -sf "$PWD/.venv/bin/anvil" ~/.local/bin/anvil
```

Then open any project, and add an API key or a local model in **⚙ Settings** (see
[API keys](#api-keys)):

```bash
cd ~/code/my-project
anvil --ui          # the editor, in your browser
anvil               # or the terminal
```

On macOS you can also double-click [`scripts/Anvil.command`](scripts/Anvil.command). Copy it to
your Desktop if you like. It asks which folder to open and starts the editor.

## Use it from the website

The editor is also hosted at **https://anvil-ui.vercel.app**. The website is only the screen: the
agent still runs on your computer, because it has to open your folders, run your tests and reach
Ollama on localhost. Your files, keys and model traffic never pass through Vercel.

```bash
pipx install git+https://github.com/aryancodes1/Anvil   # once
anvil --ui --web                                         # in any folder
```

`--web` opens the website with a one-time link (`#port=…&token=…`). The token is in the URL
fragment, which browsers never send to the website, and the page removes it from the address bar
at once. Anvil answers only the website's own origin (CORS allow-list) and still needs the token
on every call. Chrome may ask to allow "local network access" the first time: allow it. Safari
blocks an https page from calling http://127.0.0.1, so use Chrome, Edge or Firefox, or plain
`anvil --ui`.

To host the page yourself, deploy this repo to Vercel (it ships [`vercel.json`](vercel.json);
only `src/anvil/ui/static` is published) and start Anvil with `ANVIL_WEB_URL=https://your-site`.
`ANVIL_ALLOWED_ORIGINS` (comma-separated) allows more origins.

## API keys

The easy way: open **⚙ Settings** in the editor (bottom left), paste a key and press Save. It is
stored on your computer only, in `~/.config/anvil/settings.json` with owner-only permissions
(`$ANVIL_CONFIG_DIR` moves it). The page is never sent a key back, only whether one is set and
its last 4 characters. A key saved in Settings wins over the same variable in your shell, so what
Settings shows is what runs. If the model in use has no key, saving one switches to that
provider.

Anvil also reads keys, for the terminal and scripts, from:

1. variables already set in your shell;
2. a `.env` file in the project you open;
3. `~/.config/anvil/.env`.

A value found earlier is never overwritten by a later one. Copy [`.env.example`](.env.example)
to start. `.env` is in `.gitignore`, so keep your keys there and never commit them.

```bash
mkdir -p ~/.config/anvil
cp .env.example ~/.config/anvil/.env    # then fill in the keys you have
chmod 600 ~/.config/anvil/.env
```

| Provider | Variable | Where to get it |
|---|---|---|
| Anthropic (Claude) | `ANTHROPIC_API_KEY` | console.anthropic.com, or run `ant auth login` and skip the key |
| OpenAI | `OPENAI_API_KEY` | platform.openai.com |
| Groq | `GROQ_API_KEY` | console.groq.com (free tier available) |
| Google Gemini | `GEMINI_API_KEY` | aistudio.google.com/apikey (free tier available) |
| Ollama (local) | none | install from ollama.com |

## Models and providers

Choose a model as `provider:model`. If you give only the provider, Anvil uses that provider's
default model.

| Provider | Example | Default model | Notes |
|---|---|---|---|
| Anthropic | `anthropic:claude-opus-5-5` | `claude-opus-5-5` | streaming, adaptive thinking, prompt caching, server-side fallbacks; `--effort low…max` |
| OpenAI | `openai:gpt-6-astra` | `gpt-6-astra` | Chat Completions with streamed tool calls |
| Groq | `groq:openai/gpt-oss-120b` | `openai/gpt-oss-120b` | fast and cheap; see the rate-limit notes below |
| Gemini | `gemini:gemini-3.5-flash` | `gemini-3.1-flash-lite` | the default is Google's cheapest model open to new keys; via its OpenAI-compatible API, with Gemini 3 thought signatures sent back on tool calls; `google:` works as an alias |
| Ollama | `ollama:qwen2.5-coder:7b` | `qwen2.5-coder` | offline; no key; `local:` works as an alias |

If you don't choose a model, Anvil uses the first provider that has a key, in this order:
Anthropic, OpenAI, Groq, Gemini. With no keys at all and Ollama running, it picks a local model, and
prefers a "coder" model if one is installed.

You can switch models mid-session with `/model` in the terminal, or with the model box in the
editor.

**Groq.** The free tier is tight: about 8,000 tokens a minute and about 100 requests a day per
model. Anvil handles this for you:

- it spaces calls at least 0.5 s apart (`groq_min_interval`);
- on a rate limit it shows "waiting Ns, then continuing", waits as long as Groq says to, and
  retries the same call;
- it re-samples when a model writes a malformed tool call, and retries server errors.

It stops a call only when the quota resets more than 10 minutes later, such as the daily limit,
and then tells you to switch model. `openai/gpt-oss-120b` is much more reliable than `gpt-oss-20b`.

**Ollama (offline).**

1. Install [Ollama](https://ollama.com).
2. Pull a model that supports tool calling, for example `ollama pull qwen2.5-coder:7b`.
3. Run `anvil -m ollama:qwen2.5-coder:7b`. The editor's model box lists every model you have
   installed.

In the editor, **⚙ Settings → Local models** does all of this: set the Ollama server (another
machine on your network works, e.g. `http://192.168.1.20:11434`), see the installed models and
click one to use it, or type a name and press **Pull** to download it. The server address is
saved with your settings.

Settings also reads how much memory your computer has and recommends the best models that fit,
with their exact `ollama pull` names and download sizes (for example `qwen3:14b` on a 16 GB
Mac). Press **Pull** on one, or click its name to copy it into the box. Each download shows a
live progress bar with MB/GB done, total and percent, and keeps going if you close Settings.

**Small local models.** 7-14B models often say what they will do and then stop, or write a tool
call as plain JSON in their reply. Anvil handles both: it gives local models a shorter, concrete
system prompt; it reads tool calls written as text (`<tool_call>` blocks, JSON code blocks, bare
JSON, even a block holding only a tool's arguments); and when a local model stops after announcing
a step without calling a tool, it asks for the call (up to twice in a row). Coder models whose
native tool calling is unreliable in Ollama (`qwen2.5-coder`, `deepseek-coder`, `codellama`, …)
use text tool calls by default; `OLLAMA_TEXT_TOOLS=1` or `0` forces the choice. A 7B coder model
still finishes a multi-step task only some of the time: in our runs `qwen2.5-coder:7b` now calls
tools every time but fixed a one-line bug in only some runs. For agent work prefer a newer model
with native tool calling (`qwen3:8b`, `qwen3:14b`, `qwen3-coder:30b`, `gpt-oss:20b`).

Anvil talks to Ollama's native API so it can set the context window. Ollama's own default
silently cuts long prompts. The window is `OLLAMA_NUM_CTX`, default 32768, and `OLLAMA_HOST`
points Anvil at another machine. Models without native tool calling still work: Anvil describes
the tools in the prompt and reads `<tool_call>` blocks back from the reply.

## Using the terminal

```bash
anvil                                     # interactive session in the current folder
anvil -p "add a --json flag to export and test it"   # one task, then exit
anvil -m groq:openai/gpt-oss-120b         # pick provider:model
anvil -m anthropic:claude-sonnet-5-5 --effort medium
anvil --mode auto                         # no approval prompts (the deny list still applies)
anvil --mode readonly                     # look, don't touch
anvil --resume                            # continue the last session (or --resume <id>)
anvil -C ~/code/other-project             # run on another folder
anvil --ui [--port 7878] [--no-browser]   # the editor
```

Other flags: `--max-steps` (model calls per request, default 60), `--compact-at` (default
120000 tokens), `--no-color` and `--version`.

Commands inside a session:

| Command | Does |
|---|---|
| `/model [provider:model]` | show or switch the model |
| `/mode [ask\|auto\|readonly]` | show or switch the permission mode |
| `/verify` | run the project's checks now |
| `/undo` | undo the agent's last file change |
| `/cost` | tokens and cost so far |
| `/compact` | summarise the history now |
| `/index` | rebuild the symbol index |
| `/clear` | start a new conversation |
| `/help`, `/exit` | help, quit |

## Using the editor (`anvil --ui`)

`anvil --ui` serves a VS Code-style editor at `http://127.0.0.1:7878` and opens it in your
browser. If Anvil is already running, it opens that one on the current folder instead of
starting a second copy. If port 7878 is taken by something else, it uses the next free port
(`--port N` picks one exactly). It listens on localhost only. Every API call needs a token that is new on each launch,
and the server checks the Host header to block DNS-rebinding attacks.

- **Explorer.** Browse the project, or use **Open Folder…** (⌘O) to switch to any folder:
  **Choose a folder…** opens your system's own folder window (Finder on macOS), or browse, type
  a path, or click a recent folder.
  - Right-click a file or folder for New File, New Folder, Rename (F2 or ↩), Delete (⌘⌫; asks
    first, then moves to the Trash), Duplicate, Copy Path (⌥⌘C), Copy Relative Path and Reveal
    in Finder (⌥⌘R).
  - Drag a file or folder onto a folder to move it. Open tabs follow renames and moves.
  - No operation can leave the open folder.
- **Editor.** Monaco, the editor inside VS Code, with tabs and ⌘S to save. A plain text area
  takes over if Monaco can't load from its CDN.
- **Terminal.** A real terminal (xterm.js on a pseudo-terminal), like VS Code's: your login
  shell in the project folder, with colors, live output, interactive programs and Ctrl+C, so
  `npm run dev`, watchers and REPLs work. Open more with + (Ctrl+Shift+\`); shells keep running
  across page reloads and close when you open another folder or stop Anvil. Toggle it with ⌘J.
  On Windows, or if xterm.js can't load from its CDN, it falls back to one command at a time.
- **Agent chat.**
  - The model box and permission mode sit at the top.
  - A **Plan** card shows the agent's checklist as it works.
  - Each tool call has an expandable card.
  - **Verify** cards show every check run, with its output.
  - Each turn ends with a **Verified / Not verified** badge and the list of changed files.
  - **✓ Verify** runs the checks yourself, **↶** undoes the last change, and **＋** starts a
    new chat.
- **Live edits.** An agent edit is written to the real file at once and shown in the open tab as
  an inline diff: added lines in green, removed lines struck through in red.
  - Press **Keep** or **Undo** on the bar under the editor, or **Keep all / Undo all** in the
    chat.
  - Undo puts the file back as it was before the agent touched it. The agent is told about it on
    its next turn, and must read the file again before editing it.
  - Shell commands still ask for approval in `ask` mode.
- **Status bar.** Shows the branch, the detected checks, whether the latest changes are verified,
  the model, the cost where it is known, and **Σ tokens** used this session.
- **Token usage.** Click **Σ tokens** for the usage panel: this session, today, the last 7 days
  and all time, each split into input, output and cache tokens and by model (with cost where the
  price is known), a 7-day chart, and how full the context window was on the last request. It
  updates live while the agent works. The history is kept on your computer in
  `~/.config/anvil/usage.json`; **Clear history** forgets it.

## Verification first

The agent is not trusted to decide that it is finished.

1. **Plan.** The agent writes its steps with the `update_plan` tool, and they show as a live
   checklist.
2. **Detect checks.** Anvil finds the project's deterministic checks:
   - Python: `pytest`, plus `ruff` when it is configured.
   - JavaScript/TypeScript: the `typecheck`, `lint`, `test` and `build` scripts, run with the
     package manager its lockfile names (npm, pnpm, yarn or bun).
   - Rust: `cargo test`.
   - Go: `go vet` and `go test`.
   - Otherwise: `make test`, if the Makefile has that target.

   You can set your own list with `"verify": [...]` in the config.
3. **Gate.** If files changed during the turn, the harness runs those checks itself before the
   agent may finish. Failing output goes back to the model, up to `verify_rounds` times (default
   3). After that, Anvil stops and reports the work as **not verified**.
4. **No checks?** The model is asked to write a test and run it with the `verify` tool.
5. **Test tampering.** Changed test files are compared with how they looked before the turn.
   Added `skip`, `xfail` or `.only` markers, fewer assertions, or a deleted test file are flagged
   in the summary, so "fixing" a test by weakening it is visible.

## Safety: permissions and undo

| Mode | File edits | Shell commands |
|---|---|---|
| `ask` (default) | terminal: asks first. Editor: applied live, then Keep/Undo | read-only commands run; anything else asks |
| `auto` | allowed | allowed, except the deny list |
| `readonly` | refused | read-only commands only |

- **Deny list.** These are refused in every mode: `rm -rf /` and similar wipes, `curl | sh`,
  force-pushing to main, `mkfs`, fork bombs and others.
- **Read-only commands** such as `ls`, `cat`, `grep`, `git status` and `git diff` run without
  asking. A pipe of read-only commands is still read-only; redirects, command or process
  substitution, `$variables`, `tee`, a lone `&`, a newline, or an option that writes or runs
  something (`rg --pre`, `sort -o`) make it count as a write.
- **Credentials.** Reading `.env`, private keys, `~/.ssh` or `~/.aws` asks first (except in
  `auto`), and keys Anvil loaded are hidden from the commands the agent runs.
- **Projects are not trusted with your settings.** A project's config cannot switch on `auto`, its
  `.env` can set API keys but not where they are sent, and the agent cannot edit `.git/` or
  `.anvil/`.
- **Edit guards.** The agent must read a file before editing it, and an edit is refused if the
  file changed since that read. The text to replace must match exactly once, with a fallback
  that tolerates whitespace and re-indents. CRLF line endings are kept.
- **Undo.** Every agent write is checkpointed, including files changed by its shell commands, so
  `/undo` (terminal) or ↶ / Undo (editor) can restore it. It refuses if you edited the file since.
- **Commands that hang** are killed with their whole process group on timeout, Stop or Ctrl-C.
- **Sessions** are saved as JSONL in `.anvil/sessions/`. If Anvil crashes, `--resume` picks up
  where it left off.

## Configuration

Settings go in `.anvil/config.json` in a project, or in `~/.config/anvil/config.json` for all
projects. The project file wins, except that it cannot set `mode` to `auto`.

```json
{
  "model": "groq:openai/gpt-oss-120b",
  "mode": "ask",
  "effort": "high",
  "max_steps": 60,
  "compact_at": 120000,
  "verify": ["pytest -q"],
  "verify_rounds": 3,
  "groq_min_interval": 0.5
}
```

| Key | Meaning | Default |
|---|---|---|
| `model` | `provider:model` to start with | first provider with a key |
| `mode` | `ask`, `auto` (your own file only) or `readonly` | `ask` |
| `effort` | Claude effort: `low` … `max` | `high` |
| `max_steps` | model calls per request | 60 |
| `compact_at` | compact the history above this many prompt tokens | 120000 |
| `verify` | your own check commands, used instead of detection | detected |
| `verify_rounds` | fix-and-recheck rounds before giving up | 3 |
| `groq_min_interval` | minimum seconds between Groq calls | 0.5 |

Environment variables: the API keys above, `OLLAMA_HOST`, `OLLAMA_NUM_CTX`, and
`ANVIL_GROQ_MIN_INTERVAL`, which overrides `groq_min_interval`.

Anvil also reads `AGENTS.md`, `CLAUDE.md` or `ANVIL.md` from the project root as standing
instructions for the agent.

## How it works

```
you ──► CLI / web UI ──► Agent loop ──► Provider (Anthropic | OpenAI | Groq | Ollama)
                            │  ▲
                 tool calls ▼  │ results (capped, spilled to .anvil/spill)
                         Tool registry ── permissions ── your shell and files
                            │
                 verification gate ── detected checks (pytest, npm test, cargo test, …)
```

- **Provider-neutral core.** Messages, tool calls and usage are plain dataclasses
  (`messages.py`). Each provider is an adapter that converts to and from its vendor's format, so
  you can switch models mid-session.
- **Tools.** The agent has 10 tools:
  - `update_plan`: show the plan checklist;
  - `repo_map`, `find_symbol`: find code using the symbol index;
  - `grep`, `glob`: search files;
  - `read_file`, `edit_file`, `write_file`: read and change files;
  - `bash`: run shell commands;
  - `verify`: run the project's checks.
- **Large repos.**
  - The file list comes from `git ls-files`, so `.gitignore` is honoured.
  - A regex symbol index covers many languages. It is cached in `.anvil/index.json` and updated
    incrementally.
  - A ranked repo map shows the agent where things are before it reads anything.
  - Grep has `files` and `count` modes, so it doesn't flood the context.
- **Context budget.**
  - Tool output is capped at 30k characters, keeping the head and the tail. The full output is
    saved to `.anvil/spill/` for paging.
  - Above `compact_at` tokens, the history is summarised into a fresh conversation.
- **Loop guards.** If the same failing call is repeated 3 times, the model is told to change
  approach. A truncated reply is continued, and a refusal ends the turn cleanly.

The full reasoning is in [docs/01_research/weaknesses.md](docs/01_research/weaknesses.md), which
lists the problems with today's coding harnesses and how Anvil answers each one. The design is in
[docs/02_design/architecture.md](docs/02_design/architecture.md).

## Repository layout

| Path | What |
|---|---|
| `src/anvil/` | the package. [src/anvil/CONTEXT.md](src/anvil/CONTEXT.md) maps every module to its test |
| `src/anvil/providers/` | Anthropic, OpenAI, Groq and Ollama adapters, plus the registry |
| `src/anvil/tools/` | the agent's tools |
| `src/anvil/index/` | file walker, symbol index and repo map |
| `src/anvil/ui/` | the local web server and the single-page editor |
| `tests/` | one test file per module, using fake providers and no network |
| `docs/` | research (why) and design (how) |
| `scripts/Anvil.command` | macOS double-click launcher |
| `_tools/links.py` | checks that every doc link resolves |
| [AGENTS.md](AGENTS.md) | the entry file for coding agents working on this repo |
| [CONTEXT.md](CONTEXT.md) | the numbered build sequence and the status of each step |
| [BUGS.md](BUGS.md) | the December 2026 audit: 27 bugs with repro steps and fix status |

## Development

```bash
.venv/bin/python -m pytest -q      # all tests; no network, no keys needed
python -I _tools/links.py          # check doc links
```

Every behaviour has a unit test, and tests never touch the network: providers take an injected
client, and a fake Ollama server is used for its HTTP tests.

- **Adding a provider:** subclass `Provider` in `src/anvil/providers/` and register it in
  `providers/__init__.py`. Add `tests/test_provider_<name>.py`.
- **Adding a tool:** subclass `Tool` in `src/anvil/tools/` and add it to `default_registry`.

## Known limitations

- Undo covers text files that shell commands change, but not binary, very large or git-ignored
  files, files outside the project, or a command that moves git HEAD. Anvil says so at the end of
  the turn (BUGS.md #30).
- The agent can read files outside the project without asking, apart from files that usually hold
  credentials. Those are recognised by name only (BUGS.md #27).
- The permission checks are not a sandbox: approved commands and the project's tests run with your
  full rights.
- The symbol index is regex-based. Tree-sitter would be more accurate for C++ and Java.
- `gpt-6-astra` is the assumed current OpenAI model ID. Pass `-m openai:<model>` if yours differs.
- Small local models (7B and below) follow tool instructions less reliably than hosted models.

Next steps are listed in [CONTEXT.md](CONTEXT.md): parallel read-only tools, a sub-agent for wide
searches, an MCP client, tree-sitter symbols, and an eval suite.

## License

MIT. See [LICENSE](LICENSE).
