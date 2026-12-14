# Anvil

An open-source coding agent that runs in your terminal, on your real shell and files, built for
large repositories. Works with Claude (Anthropic), OpenAI and Groq models.

## Install

```bash
git clone <this repo> anvil && cd anvil
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

Set a key for at least one provider (in your shell, or in a `.env` file in the project or `~/.config/anvil/.env`):

```bash
export ANTHROPIC_API_KEY=...   # or: ant auth login
export OPENAI_API_KEY=...
export GROQ_API_KEY=...
```

## Use

![Anvil UI](docs/ui-screenshot.jpg)

```bash
cd your-project
anvil                                   # interactive
anvil -p "add a --json flag to the export command and test it"
anvil -m groq:openai/gpt-oss-120b       # pick provider:model
anvil -m ollama:qwen2.5-coder:7b        # offline, local model via Ollama
anvil -m anthropic:claude-sonnet-5-5 --effort medium
anvil --mode auto                       # no approval prompts (deny list still applies)
anvil --resume                          # continue the last session
anvil --ui                              # VS Code-style UI in your browser
```

The UI (`anvil --ui`) has a file explorer, editor tabs (Monaco), a terminal panel and the agent
chat. Agent edits are written straight to your files and open in the editor as an inline diff
(green added lines, struck-through removed lines); you press Keep or Undo per file, or Keep all /
Undo all in the chat. Shell commands still ask first in `ask` mode.

The Explorer works like VS Code's: right-click for New File, New Folder, Rename (F2 / ↩), Delete
(⌘⌫ / Delete, to the Trash after a confirmation), Duplicate, Copy Path (⌥⌘C), Copy Relative Path,
and Reveal in Finder (⌥⌘R); drag files or folders onto a folder to move them. Every operation stays
inside the open folder. It listens on 127.0.0.1 only and every API call
needs a per-launch token.

In the REPL: `/model`, `/mode`, `/cost`, `/compact`, `/undo`, `/verify`, `/index`, `/clear`, `/help`, `/exit`.

## Offline models (Ollama)

Install [Ollama](https://ollama.com), pull a model that supports tools (`ollama pull qwen2.5-coder:7b`),
then `anvil -m ollama:qwen2.5-coder:7b`. With no cloud key set and Ollama running, Anvil picks a
local model by itself, and the UI model box lists every installed model. Anvil uses Ollama's native
API so it can raise the context window (`OLLAMA_NUM_CTX`, default 32768); `OLLAMA_HOST` points it
at another machine. Models without native tool calling still work: Anvil describes the tools in
the prompt and parses `<tool_call>` blocks from the reply.

## Verification first

Anvil shows its plan as a live checklist, then proves its work with deterministic checks:

- It detects the project's checks (pytest, ruff, npm/pnpm/yarn test/lint/typecheck/build, cargo test,
  go vet/test, make test), or uses `"verify": ["cmd", ...]` from the config.
- After any change, the agent cannot finish until the harness itself runs those checks. Failures go
  back to the model to fix, up to `verify_rounds` times (default 3); then it stops and says so.
- With no checks found, the model is asked to write a test and run it.
- Changed test files are compared with their pre-turn state: added skips/xfail/`.only` or fewer
  assertions are flagged in the summary, so "fixing" a test by weakening it shows up.
- The UI shows each check run as a card and ends with a Verified / Not verified summary.

## What makes it good in big repos

See [docs/01_research/weaknesses.md](docs/01_research/weaknesses.md) for the full list. In short:
a cached symbol index and repo map so the agent finds code before reading it, capped tool output
that spills to files, compaction before context rot, edit guards (read-before-edit, stale-file
check, unique match, whitespace-tolerant fallback) with `/undo`, prompt caching, and a shell
deny list with permission modes.

## Project config

Optional `.anvil/config.json` in a project (or `~/.config/anvil/config.json`):

```json
{"model": "anthropic:claude-opus-5-5", "mode": "ask", "effort": "high", "compact_at": 120000, "max_steps": 60,
 "verify": ["pytest -q"], "verify_rounds": 3, "groq_min_interval": 0.5}
```

On Groq, calls are spaced at least `groq_min_interval` seconds apart (default 0.5). A rate limit
is waited out (Retry-After or the reset headers) and the same call is retried, so the task carries on;
only a quota that resets more than 10 minutes later stops the call, with a hint to switch model.

Anvil also reads `AGENTS.md`, `CLAUDE.md` or `ANVIL.md` from the project root as instructions.

## Develop

```bash
.venv/bin/python -m pytest -q
```

Start at [AGENTS.md](AGENTS.md) for the layout and [CONTEXT.md](CONTEXT.md) for the build steps.

License: MIT.
