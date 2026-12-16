# Build sequence - how Anvil is built, step by step

One job: order the build so each step lands with its own tests before the next starts.
Each step's check is its test file; a step is done when `pytest tests/<file>` passes.

## Steps

| # | Step | Code | Check | Status |
|---|---|---|---|---|
| 01 | Research harness weaknesses | [weaknesses](docs/01_research/weaknesses.md) | each weakness maps to a design answer | done |
| 02 | Architecture | [architecture](docs/02_design/architecture.md) | every module named has a test file | done |
| 03 | Neutral message types | `src/anvil/messages.py` | `tests/test_messages.py` | done |
| 04 | Providers: Anthropic, OpenAI, Groq + registry | `src/anvil/providers/` | `tests/test_provider_*.py` | done |
| 05 | Permissions + shell safety | `src/anvil/permissions.py` | `tests/test_permissions.py` | done |
| 06 | Context budget: truncation, spill, compaction | `src/anvil/context.py` | `tests/test_context.py` | done |
| 07 | File tools: read, write, edit (+undo) | `src/anvil/tools/files.py` | `tests/test_tools_files.py` | done |
| 08 | Bash tool | `src/anvil/tools/bash.py` | `tests/test_tools_bash.py` | done |
| 09 | Search: file walker, grep, glob | `src/anvil/index/walker.py`, `src/anvil/tools/search.py` | `tests/test_search.py` | done |
| 10 | Symbol index + repo map | `src/anvil/index/repomap.py`, `src/anvil/tools/code_index.py` | `tests/test_repomap.py` | done |
| 11 | Sessions, cost, system prompt | `src/anvil/session.py`, `cost.py`, `prompts.py` | `tests/test_session_cost_prompts.py` | done |
| 12 | Agent loop | `src/anvil/agent.py` | `tests/test_agent.py` | done |
| 13 | CLI (REPL + one-shot) | `src/anvil/cli.py` | `tests/test_cli.py` | done |
| 14 | Live smoke test with a real key | `anvil -p "..."` | a real task completes | done on Groq `openai/gpt-oss-20b`; Anthropic/OpenAI need keys |
| 15 | API keys from `.env` | `src/anvil/env.py` | `tests/test_env.py` | done |
| 16 | VS Code-style web UI (`anvil --ui`) | `src/anvil/ui/` | `tests/test_ui_server.py` + browser check | done |
| 17 | Verification-first: plan tool, check detection, auto-verify gate + fix loop, weakened-test flags | `src/anvil/verify.py`, `src/anvil/tools/workflow.py`, `agent.py` | `tests/test_verify.py`, `tests/test_agent.py` | done (live on Groq `openai/gpt-oss-120b`) |
| 18 | Ollama offline models (native API, num_ctx, text tool-call fallback) | `src/anvil/providers/ollama_provider.py` | `tests/test_provider_ollama.py` | done (mocked server; live run needs a pulled model) |
| 19 | Live edits in the UI: real files, inline diff, Keep/Undo per file | `src/anvil/ui/`, `permissions.py` | `tests/test_ui_server.py`, `tests/test_permissions.py` + browser check | done |
| 20 | Groq pacing (0.5 s between calls) and wait-and-retry on rate limits | `providers/openai_provider.py` | `tests/test_provider_openai.py` | done |
| 21 | Explorer file operations: new, rename, move (drag), delete to Trash, duplicate, copy path, reveal | `ui/server.py`, `ui/static/index.html` | `tests/test_ui_server.py` + browser check | done |
| 22 | Hosted page on Vercel + local agent: Settings panel for API keys, Ollama server/models/pull, native folder dialog, recent folders, CORS allow-list, `anvil --ui --web` | `settings.py`, `ui/server.py`, `ui/static/index.html`, `vercel.json` | `tests/test_settings.py`, `tests/test_ui_server.py` + browser check | done (local + cross-origin check; Vercel deploy needs an account) |
| 22b | Small local models: text tool calls for coder models, call rescue from text, short local prompt, next-step nudges; token usage panel and history | `providers/ollama_provider.py`, `agent.py`, `prompts.py`, `cost.py`, `ui/` | `tests/test_provider_ollama.py`, `tests/test_agent.py`, `tests/test_session_cost_prompts.py`, `tests/test_ui_server.py` + live runs | done |
| 22c | Real terminal in the UI: PTY shells streamed to xterm.js, tabs, reconnect after reload, Ctrl+C, resize | `ui/pty_term.py`, `ui/server.py`, `ui/static/index.html` | `tests/test_ui_pty.py` + browser check (`npm run dev`, Ctrl+C, REPL, reload) | done |

## Next steps (not started)

| # | Step | Why |
|---|---|---|
| 23 | Parallel read-only tool calls | faster exploration in big repos |
| 24 | Sub-agent for wide searches (own context, returns a summary) | keeps the main context clean |
| 25 | MCP client | plug in external tools |
| 26 | Tree-sitter symbol extraction (optional dependency) | more accurate than regex for C++/Java |
| 27 | Eval suite on real repos | measure edit success and cost per task |

## Check

Run `.venv/bin/python -m pytest -q` from the repo root: all tests pass.
