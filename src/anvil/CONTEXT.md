# src/anvil - module map

One job: the code. Each module has one responsibility and one test file.

| Module | Job | Test |
|---|---|---|
| `messages.py` | provider-neutral Message, ToolCall, Usage, Response | `tests/test_messages.py` |
| `providers/base.py` | Provider interface, ToolSpec | covered by provider tests |
| `providers/anthropic_provider.py` | Claude via Anthropic SDK: streaming, caching, thinking, fallbacks | `tests/test_provider_anthropic.py` |
| `providers/openai_provider.py` | OpenAI + Groq via OpenAI SDK, streamed tool calls | `tests/test_provider_openai.py` |
| `providers/ollama_provider.py` | local Ollama models: native /api/chat, context size, text tool calls for models without tools | `tests/test_provider_ollama.py` |
| `providers/__init__.py` | registry, `provider:model` specs, default detection | `tests/test_provider_registry.py` |
| `permissions.py` | modes, deny list, read-only command detection, credential files | `tests/test_permissions.py` |
| `context.py` | token estimate, output truncation + spill, compaction | `tests/test_context.py` |
| `tools/base.py` | Tool, ToolContext, FileState (read tracking, undo), ToolRegistry | `tests/test_tools_files.py` |
| `tools/files.py` | read_file, write_file, edit_file | `tests/test_tools_files.py` |
| `proc.py` | run one command: bounded output, timeout, Stop and Ctrl-C kill the process group | `tests/test_tools_bash.py` |
| `snapshot.py` | compare the project tree around a shell command: what changed, and the old text | `tests/test_tools_bash.py` |
| `tools/bash.py` | bash with persistent cwd, change tracking | `tests/test_tools_bash.py` |
| `index/walker.py` | fast file listing honoring .gitignore | `tests/test_search.py` |
| `tools/search.py` | grep (ripgrep or Python), glob | `tests/test_search.py` |
| `index/repomap.py` | symbol extraction, cached index, ranking, repo map | `tests/test_repomap.py` |
| `tools/workflow.py` | update_plan (visible checklist), verify (run checks) | `tests/test_verify.py` |
| `verify.py` | detect a project's deterministic checks, run them, flag weakened tests | `tests/test_verify.py` |
| `tools/code_index.py` | repo_map, find_symbol tools | `tests/test_repomap.py` |
| `session.py` | JSONL sessions, resume, repair | `tests/test_session_cost_prompts.py` |
| `cost.py` | token and dollar tracking | `tests/test_session_cost_prompts.py` |
| `prompts.py` | system prompt with env, repo overview, AGENTS.md | `tests/test_session_cost_prompts.py` |
| `agent.py` | the loop: call model, run tools, compact, detect repeats, verification gate | `tests/test_agent.py` |
| `cli.py` | REPL, one-shot mode, `--ui`, slash commands, permission prompts | `tests/test_cli.py` |
| `env.py` | load API keys from `.env` files | `tests/test_env.py` |
| `settings.py` | keys, Ollama host and recent folders saved from the UI (0600 file); native folder dialog; RAM-sized model picks | `tests/test_settings.py` |
| `ui/server.py` | local web UI API: files, terminal, streamed agent chat, approvals, live-edit Keep/Undo, Explorer file operations, settings, CORS for the hosted page | `tests/test_ui_server.py` |
| `ui/pty_term.py` | real terminals for the UI: login shell on a PTY, buffered output by offset, input, resize, hang-up | `tests/test_ui_pty.py` |
| `ui/static/index.html` | the VS Code-style page (Monaco editor and xterm.js terminal from CDN, with fallbacks) | browser check |

## Check
`.venv/bin/python -m pytest -q` from the repo root passes.
