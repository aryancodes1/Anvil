# Architecture - Anvil's moving parts and why

## Data flow

```
terminal (cli.py)
   │  user request
   ▼
Agent loop (agent.py) ──► ContextManager (context.py): compact when prompt > threshold
   │  system prompt (prompts.py) + neutral messages (messages.py) + tool specs
   ▼
Provider (providers/*): Anthropic | OpenAI | Groq  ── streams text back to the terminal
   │  Response: text + tool calls + usage
   ▼
ToolRegistry (tools/base.py): validate args → permission check (permissions.py)
   │                           → run tool → cap output, spill the rest
   ▼
Tools: repo_map, find_symbol (index/), grep, glob (tools/search.py),
       read_file, edit_file, write_file (tools/files.py), bash (tools/bash.py)
   │  results appended as tool messages
   └──► loop until the model answers without tool calls

Session (session.py): every message appended to .anvil/sessions/<id>.jsonl
CostTracker (cost.py): tokens and dollars per call
```

## Decisions

- **Python, two dependencies.** The official `anthropic` and `openai` SDKs (retries, timeouts,
  streaming). Groq is OpenAI-compatible, so it reuses the OpenAI adapter with another base URL.
- **Neutral message types.** The loop, sessions and compaction never see vendor JSON. Each
  provider converts at the edge. Anthropic thinking blocks are stored verbatim in `Message.raw`
  and replayed unchanged, as that API requires; other providers ignore `raw`.
- **Compaction restarts the conversation** from a summary, followed by the latest whole steps word
  for word (up to a quarter of the limit). The user's open request is always carried over. The limit
  follows the model: at most 60% of a known context window, or of a limit its API reported.
- **Shell writes are observed, not guessed.** The project tree is compared before and after each
  command that is not read-only, so scripts and generators are verified and undoable like edits.
- **A project is not trusted with the user's settings.** Its config can tighten the permission mode,
  not loosen it, and its `.env` can supply keys but not base URLs or proxies.
- **Prevent before compress.** Tool output is capped at the source, so compaction is rare.
- **Symbol index is regex-based**, covering Python, JS/TS, Go, Rust, Java/Kotlin/C#, Ruby, Swift,
  PHP and C/C++. No native dependencies; cached and incremental. Tree-sitter is a later option.
- **Reads anywhere, writes only inside the project root.**
- **Permission modes:** `ask` (default), `auto`, `readonly`. One-shot runs without a terminal fall
  back to `readonly`.
- **State lives in `.anvil/`** of the project: index, sessions, spill files, optional `config.json`.

- **Verification gate.** The model is not trusted to say it is done: after any change the harness
  runs the detected checks itself, feeds failures back up to `verify_rounds` times, and compares
  changed test files with their pre-turn copies to flag added skips or lost assertions.

## Defaults

| Setting | Default | Change with |
|---|---|---|
| Provider | first of Anthropic, OpenAI, Groq with a key set | `-m provider[:model]`, `/model` |
| Anthropic model | `claude-opus-5-5`, adaptive thinking, effort `high`, refusal fallbacks on | `-m anthropic:<model>`, `--effort` |
| OpenAI model | `gpt-6-astra` | `-m openai:<model>` |
| Groq model | `openai/gpt-oss-120b` | `-m groq:<model>` |
| Compaction threshold | 120,000 prompt tokens | `--compact-at`, config `compact_at` |
| Tool output cap | 30,000 chars | `ToolContext.output_limit` |
| Max steps per request | 60 | `--max-steps` |
