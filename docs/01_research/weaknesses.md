# Weaknesses of current coding harnesses - and Anvil's answer to each

Research done 2026-12-14 from public write-ups (sources at the end). Most failures in large repos
come from context selection and harness design, not raw model ability.

| # | Weakness | What goes wrong | Anvil's answer | Where |
|---|---|---|---|---|
| 1 | Context pollution | Agent reads 50 files to find 3; all 50 stay in history and are re-sent every call | `repo_map` + `find_symbol` locate code before reading; `read_file` pages 400 lines at a time | `index/repomap.py`, `tools/files.py` |
| 2 | grep-only search breaks past ~400k LOC | Thousands of hits flood the window | Cached symbol index (incremental); grep caps results, offers `files`/`count` modes and tells the model to narrow | `index/repomap.py`, `tools/search.py` |
| 3 | Huge tool output (test logs, builds) | One command fills the context | Every result capped (head + tail kept); full output spilled to `.anvil/spill/` for paging | `context.py` |
| 4 | Long-session decay ("context rot") | Quality drops as history grows; agent rushes near the limit | Compacts at a token threshold (default 120k, far below the window) into a summary + fresh conversation | `context.py`, `agent.py` |
| 5 | Edit failures | Non-unique or whitespace-mismatched `old_string`; edits on stale files clobber changes | Read-before-edit guard, stale-file hash check, uniqueness check with line numbers, whitespace-tolerant fallback with re-indent, CRLF preserved | `tools/files.py` |
| 6 | No undo | A bad edit spree is hard to back out | Every write checkpointed; `/undo` restores | `tools/base.py` |
| 7 | Retry loops | Same failing call repeated | Identical calls counted; after 3 the result tells the model to change approach | `agent.py` |
| 8 | Cost | Full history re-billed every step | Anthropic prompt caching on the whole prefix; stable system prompt; cost shown per session | `providers/anthropic_provider.py`, `cost.py` |
| 9 | Vendor lock-in | Harness tied to one model API | Neutral message types; providers are adapters; switch mid-session with `/model` | `messages.py`, `providers/` |
| 10 | Unsafe shell | Destructive commands run unasked | Deny list (rm -rf /, curl\|sh, force-push main...), read-only commands auto-allowed, others ask; `readonly`/`auto` modes | `permissions.py` |
| 11 | Hung commands | A dev server blocks the agent forever | Per-command timeout; whole process group killed | `tools/bash.py` |
| 12 | Lost work on crash | Session state only in memory | Append-only JSONL sessions; `--resume`; dangling tool calls repaired on load | `session.py` |
| 13 | Unverified "done" | Agent says it is done without running tests, or makes tests pass by skipping or deleting asserts | Plan shown as a checklist; harness detects the project's checks and runs them itself before the agent may finish; failures loop back (capped); weakened tests flagged | `verify.py`, `tools/workflow.py`, `agent.py` |
| 14 | Approve-before-you-see edits | Approval prompts show a summary, not the result; reviewing in a side file breaks flow | Edits land in the real file and show as an inline diff in the open tab; Keep or Undo per file, and the agent is told what was undone | `ui/server.py`, `ui/static/index.html` |
| 15 | Cloud-only models | No offline use; code leaves the machine | Ollama provider with a large context window and a text tool-call fallback | `providers/ollama_provider.py` |

## Sources

- Sourcegraph, "Why coding agents fail in large codebases": https://sourcegraph.com/blog/why-coding-agents-fail-large-codebases
- Morph, "Coding agent harness lessons": https://www.morphllm.com/blog/coding-agent-harness-lessons
- "The Working Set of a Coding Agent: Coherence Debt in Repository-Scale Tasks": https://huggingface.co/papers/2608.16630
- "What Context Does a Coding Agent Actually Need to Act?": https://arxiv.org/pdf/2607.09691
- Syncfusion, "AI coding agents in large codebases": https://www.syncfusion.com/blogs/post/ai-coding-agents-large-codebases
