# Anvil - agent entry file

Anvil is an open-source terminal coding agent for large repos (like Claude Code), running on the
user's own shell and files, with pluggable Anthropic, OpenAI and Groq models. What leaves this
repo: the `anvil` CLI (Python package `src/anvil`).

## Where things live

| Folder | What it holds |
|---|---|
| `docs/01_research/` | why: weaknesses of current harnesses this design answers |
| `docs/02_design/` | how: architecture, data flow, decisions |
| `src/anvil/` | the code; its [CONTEXT.md](src/anvil/CONTEXT.md) maps every module to its test |
| `tests/` | one test file per module; fake providers, no network |
| `_tools/` | workspace scripts; `links.py` checks every doc link resolves |
| [CONTEXT.md](CONTEXT.md) | the build sequence: numbered steps, each with its check and status |

## Route by task

| If | Go to | Then stop at |
|---|---|---|
| new to the repo | [README](README.md), then [architecture](docs/02_design/architecture.md) | - |
| adding or changing a feature | [build sequence](CONTEXT.md), then [module map](src/anvil/CONTEXT.md) | its tests pass |
| adding a model provider | `src/anvil/providers/` + `tests/test_provider_*.py` | provider tests pass |
| adding a tool | `src/anvil/tools/` + register in `tools/__init__.py` | tool tests pass |
| asked for status | [CONTEXT.md](CONTEXT.md) status column | report it |

## Rules

- Every behaviour has a unit test; run `.venv/bin/python -m pytest -q` before calling work done.
- Tests never hit the network: providers take an injected `client`.
- Provider-neutral types live in `src/anvil/messages.py`; vendor formats stay inside `providers/`.
- Run `python -I _tools/links.py` after moving docs.
