# Anvil audit - bug list

Audit of commit `11dbed5` on 2026-12-15. Nothing was fixed during the audit; the fixes came after, and each entry's **Status** line says what changed and which test covers it.

**Fix summary:** 25 fixed, 1 partly fixed (#26), 1 left for the owner (#27). `.venv/bin/python -m pytest -q`: 266 passed (was 203). `python -I _tools/links.py`: 0 broken. Live re-checks on Groq: the fix-a-failing-test task ends "✓ verified by deterministic checks" with `anvil -p` exit 0; `groq:qwen/qwen3.8-27b` now works; in the UI, Stop ends a turn waiting on a permission card, a reload frees the agent, the branch label follows Open Folder, and rename no longer shows the row twice.

## What was checked

| Area | How | Result |
|---|---|---|
| Unit tests | `.venv/bin/python -m pytest -q` | 203 passed |
| Doc links | `python -I _tools/links.py` | 0 broken |
| CLI one-shot + REPL, `/model`, `/cost`, `/undo`, `/help` | real `anvil` runs on a temp project | work; bugs 18-20 |
| Agent loop, plan, verification gate, badges | live Groq run (`openai/gpt-oss-120b`, fix a failing test): plan shown, edit, verify, "verified by deterministic checks" | works; bugs 3, 21 |
| Groq 0.5 s spacing, 429 wait-and-retry | live: "rate limit reached; waiting 6s/14s, then continuing" and the turn completed | works; bugs 4, 5, 6, 22 |
| Ollama | server running at 127.0.0.1:11434 with no model pulled: clean "model is not installed; run `ollama pull`" error | no live generation (no model on disk); mocked tests pass |
| Anthropic, OpenAI | no keys on this machine | code review + mocked tests only |
| Web UI | `anvil --ui` in the in-app browser: chat, Allow/Deny card, live edit with inline diff, Keep/Undo, Explorer create/rename/move/duplicate/delete-to-Trash, Open Folder, terminal | mostly works; bugs 7, 8, 11, 13-17 |

Severity: **Critical** = safety control can be bypassed; **High** = a main feature fails or loses user work; **Medium** = wrong behaviour with a workaround; **Low** = cosmetic or edge case.

Repro snippets assume the repo root as cwd and `.venv/bin/python`. `ToolCall` is `anvil.messages.ToolCall`.

---

## 1. Shell commands that write run without asking (and in `readonly` mode) - Critical

- **Status:** Fixed. Newlines, a lone `&` and `<(` now make a command non-read-only; `env` and `less` left the read-only list; `find -fprint/-fprint0/-fprintf/-fls/-okdir`, `sort -o/--output`, `git branch` create/delete/move forms, `git remote add/remove/set-url/...` and `git diff --output` count as writes. Side effect: a quoted `&` (e.g. `grep "a & b"`) now asks, as a quoted `|` already did. Tests: `tests/test_permissions.py` (`test_not_read_only`, `test_read_only`, `test_readonly_mode_refuses_backgrounded_write`).

- **File:** `src/anvil/permissions.py`, `is_read_only_command`
- **Steps:**
  ```python
  from anvil.permissions import is_read_only_command
  for c in ["ls\nrm -rf foo", "ls & rm -rf foo", "env rm -rf foo", "env bash -c 'touch x'",
            "cat a <(touch b)", "find . -fprint out.txt", "sort -o out.txt in.txt",
            "git branch -D main", "git remote add evil u", "git diff --output=x.txt"]:
      print(c, is_read_only_command(c))
  ```
  End to end: `ToolContext(root=d, permissions=Permissions("readonly"))`, run bash `ls & touch pwned.txt` -> `pwned.txt` is created.
- **Expected:** all return False, so `ask` mode prompts and `readonly` mode refuses.
- **Actual:** all return True. Causes: segments are split on `&& || ; |` but not on newline or a single `&`; `env` (runs any program), `less` (has `!` shell escape) are in `READ_ONLY_COMMANDS`; `<(` is not caught; write flags of `find` (`-fprint`, `-fprintf`, `-fls`), `sort -o`, and git subcommands with write forms (`branch -d/-D/-m`, `remote add/remove/set-url`, `diff --output`) are treated as read-only.

## 2. `verify` tool runs any shell command, bypassing the bash deny list - High

- **Status:** Fixed. `Permissions.check_tool("verify", ...)` runs every command through the deny list, in every mode and after "Always allow verify". Test: `test_verify_commands_go_through_the_deny_list`.

- **File:** `src/anvil/tools/workflow.py` (`Verify.run`), `src/anvil/tools/base.py` (`ToolRegistry.execute`), `src/anvil/permissions.py` (`check_tool`)
- **Steps:** auto mode, `registry.execute(ToolCall("1", "verify", {"commands": ["shutdown -h now --help >/dev/null; echo ran"]}), ctx)` -> runs, prints `ran`. The same command through `bash` is refused by the deny list.
- **Expected:** each `verify` command goes through the same checks as `bash` (`check_bash`: deny list, read-only detection, ask/readonly rules). "Always allow verify" should not silently mean "always allow any shell command".
- **Actual:** `check_tool("verify", ...)` never applies `is_denied`; in `auto` mode, or after "Always allow verify", anything runs.

## 3. `verify(commands=[...])` replaces the project's checks, so `verify(["true"])` passes the verification gate - High

- **Status:** Fixed. `ToolContext.checks()` is now the project's checks (config or detected) plus learned ones; `verify(commands=...)` runs the project checks too, so a failing suite can no longer be hidden. Tests: `test_verify_commands_cannot_replace_failing_project_tests`, `test_config_checks_come_first_and_learned_checks_are_added` (replaces the old `test_config_checks_win`, which asserted the old behaviour).

- **File:** `src/anvil/tools/base.py` (`ToolContext.checks`), `src/anvil/tools/workflow.py` (`Verify.run`)
- **Steps:** project with a failing `tests/test_a.py` (`assert 1 == 2`). `ctx.checks()` -> `python3 -m pytest -q`. Call `verify` with `{"commands": ["true"]}`.
- **Expected:** the gate still runs the detected project checks (pytest) before the turn can finish; extra commands the model passes are added, not substituted. The badge only says "verified" when the project's own checks pass.
- **Actual:** "ALL CHECKS PASSED", `ctx.is_verified` is True, and `ctx.checks()` now returns `['true']` for the rest of the session (learned checks win over detected ones), so the automatic gate, the UI Verify button and the "✓ Verified by deterministic checks" badge all pass while the real tests fail. A narrow command such as `pytest tests/test_x.py` has the same effect of hiding the rest of the suite.

## 4. Groq "Failed to parse tool call arguments as JSON" during streaming kills the turn - High

- **Status:** Fixed. `is_bad_generation` accepts status 400 or no status (the streamed form). Test: `test_streamed_bad_generation_without_status_is_resampled`.

- **File:** `src/anvil/providers/openai_provider.py`, `is_bad_generation`
- **Seen live:** UI chat on `groq:openai/gpt-oss-120b` ended with `APIError: Failed to parse tool call arguments as JSON` and no retry.
- **Steps:**
  ```python
  import httpx2, openai
  from anvil.providers.openai_provider import is_bad_generation
  req = httpx2.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
  e = openai.APIError("Failed to parse tool call arguments as JSON", req, body={"code": "tool_use_failed"})
  print(is_bad_generation(e))  # False
  ```
  (this openai SDK build depends on `httpx2`, not `httpx`.)
- **Expected:** treated as a malformed generation and re-sampled (up to `MAX_BAD_GENERATIONS`), like the non-streamed 400 case.
- **Actual:** `is_bad_generation` returns False because the streamed error has no `status_code` (it requires `== 400`); the exception reaches the agent and the turn ends.

## 5. `max_completion_tokens=32000` is sent to every OpenAI-compatible model; Groq models with smaller limits fail - High

- **Status:** Fixed. A 400 naming the model's output cap lowers `max_completion_tokens` to it, retries, and remembers the cap per endpoint and model. Live check: `groq:qwen/qwen3.8-27b` now answers ("allows at most 16384 output tokens; retrying with that"). Test: `test_max_tokens_over_model_limit_is_lowered_and_retried`.

- **File:** `src/anvil/providers/base.py` (`max_tokens=32000` default), `src/anvil/providers/openai_provider.py` (`build_params`)
- **Steps:** `make_provider("groq:qwen/qwen3.8-27b").complete("sys", [Message("user", "Say hi")], [])` (a model Groq lists today, max completion 16384).
- **Expected:** the call works (cap max tokens to the model's limit, or on this specific 400 retry once with the limit the error names).
- **Actual:** `400 - max_completion_tokens must be less than or equal to 16384`. The model is unusable from Anvil.

## 6. Groq 413 "Request too large ... tokens per minute" is not handled; long sessions die - High

- **Status:** Fixed. A 413 / "Request too large" raises `ContextTooLarge` with the limit; the agent compacts with a transcript clipped to fit, lowers `compact_at` to 60% of the limit and retries once; a single oversized request gets a clear error. Tests: `test_request_too_large_raises_context_too_large`, `test_request_too_large_compacts_and_retries`, `test_single_request_too_large_is_reported`.

- **File:** `src/anvil/providers/openai_provider.py` (`complete`), `src/anvil/agent.py` (compaction trigger), `src/anvil/cli.py` / `ui/server.py` (`compact_at` default 120000)
- **Steps:** send one request above the account's TPM limit (free tier `openai/gpt-oss-120b` = 8000 TPM), e.g. a 40k-token user message through `GroqProvider.complete`.
- **Expected:** a clear, actionable error ("request is larger than your Groq per-minute token limit (8000); compacting / use a smaller context"), and the agent compacts and retries once instead of failing; or a Groq-aware default `compact_at` below the limit.
- **Actual:** raw `APIStatusError 413 ... Limit 8000, Requested 40120` reaches the user and the turn ends. Because compaction only starts at 120k tokens, any Groq free-tier session that grows past ~8k prompt tokens fails this way.

## 7. Saving a file in the UI lets the agent overwrite the user's edit without re-reading - High

- **Status:** Fixed. `UIState.save` forgets the file (the agent must re-read it) and bumps `changes` (drops a stale "verified"). Test: `test_user_save_makes_agent_reread_before_writing`.

- **File:** `src/anvil/ui/server.py`, `UIState.save`
- **Steps:** agent reads `f.txt`; user edits it in the editor and saves (`PUT /api/file`); agent calls `write_file` on `f.txt`.
- **Expected:** `write_file`/`edit_file` refuse with "changed on disk since you read it; read it again" (the stale-read guard), so the user's edit is not lost.
- **Actual:** `save` calls `file_state.mark(p, content)`, recording content the agent never saw as "read". `write_file` succeeds and the user's edit is silently replaced (`write after user save: updated f.txt`, file now holds the agent's text). Fix direction: `forget(p)` instead of `mark`, and bump `file_state.changes` so a previous "verified" status is dropped.

## 8. A dropped chat stream leaves the agent blocked for 10 minutes and the UI locked; no way to stop a turn - High

- **Status:** Fixed. The chat stream sends a keep-alive every 5 s; when the page has gone, the turn is stopped and open permission requests are answered "no" (freed in seconds, not 600 s). New `POST /api/stop` and a Stop button; a reloaded page that finds a turn running shows Stop and waits for it. Checked live in the UI. Tests: `test_dropped_stream_answers_permission_no_and_frees_the_agent`, `test_stop_button_ends_a_turn_waiting_for_permission`, `test_stop_ends_the_turn_before_the_next_tool`.

- **File:** `src/anvil/ui/server.py` (`UIState._ask`, `chat`, `_stream_chat`), `src/anvil/ui/static/index.html`
- **Steps:** in `ask` mode send "Run exactly this bash command now: touch b.txt"; when the "Allow bash?" card appears, reload the page (or abort the `/api/chat` fetch). Then send any message.
- **Expected:** when the stream closes, pending permission requests are answered "no" (or re-offered to the reloaded page), the turn ends, and the next message works. The UI also offers a Stop button that interrupts a running turn.
- **Actual:** `POST /api/chat` returns `409 the agent is already working` and `/api/info` shows `busy: true` until `PERMISSION_TIMEOUT` (600 s) expires. The reloaded page cannot see or answer the pending request, and there is no stop/cancel endpoint or button.

## 9. Deny list misses common destructive forms - Medium

- **Status:** Fixed. The `rm` pattern allows long options between flags and path, quotes, `/*`, `~/`, `$HOME/`, `${HOME}`, and `-R`. Paths below home or root (`rm -rf ~/project/build`, `/tmp/x`) are still allowed. Tests: `test_deny_list`, `test_not_denied`.

- **File:** `src/anvil/permissions.py`, `DENY_PATTERNS`
- **Steps:** `is_denied(c)` for `rm -rf ~/`, `rm -rf /*`, `rm -rf $HOME/`, `sudo rm -rf --no-preserve-root /`.
- **Expected:** all denied (they are what the first pattern is meant to stop).
- **Actual:** all return None. Only `rm -rf /`, `rm -fr ~`, `rm -r -f /` are caught: the pattern requires whitespace or end or `/*` right after `/`, `~` or `$HOME`, and does not allow long options such as `--no-preserve-root` between the flags and the path.

## 10. Whitespace-tolerant `edit_file` adds a blank line when old/new end with a newline - Medium

- **Status:** Fixed. Trailing blank lines of `new_string` are trimmed to match the trimmed span. Test: `test_fuzzy_edit_does_not_add_a_blank_line`.

- **File:** `src/anvil/tools/files.py`, `apply_edit` (fuzzy branch)
- **Steps:** `apply_edit("a\nb  \nc\n", "b\n", "B\n")` and `apply_edit("def f():\n    x = 1\n    y = 2\n", "x = 1  \ny = 2\n", "x = 10\ny = 20\n")`.
- **Expected:** `"a\nB\nc\n"` and `"def f():\n    x = 10\n    y = 20\n"`.
- **Actual:** `"a\nB\n\nc\n"` and `"def f():\n    x = 10\n    y = 20\n\n"`. Trailing blank lines are trimmed from the matched span (`n`) but not from `new_block`, so its trailing `""` becomes an extra line.

## 11. The UI terminal and the agent share one working directory - Medium

- **Status:** Fixed. The terminal panel has its own `ToolContext` (own cwd) sharing the agent's `FileState`, so terminal writes still invalidate the agent's reads. Test: `test_terminal_has_its_own_cwd`.

- **File:** `src/anvil/ui/server.py`, `UIState.run` (uses `self.ctx`, the agent's context)
- **Steps:** in the terminal panel run `cd sub`; the agent then runs bash `pwd`.
- **Expected:** the user's terminal has its own cwd; the agent's bash still starts where the agent left it (the project root at first).
- **Actual:** the agent's bash runs in `.../sub`. The reverse also happens (an agent `cd` moves the user's terminal), and terminal commands run concurrently with the agent's turn on the same context.

## 12. `/undo` (CLI) and the UI Undo button overwrite later edits without checking - Medium

- **Status:** Fixed. `FileState.undo` refuses (with a message) when the file is not what the agent last wrote or read; CLI `/undo` and the UI Undo button show that message. Tests: `test_undo_refuses_after_a_later_edit` (CLI), `test_undo_refuses_to_overwrite_a_later_user_edit` (UI).

- **File:** `src/anvil/tools/base.py`, `FileState.undo`
- **Steps:** agent reads `f.txt` (`v1`), edits it to `v2`; user then changes the file to `user work`; run `/undo` (or click Undo in the Agent panel).
- **Expected:** undo refuses (or asks) because the file is no longer what the agent wrote; or at least reports that newer changes would be lost.
- **Actual:** file silently becomes `v1`; the user's change is lost.

## 13. Malformed JSON in a UI API request drops the connection - Medium

- **Status:** Fixed. A body that is not a JSON object gets `400 invalid JSON body`. Test: `test_bad_json_body_gets_400`.

- **File:** `src/anvil/ui/server.py`, `Handler._body` (and `do_POST` / `do_PUT`)
- **Steps:** `fetch("/api/fs", {method: "POST", headers: {"X-Anvil-Token": TOKEN}, body: "{not json"})`.
- **Expected:** `400 {"error": "invalid JSON body"}`.
- **Actual:** `JSONDecodeError` traceback on the server's stderr, the browser gets "Failed to fetch" with no response. A JSON value that is not an object (e.g. `[]`) also crashes on `data.get`.

## 14. The Agent panel's global Undo does not tell the agent - Medium

- **Status:** Fixed. `/api/undo` moved into `UIState.undo_last`: adds the file to `review_notes` and forgets it. Test: `test_global_undo_tells_the_agent_and_forgets_the_file`.

- **File:** `src/anvil/ui/server.py`, `/api/undo` route
- **Steps:** let the agent edit a file, click the Undo (↶) button in the Agent panel header, then send another message.
- **Expected:** like per-file Undo in the review card, the next turn starts with "[The user undid your changes to: <file> ...]" and the file is forgotten in `file_state` so the agent re-reads it.
- **Actual:** no note is added to `review_notes`; the agent is not told its change was reverted (and `FileState.undo` marks the old content as read, so it can keep editing on a wrong picture of the file).

## 15. UI state-changing endpoints race with a running agent turn - Medium

- **Status:** Fixed. `clear`, `model`, `undo`, `review` and the Explorer `fs` operations (except Reveal) are refused while a turn runs ("wait for the agent to finish (or press Stop)"). `/api/run` is not blocked: the terminal now has its own cwd (#11), so the user keeps a shell during long turns. Test: `test_state_changes_refused_while_agent_busy`.

- **File:** `src/anvil/ui/server.py`: `/api/clear`, `/api/model`, `/api/undo`, `/api/review`, `/api/fs`, `/api/run`
- **Steps:** while the agent is working, `POST /api/clear` (or switch model, or Undo).
- **Expected:** refused with "wait for the agent to finish" (as `/api/open` and `/api/verify` already do via `busy`), or applied safely after the turn.
- **Actual:** `clear` replaces `state.agent` while the worker thread keeps running the old agent (its events still stream, its history is then dropped); `set_model` swaps `agent.provider` mid-loop; `/api/undo` and `/api/review` mutate `file_state.checkpoints` while the agent appends to it. Only the page's `state.busy` check (client side) prevents this for New conversation.

## 16. Open Folder leaves the old git branch in the status bar - Low

- **Status:** Fixed. `/api/info` returns the workspace's `branch`; the status bar reads it on every `loadInfo` (startup and Open Folder). Checked live: `⎇ master` → `⎇ no-git` after opening a non-git folder.

- **File:** `src/anvil/ui/static/index.html`, `openFolder` (branch is only fetched in the startup IIFE)
- **Steps:** start the UI in a git repo on `master`, Open Folder a non-git folder.
- **Expected:** status bar shows `⎇ no-git` (or the new repo's branch).
- **Actual:** still `⎇ master`.

## 17. Explorer rename shows the original row and the input at once - Low

- **Status:** Fixed. `inlineInput` takes an `onClose`; rename hides the row until the input closes and shows it again on cancel or failure (the `setTimeout` is gone). Checked live in the UI.

- **File:** `src/anvil/ui/static/index.html`, `renameEntry`
- **Steps:** select a file, press F2 (or Enter on macOS, or context menu Rename…).
- **Expected:** the row is replaced by the input box (VS Code behaviour).
- **Actual:** both the original row and the input row are visible; the `setTimeout(..., 0)` meant as a fallback re-shows the row immediately while the input is still open.

## 18. CLI prints the end-of-turn notices on the same line as the answer - Low

- **Status:** Fixed. The CLI tracks an open line after streamed text and ends it before notices and tool lines. Test: `test_notices_start_on_a_new_line_after_streamed_text`. Checked live.

- **File:** `src/anvil/cli.py` (`on_event` "summary"), with streaming in `write_text`
- **Steps:** `anvil -p "<task that edits a file>"`.
- **Expected:** answer, newline, then `· changed: calc.py`.
- **Actual:** `...All tests now pass.· changed: calc.py` (no newline after streamed text before notices).

## 19. `anvil -p` exits 0 when the task fails - Low

- **Status:** Fixed. `anvil -p` returns 1 when the task ends in an error or interrupt. Test: `test_one_shot_exits_non_zero_on_error`.

- **File:** `src/anvil/cli.py`, `main` / `run_task`
- **Steps:** `env -u OPENAI_API_KEY anvil -m openai -p hi; echo $?`
- **Expected:** non-zero exit (e.g. 1) on provider or other errors, so scripts and CI can detect failure.
- **Actual:** prints `provider error: OPENAI_API_KEY is not set` and exits 0.

## 20. Cost shows `$0.0000` for providers with no price list - Low

- **Status:** Fixed. The report shows a dollar figure only after at least one priced call. Test: `test_cost_has_no_dollar_figure_before_a_priced_call`.

- **File:** `src/anvil/cost.py` (`priced` starts True), `src/anvil/ui/static/index.html` (`costLabel`)
- **Steps:** start CLI or UI on Groq, run `/cost` before any call (UI status bar shows the same).
- **Expected:** no dollar figure (tokens only), as after the first unpriced call.
- **Actual:** `0 calls | ... | $0.0000`; UI status bar shows `$0.0000`.

## 21. The plan from an earlier turn is re-shown and never cleared - Low

- **Status:** Fixed. The summary carries a plan only if `update_plan` ran this turn; CLI `/clear` and UI New conversation reset `ctx.plan` and the learned checks. Tests: `test_summary_only_carries_a_plan_set_this_turn`, `test_clear_resets_plan_and_learned_checks` (CLI and UI).

- **File:** `src/anvil/agent.py` (`run` / `_finish`), `src/anvil/cli.py` (`/clear`), `src/anvil/ui/server.py` (`clear`, `_set_root` is fine)
- **Steps:** turn 1 calls `update_plan`; turn 2 (or after `/clear` / New conversation) does not.
- **Expected:** turn 2's summary has no plan; `/clear` and New conversation reset `ctx.plan` (and the learned checks from bug 3).
- **Actual:** the summary event carries turn 1's plan and the UI re-renders it under turn 2.

## 22. Groq pacing resets when the model is switched - Low

- **Status:** Fixed. The last-call time is kept per endpoint at module level, so a new provider instance after a model switch still waits. Test: `test_groq_spacing_survives_a_model_switch`; an autouse fixture in `tests/conftest.py` resets it per test.

- **File:** `src/anvil/providers/openai_provider.py` (`_last_call` per instance), `cli.py` `/model`, `ui/server.py` `set_model`
- **Steps:** make a Groq call, `/model groq:openai/gpt-oss-20b`, make another call immediately.
- **Expected:** at least 0.5 s between the two calls (the limit is per account).
- **Actual:** the new provider instance starts with `_last_call = 0`, so the second call goes out at once. Keep the last-call time per provider class/base URL (module level), not per instance.

## 23. grep fails on a path outside the project; `src/**/*.py` misses files directly in `src/` - Low

- **Status:** Fixed. The Python grep searches folders outside the project (absolute paths in results), and `**/` matches zero or more folders in both grep's `glob` and the `glob` tool. Test: `test_grep_outside_project_and_globstar_matches_zero_dirs`.

- **File:** `src/anvil/tools/search.py` (`python_grep`, `_glob_match`); ripgrep is not installed here, so the Python path is the one used
- **Steps:** `grep {"pattern": "hello", "path": "/some/other/dir"}`; `glob {"pattern": "src/**/*.py"}` with `src/x.py` present; `grep {"pattern": "hello", "glob": "src/**/*.py"}`.
- **Expected:** grep searches the outside directory (reads are allowed anywhere) or says it can't; `**/` matches zero or more directories, so `src/x.py` is found.
- **Actual:** `ValueError: ... is not in the subpath of ...`; `no files match`; `no matches`.

## 24. A retry after a mid-stream failure repeats the streamed text - Low

- **Status:** Fixed (by notice). When a retry follows a failure after text was already streamed, the retry notice says "the partial reply above is discarded". The UI/CLI still show the partial text; removing it would need a new stream event. Test: `test_retry_after_mid_stream_failure_says_text_is_discarded`.

- **File:** `src/anvil/providers/openai_provider.py`, `complete` / `consume`
- **Steps:** a stream that emits some content chunks and then raises a transient error (5xx / connection drop) or a bad-generation error, then succeeds on retry.
- **Expected:** the user sees the reply once (e.g. a notice "retrying" and no duplicate, or the UI/CLI told to discard the partial text).
- **Actual:** text pieces already passed to `on_text` stay on screen and the retried reply is appended after them.

## 25. `Retry-After` given as an HTTP date is ignored - Low

- **Status:** Fixed. An HTTP-date `Retry-After` is turned into seconds until that time. Test: `test_retry_after_http_date`.

- **File:** `src/anvil/providers/openai_provider.py`, `retry_delay`
- **Steps:** `retry_delay({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, 0)`.
- **Expected:** seconds until that time (RFC 9110 allows either form).
- **Actual:** `ValueError` is swallowed and the 1 s exponential backoff is used.

## 26. File changes made through bash are invisible to Keep/Undo and `/undo` - Low (design gap)

- **Status:** Partly fixed. When a bash call that looks like it writes files bumps `changes` without an edit checkpoint, the turn ends with a notice that those changes are not tracked by Keep/Undo or `/undo` (check them with git diff). Not done: snapshotting files around shell commands so they can be undone, and detecting writes by commands like `python -c` (needs a design choice). Test: `test_writing_shell_command_gets_an_untracked_changes_notice`.

- **File:** `src/anvil/tools/bash.py`, `src/anvil/ui/server.py`
- **Steps:** agent runs `cat > notes.txt <<EOF ... EOF` or `sed -i ...` or `python -c "open('x','w')..."`.
- **Expected:** at least a notice in the summary/UI that files may have changed outside edit tracking (and the tree refreshes).
- **Actual:** no review card, no undo, summary says "No files changed" while `file_state.changes` was bumped (and for `python -c` not even that, so the verification gate is skipped).

## 27. Read-only tools read any file on disk, including secrets, without asking - Low (confirm intent)

- **Status:** Not changed: left for the owner. Reads anywhere on disk are documented as intended (`ToolContext.resolve`). Asking before reading outside the root or `.env`-style files is a product decision; it would add prompts to common reads such as library sources.

- **File:** `src/anvil/tools/base.py` (`ToolContext.resolve`: "Reads may go anywhere on disk"), `src/anvil/tools/files.py`
- **Steps:** in `ask` mode the model calls `read_file {"path": "~/.ssh/id_rsa"}` or `.env`.
- **Expected:** reads outside the project root (and of `.env`-style files) ask first in `ask` mode.
- **Actual:** read without a prompt and sent to the model provider. Documented as intended, listed so the owner can decide.
