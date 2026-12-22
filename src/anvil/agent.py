"""The agent loop: ask the model, run the tools it calls, repeat until it answers."""
from __future__ import annotations

import json
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Callable

from .context import CHARS_PER_TOKEN, COMPACT_PROMPT, ContextManager, render_transcript
from .cost import CostTracker
from .messages import STOP_MAX, STOP_REFUSAL, Message, ToolCall
from .providers.base import ContextTooLarge, Provider, ProviderError, TurnStopped
from .session import Session
from .tools.base import ToolContext, ToolRegistry, ToolResult
from .verify import all_passed, is_test_path, run_checks, summarize, test_integrity

_NEXT_STEP = re.compile(r"\b(let'?s|let me|i will|i'll|i am going to|i'm going to|we will|we'll|we need to|we can|now we|next,? (?:i|we))\b"
                        r"|^#+ *(?:current )?step\b", re.I | re.M)


def announces_next_step(text: str) -> bool:
    """The reply ends by announcing an action (or with an empty code block) instead of finishing."""
    tail = text.strip()[-400:]
    if not tail:
        return True
    if re.search(r"```[a-z]*\s*```\s*$", tail) or tail.endswith(":"):
        return True
    return bool(_NEXT_STEP.search(tail))


REPEAT_LIMIT = 3
KEEP_RECENT_TOKENS = 30_000  # at most this much of the latest steps survives a compaction word for word


@dataclass
class Event:
    kind: str  # "tool_start" | "tool_end" | "compact" | "notice"
    data: dict[str, Any]


class Agent:
    def __init__(
        self,
        provider: Provider,
        registry: ToolRegistry,
        ctx: ToolContext,
        system_prompt: str,
        context: ContextManager | None = None,
        session: Session | None = None,
        cost: CostTracker | None = None,
        max_steps: int = 60,
        on_event: Callable[[Event], None] | None = None,
        messages: list[Message] | None = None,
        verify_rounds: int = 3,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.ctx = ctx
        self.system_prompt = system_prompt
        self.context = context or ContextManager()
        self.session = session
        self.cost = cost or CostTracker()
        self.max_steps = max_steps
        self.on_event = on_event
        self.messages: list[Message] = list(messages or [])
        self.last_prompt_tokens = 0
        self._limits: dict[str, int] = {}  # model label -> compaction limit learned from its errors
        self._recent_calls: list[str] = []
        self.verify_rounds = verify_rounds  # 0 turns the verification gate off
        self.stop_requested = False  # set from another thread (UI Stop button) to end the turn early
        self.provider.on_notice = lambda text: self._emit("notice", text=text)
        self.turn: dict[str, Any] = {}

    # ---------- verification gate ----------
    def _changed_files(self) -> list[str]:
        paths: list[str] = []
        for path, _ in self.ctx.file_state.checkpoints[self.turn["checkpoints_at"]:]:
            rel = self.ctx.rel(Path(path))
            if rel not in paths:
                paths.append(rel)
        return paths

    def _verification_gate(self) -> str | None:
        """Called when the model wants to finish. Returns a message that sends it back to work,
        or None when the turn may end. The harness runs the checks itself: deterministic exit codes,
        not the model's word, decide whether the work is verified."""
        if not self.verify_rounds or self.ctx.file_state.changes == self.turn["changes_at"]:
            return None  # nothing changed this turn
        if self.ctx.is_verified:
            self.turn["verified"] = True
            return None
        if self.turn["rounds"] >= self.verify_rounds:
            self.turn["verified"] = False
            self._emit("notice", text=f"Stopping: still not verified after {self.verify_rounds} verification rounds.")
            return None
        self.turn["rounds"] += 1
        checks = self.ctx.checks()
        if not checks:
            return ("You changed files, but this project has no test command I can run, so the change is unverified. "
                    "Add a small deterministic test (no network, no randomness, no sleeps) that covers the change, "
                    "then call the verify tool with commands=[...] that runs it. Finish only after it passes.")
        self._emit("verify_start", checks=[{"name": c.name, "command": c.command} for c in checks])
        results = run_checks(checks, self.ctx.root, should_stop=self.ctx.should_stop)
        self.ctx.record_verification(results)
        passed = all_passed(results)
        self._emit("verify", passed=passed, results=[r.to_dict() for r in results], auto=True)
        if passed:
            self.turn["verified"] = True
            return None
        return ("Automatic verification FAILED, so the task is not done yet. Results:\n"
                f"{summarize(results)}\n\n"
                "Find the root cause and fix the code. Only change a test if the test itself is wrong, and say so. "
                "Update the plan, then finish again; the checks will re-run.")

    def _emit(self, kind: str, **data: Any) -> None:
        if self.on_event:
            self.on_event(Event(kind, data))

    @property
    def compact_limit(self) -> int:
        """Prompt tokens at which to compact for the current model: the configured limit, lowered to fit
        a small context window or a limit this model's API reported. Per model, so switching to a bigger
        one lifts it again."""
        limit = self.context.compact_at_tokens
        window = getattr(self.provider, "context_window", None)
        if window:
            limit = min(limit, int(window * 0.6))  # the rest holds the system prompt, tools and the reply
        return min(limit, self._limits.get(self.provider.label, limit))

    def _add(self, message: Message) -> None:
        message.scrub()
        self.messages.append(message)
        if self.session:
            self.session.append(message)

    def compact(self, max_chars: int = 400_000) -> bool:
        """Summarize the session and continue from the summary plus the latest steps. False, with the
        history untouched, when the model gave no summary."""
        max_chars = min(max_chars, self.compact_limit * 3)  # the summary request must fit the model too
        transcript = render_transcript(self.messages, max_chars=max_chars)
        request = [Message("user", f"{COMPACT_PROMPT}\n\n<session>\n{transcript}\n</session>")]
        saved = self.provider.on_text
        self.provider.on_text = None
        try:
            resp = self.provider.complete("You summarize coding sessions precisely.", request, [])
        finally:
            self.provider.on_text = saved
        self.cost.record(self.provider.model, resp.usage)
        if resp.stop_reason == STOP_REFUSAL or not resp.message.content.strip():
            self._emit("notice", text="Compaction failed: the model returned no summary. The history is unchanged.")
            return False
        before = len(self.messages)
        self.messages = self.context.compacted_history(resp.message.content, self.messages,
                                                       min(self.compact_limit // 4, KEEP_RECENT_TOKENS))
        self.last_prompt_tokens = 0
        if self.session:
            self.session.mark_compacted()
            for m in self.messages:
                self.session.append(m)
        self._emit("compact", before=before, after=len(self.messages))
        return True

    def _test_warnings(self) -> dict[str, list[str]]:
        """Compare each test file changed this turn with its state before the turn."""
        first_before: dict[str, str | None] = {}
        for path, previous in self.ctx.file_state.checkpoints[self.turn["checkpoints_at"]:]:
            first_before.setdefault(path, previous)
        out: dict[str, list[str]] = {}
        for path, before in first_before.items():
            rel = self.ctx.rel(Path(path))
            if not is_test_path(rel):
                continue
            p = Path(path)
            after = p.read_text(errors="replace") if p.exists() else None
            warnings = test_integrity(before, after)
            if warnings:
                out[rel] = warnings
        return out

    def _finish(self) -> None:
        changed = self._changed_files()
        self.turn["changed"] = changed
        self.turn["test_warnings"] = self._test_warnings()
        for rel, warnings in self.turn["test_warnings"].items():
            self._emit("notice", text=f"Check {rel}: " + "; ".join(warnings))
        if self.ctx.untracked_writes:
            self._emit("notice", text="Shell commands this turn may have changed files that Keep/Undo and /undo "
                                      "cannot restore: binary, very large or git-ignored files, files outside the "
                                      "project, a git checkout or a bulk change (check with git status).")
        if self.ctx.file_state.changes != self.turn["changes_at"] and self.turn["verified"] is None:
            self.turn["verified"] = self.ctx.is_verified if self.verify_rounds else None
        # only a plan this turn set or updated: an earlier turn's plan is not re-shown as this one's
        plan = list(self.ctx.plan) if self.turn.get("plan_updated") else []
        self._emit("summary", changed=changed, verified=self.turn["verified"], plan=plan,
                   test_warnings=self.turn["test_warnings"])

    def _call_key(self, call: ToolCall) -> str:
        return call.name + json.dumps(call.arguments, sort_keys=True)

    def _run_tool(self, call: ToolCall) -> ToolResult:
        key = self._call_key(call)
        self._recent_calls.append(key)
        self._recent_calls = self._recent_calls[-10:]
        self._emit("tool_start", name=call.name, args=call.arguments)
        changes_before = self.ctx.file_state.changes
        result = self.registry.execute(call, self.ctx)
        if self.ctx.file_state.changes != changes_before:
            self._recent_calls = [key]  # files changed: running the same test again is progress, not a loop
        if call.name == "update_plan" and not result.is_error:
            self.turn["plan_updated"] = True
            self._emit("plan", steps=list(self.ctx.plan))
        if call.name == "verify" and self.ctx.last_verification:
            self._emit("verify", passed=not result.is_error, auto=False,
                       results=[r.to_dict() for r in self.ctx.last_verification])
        repeats = sum(1 for k in self._recent_calls if k == key)
        if repeats >= REPEAT_LIMIT:
            result.content += (f"\n\n[note: this exact {call.name} call has now run {repeats} times. "
                               "It is not making progress; try a different approach.]")
        self._emit("tool_end", name=call.name, is_error=result.is_error, content=result.content)
        return result

    def _close_pending(self, reason: str) -> None:
        """Give every unanswered tool call a result so the history stays valid."""
        if not self.messages or self.messages[-1].role not in ("assistant", "tool"):
            return
        answered = set()
        i = len(self.messages) - 1
        while i >= 0 and self.messages[i].role == "tool":
            answered.add(self.messages[i].tool_call_id)
            i -= 1
        if i >= 0 and self.messages[i].role == "assistant":
            for tc in self.messages[i].tool_calls:
                if tc.id not in answered:
                    self._add(Message("tool", reason, tool_call_id=tc.id, is_error=True))

    def _complete(self) -> Any:
        """One model call. If the request is too large for the provider (Groq 413 over the per-minute
        token limit), compact the session to fit under the limit and try once more."""
        try:
            return self.provider.complete(self.system_prompt, self.messages, self.registry.specs())
        except ContextTooLarge as e:
            if len(self.messages) <= 2:
                raise ProviderError(f"{e}. This single request is too big; shorten it or switch model.") from e
            budget = e.limit or self.compact_limit // 2
            # keep later prompts well under the limit, and make the summary request itself fit
            self._limits[self.provider.label] = min(self.compact_limit, int(budget * 0.6))
            self._emit("notice", text=f"{e}; compacting the session and retrying "
                                      f"(compacting from now on at {self.compact_limit} tokens)")
            if not self.compact(max_chars=max(int(budget * 0.5) * CHARS_PER_TOKEN, 4000)):
                raise
            return self.provider.complete(self.system_prompt, self.messages, self.registry.specs())

    def stop(self) -> None:
        """Ask a running turn to end at the next safe point (before the next model or tool call)."""
        self.stop_requested = True

    def _stopped(self) -> str:
        self._close_pending("not run: the user stopped the turn")
        self._emit("notice", text="Stopped by the user.")
        self._finish()
        return "[stopped by the user]"

    def _unfinished_nudge(self, text: str) -> str | None:
        """Small local models often say what they will do next and then stop without the tool call.
        For providers that ask for it, catch that (at most twice in a row) and ask for the call."""
        if not getattr(self.provider, "nudge_unfinished", False) or self.turn.get("nudges", 0) >= 2:
            return None
        unchanged = self.ctx.file_state.changes == self.turn.get("changes_at")
        if not announces_next_step(text) and not (unchanged and "```" in text):
            return None
        self.turn["nudges"] = self.turn.get("nudges", 0) + 1
        named = {n for n in self.registry.tools if n in text}
        if not named and "verif" in text.lower() and "verify" in self.registry.tools:
            named = {"verify"}
        hint = getattr(self.provider, "call_format_hint", "")
        if hint and len(named) == 1:
            hint = hint.replace("TOOL_NAME", named.pop())
        return ("You described a next step but made no tool call, so nothing happened. Code written in a reply "
                "does not change any file: use edit_file or write_file. If the task is not finished, make the next "
                "tool call now (one call, no explanation first). If it is finished, give your final answer."
                + (f"\n{hint}" if hint else ""))

    def run(self, user_text: str) -> str:
        """Run one user request to completion. Returns the final assistant text."""
        self.stop_requested = False
        self.ctx.should_stop = lambda: self.stop_requested
        self.ctx.untracked_writes = False
        self.provider.on_notice = lambda text: self._emit("notice", text=text)
        self._add(Message("user", user_text))
        self.turn = {"changes_at": self.ctx.file_state.changes, "checkpoints_at": len(self.ctx.file_state.checkpoints),
                     "rounds": 0, "verified": None, "plan_updated": False, "nudges": 0}
        try:
            for _ in range(self.max_steps):
                self.provider.should_stop = self.ctx.should_stop
                if self.stop_requested:
                    return self._stopped()
                if self.context.should_compact(self.messages, self.last_prompt_tokens, self.compact_limit):
                    self.compact()
                resp = self._complete()
                self.cost.record(self.provider.model, resp.usage)
                self.last_prompt_tokens = resp.usage.context_tokens
                self._add(resp.message)

                if resp.stop_reason == STOP_REFUSAL:
                    self._close_pending("not run: the model declined the request")
                    self._emit("notice", text="The model declined this request.")
                    return resp.message.content or "[the model declined this request]"

                if not resp.message.tool_calls:
                    if resp.stop_reason == STOP_MAX:
                        self._emit("notice", text="Output hit max_tokens; asking the model to continue.")
                        self._add(Message("user", "Your last reply was cut off by the output limit. Continue.",
                                          request=""))
                        continue
                    nudge = self._unfinished_nudge(resp.message.content)
                    if nudge:
                        self._emit("notice", text="The model stopped mid-task; asking it to make the next tool call.")
                        self._add(Message("user", nudge, request=""))
                        continue
                    nudge = self._verification_gate()
                    if nudge:
                        self._add(Message("user", nudge, request=""))
                        continue
                    self._finish()
                    return resp.message.content

                self.turn["nudges"] = 0  # the cap counts nudges in a row, without a tool call between
                for call in resp.message.tool_calls:
                    if self.stop_requested:
                        return self._stopped()
                    result = self._run_tool(call)
                    self._add(Message("tool", result.content, tool_call_id=call.id, is_error=result.is_error))
            self._emit("notice", text=f"Stopped after {self.max_steps} steps.")
            self._finish()
            return f"[stopped after {self.max_steps} steps; say 'continue' to keep going]"
        except TurnStopped:
            return self._stopped()
        except BaseException as e:  # whatever went wrong, the next request needs a result for every call
            self._close_pending("interrupted by the user" if isinstance(e, KeyboardInterrupt)
                                else f"not run: the turn ended with an error ({type(e).__name__})")
            raise
