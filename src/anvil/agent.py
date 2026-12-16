"""The agent loop: ask the model, run the tools it calls, repeat until it answers."""
from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Callable

from .context import CHARS_PER_TOKEN, COMPACT_PROMPT, ContextManager, render_transcript
from .cost import CostTracker
from .messages import STOP_MAX, STOP_REFUSAL, Message, ToolCall
from .providers.base import ContextTooLarge, Provider, ProviderError
from .session import Session
from .tools.base import ToolContext, ToolRegistry, ToolResult
from .verify import all_passed, is_test_path, run_checks, summarize, test_integrity

REPEAT_LIMIT = 3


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
        results = run_checks(checks, self.ctx.root)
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

    def _add(self, message: Message) -> None:
        self.messages.append(message)
        if self.session:
            self.session.append(message)

    def compact(self, max_chars: int = 400_000) -> None:
        """Summarize the session and continue from the summary in a fresh conversation."""
        transcript = render_transcript(self.messages, max_chars=max_chars)
        request = [Message("user", f"{COMPACT_PROMPT}\n\n<session>\n{transcript}\n</session>")]
        saved = self.provider.on_text
        self.provider.on_text = None
        try:
            resp = self.provider.complete("You summarize coding sessions precisely.", request, [])
        finally:
            self.provider.on_text = saved
        self.cost.record(self.provider.model, resp.usage)
        before = len(self.messages)
        self.messages = self.context.compacted_history(resp.message.content, self.messages)
        self.last_prompt_tokens = 0
        if self.session:
            self.session.mark_compacted()
            for m in self.messages:
                self.session.append(m)
        self._emit("compact", before=before, after=len(self.messages))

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
        if self.turn.get("shell_writes"):
            self._emit("notice", text="Shell commands this turn may have changed files; those changes are not "
                                      "tracked by Keep/Undo or /undo (check them with git diff).")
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
        checkpoints_before = len(self.ctx.file_state.checkpoints)
        result = self.registry.execute(call, self.ctx)
        if (call.name == "bash" and self.ctx.file_state.changes != changes_before
                and len(self.ctx.file_state.checkpoints) == checkpoints_before):
            self.turn["shell_writes"] = True  # a writing shell command: not covered by edit tracking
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
            budget = e.limit or self.context.compact_at_tokens // 2
            # keep later prompts well under the limit, and make the summary request itself fit
            self.context.compact_at_tokens = min(self.context.compact_at_tokens, int(budget * 0.6))
            self._emit("notice", text=f"{e}; compacting the session and retrying "
                                      f"(compacting from now on at {self.context.compact_at_tokens} tokens)")
            self.compact(max_chars=max(int(budget * 0.5) * CHARS_PER_TOKEN, 4000))
            return self.provider.complete(self.system_prompt, self.messages, self.registry.specs())

    def stop(self) -> None:
        """Ask a running turn to end at the next safe point (before the next model or tool call)."""
        self.stop_requested = True

    def _stopped(self) -> str:
        self._close_pending("not run: the user stopped the turn")
        self._emit("notice", text="Stopped by the user.")
        self._finish()
        return "[stopped by the user]"

    def run(self, user_text: str) -> str:
        """Run one user request to completion. Returns the final assistant text."""
        self.stop_requested = False
        self.provider.on_notice = lambda text: self._emit("notice", text=text)
        self._add(Message("user", user_text))
        self.turn = {"changes_at": self.ctx.file_state.changes, "checkpoints_at": len(self.ctx.file_state.checkpoints),
                     "rounds": 0, "verified": None, "plan_updated": False}
        try:
            for _ in range(self.max_steps):
                if self.stop_requested:
                    return self._stopped()
                if self.context.should_compact(self.messages, self.last_prompt_tokens):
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
                        self._add(Message("user", "Your last reply was cut off by the output limit. Continue."))
                        continue
                    nudge = self._verification_gate()
                    if nudge:
                        self._add(Message("user", nudge))
                        continue
                    self._finish()
                    return resp.message.content

                for call in resp.message.tool_calls:
                    if self.stop_requested:
                        return self._stopped()
                    result = self._run_tool(call)
                    self._add(Message("tool", result.content, tool_call_id=call.id, is_error=result.is_error))
            self._emit("notice", text=f"Stopped after {self.max_steps} steps.")
            self._finish()
            return f"[stopped after {self.max_steps} steps; say 'continue' to keep going]"
        except KeyboardInterrupt:
            self._close_pending("interrupted by the user")
            raise
