"""The agent loop: ask the model, run the tools it calls, repeat until it answers."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from .context import COMPACT_PROMPT, ContextManager, render_transcript
from .cost import CostTracker
from .messages import STOP_MAX, STOP_REFUSAL, Message, ToolCall
from .providers.base import Provider
from .session import Session
from .tools.base import ToolContext, ToolRegistry, ToolResult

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

    def _emit(self, kind: str, **data: Any) -> None:
        if self.on_event:
            self.on_event(Event(kind, data))

    def _add(self, message: Message) -> None:
        self.messages.append(message)
        if self.session:
            self.session.append(message)

    def compact(self) -> None:
        """Summarize the session and continue from the summary in a fresh conversation."""
        transcript = render_transcript(self.messages)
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

    def _call_key(self, call: ToolCall) -> str:
        return call.name + json.dumps(call.arguments, sort_keys=True)

    def _run_tool(self, call: ToolCall) -> ToolResult:
        key = self._call_key(call)
        self._recent_calls.append(key)
        self._recent_calls = self._recent_calls[-10:]
        self._emit("tool_start", name=call.name, args=call.arguments)
        result = self.registry.execute(call, self.ctx)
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

    def run(self, user_text: str) -> str:
        """Run one user request to completion. Returns the final assistant text."""
        self._add(Message("user", user_text))
        try:
            for _ in range(self.max_steps):
                if self.context.should_compact(self.messages, self.last_prompt_tokens):
                    self.compact()
                resp = self.provider.complete(self.system_prompt, self.messages, self.registry.specs())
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
                    return resp.message.content

                for call in resp.message.tool_calls:
                    result = self._run_tool(call)
                    self._add(Message("tool", result.content, tool_call_id=call.id, is_error=result.is_error))
            self._emit("notice", text=f"Stopped after {self.max_steps} steps.")
            return f"[stopped after {self.max_steps} steps; say 'continue' to keep going]"
        except KeyboardInterrupt:
            self._close_pending("interrupted by the user")
            raise
