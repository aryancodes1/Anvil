"""Context budget: keep tool output small, and compact history before it rots.

Two levers, in order:
1. Prevent: every tool result is capped; overflow goes to a spill file the
   model can page through with read_file, instead of sitting in history.
2. Compact: when the prompt grows past a threshold, summarize the work so far
   and restart the conversation from that summary. The user's open request and
   the most recent steps are carried over word for word, whole steps only (a
   call always stays with its results), so the history stays valid everywhere.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .messages import Message

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def estimate_messages(messages: list[Message]) -> int:
    total = 0
    for m in messages:
        total += estimate_tokens(m.content) + 4
        for tc in m.tool_calls:
            total += estimate_tokens(tc.name + str(tc.arguments))
    return total


def truncate_output(text: str, limit: int, spill_dir: Path | None = None) -> str:
    """Keep the head and tail of long output; write the whole thing to a spill file."""
    if len(text) <= limit:
        return text
    head_len = int(limit * 0.6)
    tail_len = limit - head_len
    omitted = len(text) - head_len - tail_len
    note = f"\n\n[... {omitted} chars omitted"
    if spill_dir is not None:
        spill_dir.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha1(text.encode("utf-8", "surrogateescape")).hexdigest()[:12] + ".txt"
        spill = spill_dir / name
        spill.write_text(text, encoding="utf-8", errors="surrogateescape")
        note += f"; full output saved to {spill} (page through it with read_file offset/limit, or grep it)"
    note += " ...]\n\n"
    return text[:head_len] + note + text[-tail_len:]


COMPACT_PROMPT = """You are compacting a coding session so it can continue in a fresh context.
Write a dense summary another engineer could resume from. Include:
1. The user's goal and any constraints they stated (quote exact requirements).
2. Key facts learned about the codebase: files, functions, conventions (with paths).
3. Every file changed so far and what changed.
4. Commands that were run to build/test, and their latest result.
5. What is done, what is in progress, and the exact next steps.
Be specific. No preamble."""


def render_transcript(messages: list[Message], max_chars: int = 400_000) -> str:
    """Flatten history for the summarizer; long tool outputs are clipped."""
    lines: list[str] = []
    for m in messages:
        if m.role == "tool":
            body = m.content if len(m.content) < 2000 else m.content[:1500] + "\n...[clipped]..."
            lines.append(f"[tool result{' (error)' if m.is_error else ''}]\n{body}")
        else:
            lines.append(f"[{m.role}]\n{m.content}")
            for tc in m.tool_calls:
                lines.append(f"[tool call] {tc.name} {tc.arguments}")
    text = "\n\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars // 4] + "\n...[middle of session clipped]...\n" + text[-(3 * max_chars // 4):]
    return text


class ContextManager:
    def __init__(self, compact_at_tokens: int = 120_000) -> None:
        self.compact_at_tokens = compact_at_tokens

    def should_compact(self, messages: list[Message], last_prompt_tokens: int = 0, limit: int | None = None) -> bool:
        """Use the real prompt size from the last API call when known, else an estimate."""
        size = max(last_prompt_tokens, estimate_messages(messages))
        return size >= (limit or self.compact_at_tokens) and len(messages) > 2

    @staticmethod
    def open_request(messages: list[Message]) -> str:
        """What the user last asked for, skipping messages the harness wrote (verification failures,
        "continue" nudges) and reading through an earlier compaction."""
        for m in reversed(messages):
            if m.role == "user" and m.request != "":
                return m.content if m.request is None else m.request
        return ""

    @staticmethod
    def recent_steps(messages: list[Message], budget: int) -> list[Message]:
        """The longest run of whole steps at the end that fits in `budget` tokens. It starts at an
        assistant message, so no tool result is kept without its call."""
        start, used = len(messages), 0
        for i in range(len(messages) - 1, 0, -1):
            used += estimate_messages([messages[i]])
            if used > budget:
                break
            if messages[i].role == "assistant":
                start = i
        return messages[start:]

    def compacted_history(self, summary: str, messages: list[Message], keep_tokens: int = 0) -> list[Message]:
        """The new conversation: a user message with the summary and the open request, then the most
        recent steps (up to `keep_tokens`) unchanged."""
        request = self.open_request(messages)
        recent = self.recent_steps(messages, keep_tokens)
        last = messages[-1] if messages else None
        pending = ""  # a harness message the model has not answered yet, e.g. failing checks
        if last is not None and last.role == "user" and last.request == "" and not recent:
            pending = f"The harness's latest message was:\n{last.content}\n\n"
        text = (
            "This session was compacted to save context. Summary of the work so far:\n\n"
            f"{summary.strip()}\n\n"
            f"The most recent request was:\n{request}\n\n"
            f"{pending}"
            "Continue from where the work left off. Re-read any file before editing it."
        )
        return [Message(role="user", content=text, request=request), *recent]
