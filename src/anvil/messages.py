"""Provider-neutral conversation types.

Every provider converts to and from these, so the agent loop, session store
and context manager never see a vendor format.
"""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field, fields
from typing import Any


def scrub(value: Any) -> Any:
    """Replace lone surrogates (bytes of a non-UTF-8 file, half an emoji from a model) with U+FFFD, in
    strings at any depth. They cannot be encoded as UTF-8, so one of them in the history would make
    every later request, and the session file, fail."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
            return value
        except UnicodeEncodeError:
            return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    if isinstance(value, dict):
        return {scrub(k): scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


def new_call_id() -> str:
    """For models that give their calls no id. Unique in the whole session: Anthropic rejects a history
    where two calls share one, so per-reply counters break once the user switches model."""
    return "call_" + uuid.uuid4().hex[:16]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    parse_error: str | None = None  # set when the model sent arguments that are not valid JSON
    extra: dict[str, Any] | None = None  # provider data to send back with the call (Gemini's thought signature)


@dataclass
class Message:
    role: str  # "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None  # for role == "tool"
    is_error: bool = False  # for role == "tool"
    raw: Any = None  # provider-native assistant content, replayed unchanged to the same provider
    provider: str | None = None  # which provider produced `raw`
    # for role == "user": None, the text is what the user asked. Otherwise the harness wrote this message:
    # "" for a nudge, or the user's open request carried over by a compaction.
    request: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def scrub(self) -> None:
        self.content = scrub(self.content)
        self.raw = scrub(self.raw)
        for tc in self.tool_calls:
            tc.arguments = scrub(tc.arguments)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Message":
        known = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in known}
        d["tool_calls"] = [ToolCall(**tc) for tc in d.get("tool_calls") or []]
        return cls(**d)


@dataclass
class Usage:
    input_tokens: int = 0  # uncached input
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens

    @property
    def context_tokens(self) -> int:
        """Total prompt size the model saw on this call."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


STOP_END = "end_turn"
STOP_TOOL = "tool_use"
STOP_MAX = "max_tokens"
STOP_REFUSAL = "refusal"
STOP_OTHER = "other"


@dataclass
class Response:
    message: Message
    usage: Usage
    stop_reason: str
