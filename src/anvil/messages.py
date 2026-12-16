"""Provider-neutral conversation types.

Every provider converts to and from these, so the agent loop, session store
and context manager never see a vendor format.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Message":
        d = dict(d)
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
