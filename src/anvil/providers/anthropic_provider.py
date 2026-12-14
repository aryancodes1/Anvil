"""Claude models through the official Anthropic SDK.

- Streams (large max_tokens would otherwise hit HTTP timeouts).
- Adaptive thinking + effort; thinking blocks are kept in `Message.raw` and
  replayed unchanged, as the API requires.
- Top-level automatic prompt caching: the growing conversation prefix is
  cached, so each agent step pays full price only for the new part.
- Server-side refusal fallbacks on models that support them.
"""
from __future__ import annotations

from typing import Any

from ..messages import (
    STOP_END, STOP_MAX, STOP_OTHER, STOP_REFUSAL, STOP_TOOL,
    Message, Response, ToolCall, Usage,
)
from .base import Provider, ToolSpec, get, to_plain

FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

_STOP_MAP = {
    "end_turn": STOP_END,
    "stop_sequence": STOP_END,
    "tool_use": STOP_TOOL,
    "max_tokens": STOP_MAX,
    "refusal": STOP_REFUSAL,
}


def to_anthropic_messages(messages: list[Message], provider_name: str = "anthropic") -> list[dict[str, Any]]:
    """Neutral messages -> Anthropic `messages` (alternating roles, tool results as user blocks)."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "user":
            role, blocks = "user", [{"type": "text", "text": m.content or "(empty)"}]
        elif m.role == "assistant":
            role = "assistant"
            if m.raw is not None and m.provider == provider_name:
                blocks = list(m.raw)
            else:
                blocks = [{"type": "text", "text": m.content}] if m.content else []
                blocks += [
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                    for tc in m.tool_calls
                ]
            if not blocks:
                blocks = [{"type": "text", "text": "(no content)"}]
        elif m.role == "tool":
            role = "user"
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": m.tool_call_id,
                "content": m.content or "(no output)",
            }
            if m.is_error:
                block["is_error"] = True
            blocks = [block]
        else:
            raise ValueError(f"unknown role {m.role!r}")
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})
    return out


def to_anthropic_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]


class AnthropicProvider(Provider):
    name = "anthropic"
    default_model = "claude-opus-5-5"
    env_key = "ANTHROPIC_API_KEY"

    def __init__(self, *args: Any, effort: str | None = "high", thinking: bool = True, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.effort = effort
        self.thinking = thinking

    def _make_client(self) -> Any:
        import anthropic

        return anthropic.Anthropic()  # resolves ANTHROPIC_API_KEY or an `ant auth login` profile

    def build_params(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": to_anthropic_messages(messages, self.name),
            "cache_control": {"type": "ephemeral"},
        }
        if tools:
            params["tools"] = to_anthropic_tools(tools)
        if self.thinking:
            params["thinking"] = {"type": "adaptive"}
        if self.effort:
            params["output_config"] = {"effort": self.effort}
        if self.model in FALLBACK_MODELS:
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"
        return params

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> Response:
        params = self.build_params(system, messages, tools)
        with self.client.beta.messages.stream(**params) as stream:
            for text in stream.text_stream:
                self._emit(text)
            final = stream.get_final_message()
        return self.parse(final)

    def parse(self, final: Any) -> Response:
        raw = [to_plain(b) for b in (get(final, "content") or [])]
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for b in raw:
            if b.get("type") == "text":
                text_parts.append(b.get("text", ""))
            elif b.get("type") == "tool_use":
                inp = b.get("input")
                if isinstance(inp, dict):
                    calls.append(ToolCall(id=b["id"], name=b["name"], arguments=inp))
                else:
                    calls.append(ToolCall(id=b["id"], name=b["name"], arguments={},
                                          parse_error=f"tool input was not an object: {inp!r}"))
        u = get(final, "usage")
        usage = Usage(
            input_tokens=get(u, "input_tokens", 0) or 0,
            output_tokens=get(u, "output_tokens", 0) or 0,
            cache_read_tokens=get(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=get(u, "cache_creation_input_tokens", 0) or 0,
        )
        msg = Message(role="assistant", content="".join(text_parts), tool_calls=calls, raw=raw, provider=self.name)
        stop = _STOP_MAP.get(get(final, "stop_reason") or "", STOP_OTHER)
        return Response(message=msg, usage=usage, stop_reason=stop)
