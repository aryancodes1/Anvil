"""OpenAI and Groq models through the official OpenAI SDK (Chat Completions).

Groq exposes an OpenAI-compatible endpoint, so it is the same class with a
different base URL, key and default model.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from ..messages import (
    STOP_END, STOP_MAX, STOP_OTHER, STOP_REFUSAL, STOP_TOOL,
    Message, Response, ToolCall, Usage,
)
from .base import Provider, ProviderError, ToolSpec, get

_STOP_MAP = {
    "stop": STOP_END,
    "tool_calls": STOP_TOOL,
    "function_call": STOP_TOOL,
    "length": STOP_MAX,
    "content_filter": STOP_REFUSAL,
}


def to_openai_messages(system: str, messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for m in messages:
        if m.role == "user":
            out.append({"role": "user", "content": m.content})
        elif m.role == "assistant":
            d: dict[str, Any] = {"role": "assistant", "content": m.content or None}
            if m.tool_calls:
                d["tool_calls"] = [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                    for tc in m.tool_calls
                ]
            if d["content"] is None and "tool_calls" not in d:
                d["content"] = "(no content)"
            out.append(d)
        elif m.role == "tool":
            content = m.content or "(no output)"
            if m.is_error:
                content = "ERROR: " + content
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": content})
        else:
            raise ValueError(f"unknown role {m.role!r}")
    return out


def to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
        for t in tools
    ]


MAX_RATE_LIMIT_WAITS = 6
MAX_BAD_GENERATIONS = 3


def is_bad_generation(e: Exception) -> bool:
    """Groq returns 400 tool_use_failed / failed_generation when a model writes an unparsable tool call."""
    if getattr(e, "status_code", None) != 400:
        return False
    text = str(e) + json.dumps(getattr(e, "body", None) or {}, default=str)
    low = text.lower()
    return any(k in low for k in ("tool_use_failed", "failed_generation", "parsing failed", "parse tool call"))


def retry_delay(headers: Any, attempt: int) -> float:
    """Seconds to wait after a 429, from retry-after or x-ratelimit-reset-* headers."""
    def get_h(name: str) -> str | None:
        try:
            return headers.get(name)
        except AttributeError:
            return None
    ra = get_h("retry-after")
    if ra:
        try:
            return min(float(ra), 120.0)
        except ValueError:
            pass
    for name in ("x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        val = get_h(name)
        if val:
            m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?(?:([\d.]+)ms)?", val.strip())
            if m and any(m.groups()):
                h, mi, sec, ms = m.groups()
                total = int(h or 0) * 3600 + int(mi or 0) * 60 + float(sec or 0) + float(ms or 0) / 1000
                if total <= 120:
                    return max(total, 0.5)
    return min(2.0 ** attempt, 60.0)


def parse_arguments(raw: str) -> tuple[dict[str, Any], str | None]:
    if not raw or not raw.strip():
        return {}, None
    try:
        val = json.loads(raw)
    except json.JSONDecodeError as e:
        return {}, f"invalid JSON arguments ({e}): {raw[:200]}"
    if not isinstance(val, dict):
        return {}, f"arguments must be a JSON object, got {type(val).__name__}"
    return val, None


class OpenAIProvider(Provider):
    name = "openai"
    default_model = "gpt-6-astra"
    env_key = "OPENAI_API_KEY"
    base_url: str | None = None

    def _make_client(self) -> Any:
        from openai import OpenAI

        key = os.environ.get(self.env_key)
        if not key:
            raise ProviderError(f"{self.env_key} is not set")
        return OpenAI(api_key=key, base_url=self.base_url, max_retries=1)

    def build_params(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(system, messages),
            "max_completion_tokens": self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            params["tools"] = to_openai_tools(tools)
        return params

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> Response:
        params = self.build_params(system, messages, tools)
        bad_generations = 0
        for attempt in range(MAX_RATE_LIMIT_WAITS + MAX_BAD_GENERATIONS + 1):
            try:
                stream = self.client.chat.completions.create(**params)
                return self.consume(stream)
            except Exception as e:
                if is_bad_generation(e) and bad_generations < MAX_BAD_GENERATIONS:
                    bad_generations += 1  # the model emitted a malformed tool call; sampling again usually works
                    self._notice(f"{self.name}: model produced a malformed tool call; retrying")
                    continue
                if getattr(e, "status_code", None) != 429 or attempt == MAX_RATE_LIMIT_WAITS:
                    raise
                headers = getattr(getattr(e, "response", None), "headers", {}) or {}
                wait = retry_delay(headers, attempt)
                remaining = headers.get("x-ratelimit-remaining-requests") if hasattr(headers, "get") else None
                note = f"{self.name} rate limit hit; waiting {wait:.0f}s and retrying"
                if remaining == "0":
                    note = f"{self.name} request quota used up ({headers.get('x-ratelimit-reset-requests', '?')} until reset)"
                    self._notice(note)
                    raise
                self._notice(note)
                self.sleep(wait)
        raise RuntimeError("unreachable")

    @staticmethod
    def sleep(seconds: float) -> None:
        time.sleep(seconds)

    def consume(self, stream: Any) -> Response:
        """Fold a chat-completions chunk stream into one Response."""
        text: list[str] = []
        slots: dict[int, dict[str, str]] = {}
        finish = None
        usage_obj = None
        for chunk in stream:
            if get(chunk, "usage"):
                usage_obj = get(chunk, "usage")
            choices = get(chunk, "choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = get(choice, "delta")
            piece = get(delta, "content")
            if piece:
                text.append(piece)
                self._emit(piece)
            for tc in get(delta, "tool_calls") or []:
                idx = get(tc, "index", 0) or 0
                slot = slots.setdefault(idx, {"id": "", "name": "", "args": ""})
                if get(tc, "id"):
                    slot["id"] = get(tc, "id")
                fn = get(tc, "function")
                if get(fn, "name"):
                    slot["name"] = get(fn, "name")
                if get(fn, "arguments"):
                    slot["args"] += get(fn, "arguments")
            if get(choice, "finish_reason"):
                finish = get(choice, "finish_reason")

        calls = []
        for idx in sorted(slots):
            s = slots[idx]
            args, err = parse_arguments(s["args"])
            calls.append(ToolCall(id=s["id"] or f"call_{idx}", name=s["name"], arguments=args, parse_error=err))

        prompt = get(usage_obj, "prompt_tokens", 0) or 0
        cached = get(get(usage_obj, "prompt_tokens_details"), "cached_tokens", 0) or 0
        usage = Usage(
            input_tokens=max(prompt - cached, 0),
            output_tokens=get(usage_obj, "completion_tokens", 0) or 0,
            cache_read_tokens=cached,
        )
        stop = _STOP_MAP.get(finish or "", STOP_OTHER)
        if calls and stop == STOP_END:
            stop = STOP_TOOL
        msg = Message(role="assistant", content="".join(text), tool_calls=calls, provider=self.name)
        return Response(message=msg, usage=usage, stop_reason=stop)


class GroqProvider(OpenAIProvider):
    name = "groq"
    default_model = "openai/gpt-oss-120b"
    env_key = "GROQ_API_KEY"
    base_url = "https://api.groq.com/openai/v1"
