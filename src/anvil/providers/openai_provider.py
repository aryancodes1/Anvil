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


MAX_BAD_GENERATIONS = 3
MAX_SERVER_ERRORS = 3  # 5xx or connection drops: retried with backoff
MAX_SINGLE_WAIT = 600.0  # a limit that resets later than this (e.g. a daily quota) is reported, not waited out
MAX_TOTAL_WAIT = 1800.0  # never stall one call for more than 30 minutes in all


def env_float(name: str, default: float) -> float:
    try:
        return max(float(os.environ.get(name, default)), 0.0)
    except ValueError:
        return default


def format_wait(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def is_transient(e: Exception) -> bool:
    status = getattr(e, "status_code", None)
    if status is not None:
        return status >= 500
    return type(e).__name__ in ("APIConnectionError", "APITimeoutError", "ConnectionError", "TimeoutError")


def is_bad_generation(e: Exception) -> bool:
    """Groq returns 400 tool_use_failed / failed_generation when a model writes an unparsable tool call."""
    if getattr(e, "status_code", None) != 400:
        return False
    text = str(e) + json.dumps(getattr(e, "body", None) or {}, default=str)
    low = text.lower()
    return any(k in low for k in ("tool_use_failed", "failed_generation", "parsing failed", "parse tool call"))


def retry_delay(headers: Any, attempt: int) -> float:
    """Seconds to wait after a 429, from retry-after or x-ratelimit-reset-* headers (else exponential backoff)."""
    def get_h(name: str) -> str | None:
        try:
            return headers.get(name)
        except AttributeError:
            return None
    ra = get_h("retry-after")
    if ra:
        try:
            return max(float(ra), 0.5)
        except ValueError:
            pass
    # the request limit binds only when it is used up; otherwise the (short) token reset is the one that matters
    names = ["x-ratelimit-reset-tokens"]
    if get_h("x-ratelimit-remaining-requests") == "0" or not get_h("x-ratelimit-reset-tokens"):
        names.insert(0, "x-ratelimit-reset-requests")
    for name in names:
        val = get_h(name)
        if val:
            m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?(?:([\d.]+)ms)?", val.strip())
            if m and any(m.groups()):
                h, mi, sec, ms = m.groups()
                total = int(h or 0) * 3600 + int(mi or 0) * 60 + float(sec or 0) + float(ms or 0) / 1000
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
    min_interval = 0.0  # seconds between the start of consecutive API calls
    _last_call = 0.0

    def _make_client(self) -> Any:
        from openai import OpenAI

        key = os.environ.get(self.env_key)
        if not key:
            raise ProviderError(f"{self.env_key} is not set")
        return OpenAI(api_key=key, base_url=self.base_url, max_retries=0)  # retries are ours: paced and visible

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
        bad_generations = server_errors = attempt = 0
        waited = 0.0
        while True:
            self._pace()
            try:
                stream = self.client.chat.completions.create(**params)
                return self.consume(stream)
            except Exception as e:
                if is_bad_generation(e) and bad_generations < MAX_BAD_GENERATIONS:
                    bad_generations += 1  # the model emitted a malformed tool call; sampling again usually works
                    self._notice(f"{self.name}: model produced a malformed tool call; retrying")
                    continue
                if is_transient(e) and server_errors < MAX_SERVER_ERRORS:
                    server_errors += 1
                    wait = min(2.0 ** server_errors, 30.0)
                    self._notice(f"{self.name}: {getattr(e, 'status_code', None) or 'connection'} error; retrying in {wait:.0f}s")
                    self.sleep(wait)
                    continue
                if getattr(e, "status_code", None) != 429:
                    raise
                headers = getattr(getattr(e, "response", None), "headers", {}) or {}
                wait = retry_delay(headers, attempt)
                attempt += 1
                if wait > MAX_SINGLE_WAIT or waited + wait > MAX_TOTAL_WAIT:
                    msg = (f"{self.name} rate limit: the quota resets in {format_wait(wait)}; "
                           "switch model (e.g. another Groq model or ollama) with /model or the model box")
                    self._notice(msg)
                    raise ProviderError(msg) from e
                self._notice(f"{self.name} rate limit reached; waiting {format_wait(wait)}, then continuing")
                self.sleep(wait)
                waited += wait

    def _pace(self) -> None:
        """Keep at least `min_interval` seconds between the starts of consecutive calls."""
        if self.min_interval > 0:
            gap = self._last_call + self.min_interval - self.clock()
            if gap > 0:
                self.sleep(gap)
        self._last_call = self.clock()

    @staticmethod
    def clock() -> float:
        return time.monotonic()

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

    def __init__(self, *args: Any, **kw: Any) -> None:
        super().__init__(*args, **kw)
        # Groq's free tier allows few tokens per minute: space calls out (config "groq_min_interval")
        self.min_interval = env_float("ANVIL_GROQ_MIN_INTERVAL", 0.5)
