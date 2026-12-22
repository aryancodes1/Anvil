import json

import pytest

from anvil.messages import STOP_END, STOP_MAX, STOP_TOOL, Message, ToolCall
from anvil.providers.base import ProviderError, ToolSpec
from anvil.providers.openai_provider import (
    GroqProvider, OpenAIProvider, parse_arguments, to_openai_messages, to_openai_tools,
)


def chunk(content=None, tool_calls=None, finish=None, usage=None):
    d = {"choices": [{"delta": {"content": content, "tool_calls": tool_calls}, "finish_reason": finish}]}
    if usage is not None:
        d = {"choices": [], "usage": usage}
    return d


class FakeCompletions:
    def __init__(self, chunks):
        self.chunks = chunks
        self.params = None

    def create(self, **params):
        self.params = params
        return iter(self.chunks)


class FakeClient:
    def __init__(self, chunks):
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(chunks)


def test_message_conversion():
    msgs = [
        Message("user", "hi"),
        Message("assistant", "", tool_calls=[ToolCall("c1", "bash", {"command": "ls"})]),
        Message("tool", "file.txt", tool_call_id="c1"),
        Message("tool", "bad", tool_call_id="c2", is_error=True),
    ]
    out = to_openai_messages("SYS", msgs)
    assert out[0] == {"role": "system", "content": "SYS"}
    assert out[2]["content"] is None
    assert out[2]["tool_calls"][0]["function"] == {"name": "bash", "arguments": json.dumps({"command": "ls"})}
    assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": "file.txt"}
    assert out[4]["content"].startswith("ERROR: ")


def test_empty_assistant_without_tools_gets_placeholder():
    out = to_openai_messages("s", [Message("user", "q"), Message("assistant", "")])
    assert out[2]["content"] == "(no content)"


def test_tools_shape():
    t = to_openai_tools([ToolSpec("grep", "search", {"type": "object"})])
    assert t == [{"type": "function", "function": {"name": "grep", "description": "search", "parameters": {"type": "object"}}}]


def test_parse_arguments():
    assert parse_arguments('{"a": 1}') == ({"a": 1}, None)
    assert parse_arguments("") == ({}, None)
    assert parse_arguments("{bad")[1].startswith("invalid JSON")
    assert "object" in parse_arguments("[1]")[1]


def test_stream_accumulates_text_tool_calls_and_usage():
    chunks = [
        chunk(content="Hel"),
        chunk(content="lo"),
        chunk(tool_calls=[{"index": 0, "id": "call_1", "function": {"name": "grep", "arguments": '{"pat'}}]),
        chunk(tool_calls=[{"index": 0, "function": {"arguments": 'tern": "x"}'}}]),
        chunk(tool_calls=[{"index": 1, "id": "call_2", "function": {"name": "glob", "arguments": '{"pattern": "*.py"}'}}]),
        chunk(finish="tool_calls"),
        chunk(usage={"prompt_tokens": 100, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 40}}),
    ]
    seen = []
    p = OpenAIProvider(client=FakeClient(chunks), on_text=seen.append)
    resp = p.complete("sys", [Message("user", "q")], [ToolSpec("grep", "d", {"type": "object"})])
    assert "".join(seen) == "Hello" and resp.message.content == "Hello"
    assert resp.message.tool_calls == [ToolCall("call_1", "grep", {"pattern": "x"}),
                                       ToolCall("call_2", "glob", {"pattern": "*.py"})]
    assert resp.stop_reason == STOP_TOOL
    assert (resp.usage.input_tokens, resp.usage.cache_read_tokens, resp.usage.output_tokens) == (60, 40, 7)
    params = p.client.chat.completions.params
    assert params["stream"] is True and params["max_completion_tokens"] == p.max_tokens
    assert params["tools"][0]["function"]["name"] == "grep"


def test_finish_reasons():
    assert OpenAIProvider(client=FakeClient([chunk("x", finish="stop")])).complete("s", [], []).stop_reason == STOP_END
    assert OpenAIProvider(client=FakeClient([chunk("x", finish="length")])).complete("s", [], []).stop_reason == STOP_MAX


def test_bad_tool_json_sets_parse_error():
    chunks = [chunk(tool_calls=[{"index": 0, "id": "c", "function": {"name": "bash", "arguments": "{oops"}}]),
              chunk(finish="tool_calls")]
    resp = OpenAIProvider(client=FakeClient(chunks)).complete("s", [], [])
    assert resp.message.tool_calls[0].parse_error


def test_groq_defaults():
    g = GroqProvider(client=object())
    assert g.base_url == "https://api.groq.com/openai/v1"
    assert g.env_key == "GROQ_API_KEY" and g.model == "openai/gpt-oss-120b"


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ProviderError):
        GroqProvider().client


from anvil.providers.openai_provider import retry_delay


def test_retry_delay_parsing():
    assert retry_delay({"retry-after": "7"}, 0) == 7.0
    assert retry_delay({"retry-after": "900"}, 0) == 900.0
    assert retry_delay({"x-ratelimit-reset-tokens": "57.375s"}, 0) == 57.375
    assert retry_delay({"x-ratelimit-reset-tokens": "1m2s"}, 0) == 62.0
    assert retry_delay({"x-ratelimit-reset-tokens": "250ms"}, 0) == 0.5
    assert retry_delay({"x-ratelimit-reset-requests": "6h57m36s"}, 3) == 25056.0
    # requests left: the token window is what to wait for, not the daily request window
    assert retry_delay({"x-ratelimit-reset-requests": "6h", "x-ratelimit-remaining-requests": "40",
                        "x-ratelimit-reset-tokens": "12s"}, 0) == 12.0
    assert retry_delay({"x-ratelimit-reset-requests": "6h", "x-ratelimit-remaining-requests": "0",
                        "x-ratelimit-reset-tokens": "12s"}, 0) == 21600.0
    assert retry_delay({}, 2) == 4.0


class RateLimited(Exception):
    status_code = 429

    def __init__(self, headers):
        super().__init__("429")
        self.response = type("R", (), {"headers": headers})()


class FlakyCompletions:
    def __init__(self, failures, headers):
        self.failures, self.headers, self.calls = failures, headers, 0

    def create(self, **params):
        self.calls += 1
        if self.calls <= self.failures:
            raise RateLimited(self.headers)
        return iter([chunk("ok", finish="stop")])


def flaky_provider(failures, headers):
    client = FakeClient([])
    client.chat.completions = FlakyCompletions(failures, headers)
    p = OpenAIProvider(client=client)
    p.sleeps = []
    p.sleep = p.sleeps.append
    p.notices = []
    p.on_notice = p.notices.append
    return p


def test_rate_limit_waits_with_notice_then_succeeds():
    p = flaky_provider(2, {"retry-after": "3"})
    assert p.complete("s", [], []).message.content == "ok"
    assert p.sleeps == [3.0, 3.0] and "rate limit" in p.notices[0]


def test_keeps_waiting_through_many_rate_limits_then_continues():
    p = flaky_provider(12, {"x-ratelimit-reset-tokens": "20s"})
    assert p.complete("s", [], []).message.content == "ok"
    assert p.sleeps == [20.0] * 12 and len(p.notices) == 12 and "continuing" in p.notices[0]


def test_rate_limit_without_headers_backs_off():
    p = flaky_provider(3, {})
    assert p.complete("s", [], []).message.content == "ok"
    assert p.sleeps == [1.0, 2.0, 4.0]


def test_long_quota_reset_is_reported_not_waited_out():
    p = flaky_provider(1, {"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "6h"})
    with pytest.raises(ProviderError, match="resets in 6.0 h"):
        p.complete("s", [], [])
    assert "switch model" in p.notices[0] and p.sleeps == []


def test_total_wait_is_capped():
    p = flaky_provider(100, {"retry-after": "500"})
    with pytest.raises(ProviderError, match="rate limit"):
        p.complete("s", [], [])
    assert sum(p.sleeps) <= 1800


def test_server_errors_are_retried_with_backoff():
    class Overloaded(Exception):
        status_code = 503

    calls = []

    def create(**kw):
        calls.append(1)
        if len(calls) <= 2:
            raise Overloaded("over capacity")
        return iter([chunk("ok", finish="stop")])

    p = flaky_provider(0, {})
    p.client.chat.completions.create = create
    assert p.complete("s", [], []).message.content == "ok"
    assert p.sleeps == [2.0, 4.0] and "503" in p.notices[0]


def test_groq_spaces_calls_at_least_half_a_second(monkeypatch):
    monkeypatch.delenv("ANVIL_GROQ_MIN_INTERVAL", raising=False)
    now = [100.0]
    client = FakeClient([[chunk("a", finish="stop")], [chunk("b", finish="stop")], [chunk("c", finish="stop")]])
    p = GroqProvider(client=client)
    assert p.min_interval == 0.5
    p.clock = lambda: now[0]
    p.sleeps = []

    def sleep(s):
        p.sleeps.append(s)
        now[0] += s

    p.sleep = sleep
    p.complete("s", [], [])
    now[0] += 0.2  # the next call comes 0.2 s later: wait the remaining 0.3 s
    p.complete("s", [], [])
    now[0] += 2.0  # plenty of time has passed: no wait
    p.complete("s", [], [])
    assert p.sleeps == [pytest.approx(0.3)]
    monkeypatch.setenv("ANVIL_GROQ_MIN_INTERVAL", "1.5")
    assert GroqProvider(client=client).min_interval == 1.5
    assert OpenAIProvider(client=client).min_interval == 0.0


def test_other_errors_are_not_retried():
    class Boom(Exception):
        status_code = 401

    class Down(Exception):
        status_code = 500

    client = FakeClient([])
    client.chat.completions.create = lambda **kw: (_ for _ in ()).throw(Boom())
    with pytest.raises(Boom):
        OpenAIProvider(client=client).complete("s", [], [])
    client.chat.completions.create = lambda **kw: (_ for _ in ()).throw(Down())
    p = OpenAIProvider(client=client)
    p.sleep = lambda s: None
    with pytest.raises(Down):  # 5xx: retried a few times, then raised
        p.complete("s", [], [])


def test_malformed_tool_call_is_resampled():
    class BadGen(Exception):
        status_code = 400
        body = {"error": {"code": "tool_use_failed", "failed_generation": "..."}}

    calls = {"n": 0}

    def create(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise BadGen("Parsing failed")
        return iter([chunk("fine", finish="stop")])

    client = FakeClient([])
    client.chat.completions.create = create
    p = OpenAIProvider(client=client)
    notes = []
    p.on_notice = notes.append
    assert p.complete("s", [], []).message.content == "fine" and "malformed" in notes[0]


def test_bad_request_that_is_not_a_bad_generation_raises():
    class Bad(Exception):
        status_code = 400

    client = FakeClient([])
    client.chat.completions.create = lambda **kw: (_ for _ in ()).throw(Bad("context too long"))
    with pytest.raises(Bad):
        OpenAIProvider(client=client).complete("s", [], [])


def test_bad_generation_variants():
    from anvil.providers.openai_provider import is_bad_generation

    class E(Exception):
        status_code = 400
    assert is_bad_generation(E("Failed to parse tool call arguments as JSON"))
    assert is_bad_generation(E("Parsing failed. The model generated output that could not be parsed."))
    assert not is_bad_generation(E("context_length_exceeded"))


# ---- BUGS.md #4, #5, #6, #22, #24, #25 ----

def test_streamed_bad_generation_without_status_is_resampled():
    from anvil.providers.openai_provider import is_bad_generation

    class StreamErr(Exception):  # openai.APIError raised mid-stream: no status_code
        body = {"code": "tool_use_failed"}
    assert is_bad_generation(StreamErr("Failed to parse tool call arguments as JSON"))
    calls = {"n": 0}

    def create(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise StreamErr("Failed to parse tool call arguments as JSON")
        return iter([chunk("fine", finish="stop")])

    client = FakeClient([])
    client.chat.completions.create = create
    assert OpenAIProvider(client=client).complete("s", [], []).message.content == "fine"

    class Unauthorized(Exception):
        status_code = 401
    assert not is_bad_generation(Unauthorized("tool_use_failed"))


def test_max_tokens_over_model_limit_is_lowered_and_retried():
    class Bad(Exception):
        status_code = 400
    seen = []

    def create(**kw):
        seen.append(kw["max_completion_tokens"])
        if kw["max_completion_tokens"] > 16384:
            raise Bad("Error code: 400 - max_completion_tokens must be less than or equal to `16384`, "
                      "the maximum value for max_completion_tokens is less than the context_window for this model")
        return iter([chunk("hi", finish="stop")])

    client = FakeClient([])
    client.chat.completions.create = create
    p = GroqProvider(client=client, model="qwen/qwen3.8-27b")
    p.sleep = lambda s: None
    assert p.complete("s", [], []).message.content == "hi"
    assert seen == [32000, 16384]
    p2 = GroqProvider(client=client, model="qwen/qwen3.8-27b")  # learned: the next instance asks for 16384 at once
    p2.sleep = lambda s: None
    p2.complete("s", [], [])
    assert seen[-1] == 16384 and len(seen) == 3


def test_request_too_large_raises_context_too_large():
    from anvil.providers.base import ContextTooLarge

    class TooBig(Exception):
        status_code = 413
    client = FakeClient([])
    client.chat.completions.create = lambda **kw: (_ for _ in ()).throw(TooBig(
        "Error code: 413 - Request too large for model `openai/gpt-oss-120b` on tokens per minute (TPM): "
        "Limit 8000, Requested 40211, please reduce your message size and try again."))
    with pytest.raises(ContextTooLarge) as info:
        OpenAIProvider(client=client).complete("s", [], [])
    assert info.value.limit == 8000 and "8000" in str(info.value)


def test_groq_spacing_survives_a_model_switch():
    now = [100.0]
    client = FakeClient([[chunk("a", finish="stop")], [chunk("b", finish="stop")]])
    sleeps = []

    def mk(model):
        p = GroqProvider(client=client, model=model)
        p.clock = lambda: now[0]
        p.sleep = lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s))
        return p
    mk("openai/gpt-oss-120b").complete("s", [], [])
    now[0] += 0.1
    mk("openai/gpt-oss-20b").complete("s", [], [])  # a new instance after /model still waits
    assert sleeps == [pytest.approx(0.4)]


def test_retry_after_mid_stream_failure_says_text_is_discarded():
    class Down(Exception):
        status_code = 503

    def failing_stream():
        yield chunk("partial ")
        raise Down("server dropped")
    streams = [failing_stream(), iter([chunk("full answer", finish="stop")])]
    client = FakeClient([])
    client.chat.completions.create = lambda **kw: streams.pop(0)
    p = OpenAIProvider(client=client)
    p.sleep = lambda s: None
    notes = []
    p.on_notice = notes.append
    assert p.complete("s", [], []).message.content == "full answer"
    assert "discarded" in notes[0]


def test_retry_after_http_date():
    from email.utils import formatdate
    import time as _t
    d = retry_delay({"retry-after": formatdate(_t.time() + 30, usegmt=True)}, 0)
    assert 25 <= d <= 31


def test_gemini_sends_thought_signatures_back():
    from anvil.messages import Message, ToolCall
    from anvil.providers.openai_provider import GeminiProvider
    p = GeminiProvider()
    sig = {"google": {"thought_signature": "abc"}}
    msgs = [Message("user", "x"),
            Message("assistant", "", tool_calls=[ToolCall("1", "read_file", {"path": "a"}, extra=sig)]),
            Message("tool", "ok", tool_call_id="1"),
            Message("assistant", "", tool_calls=[ToolCall("2", "read_file", {"path": "b"})]),  # e.g. from another model
            Message("tool", "ok", tool_call_id="2")]
    sent = p.build_params("s", msgs, [])["messages"]
    assert sent[2]["tool_calls"][0]["extra_content"] == sig
    assert sent[4]["tool_calls"][0]["extra_content"] == GeminiProvider.SKIP_SIGNATURE
    assert p.model == "gemini-3.1-flash-lite"


def test_streamed_extra_content_is_kept():
    from anvil.providers.openai_provider import GeminiProvider
    sig = {"google": {"thought_signature": "abc"}}
    chunk = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "read_file", "arguments": "{}"},
                                                     "extra_content": sig}]}, "finish_reason": "tool_calls"}]}
    r = GeminiProvider().consume([chunk])
    assert r.message.tool_calls[0].extra == sig


@pytest.mark.parametrize("text,limit", [
    ("This model's maximum context length is 131072 tokens. However, you requested 140000 tokens", 131072),
    ("Error code: 400 - {'code': 'context_length_exceeded'}", None),
    ("The input token count (1200000) exceeds the maximum number of tokens allowed (1048576)", 1048576),
])
def test_context_overflow_is_recognised(text, limit):
    # BUGS.md #41
    from anvil.providers.base import context_overflow

    class E(Exception):
        status_code = 400

    assert context_overflow(E(text)).limit == limit
    assert context_overflow(E("invalid tool schema")) is None
