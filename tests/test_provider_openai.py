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
