import pytest

from types import SimpleNamespace

from anvil.messages import STOP_END, STOP_REFUSAL, STOP_TOOL, Message, ToolCall
from anvil.providers.anthropic_provider import (
    FALLBACK_BETA, AnthropicProvider, to_anthropic_messages, to_anthropic_tools,
)
from anvil.providers.base import ToolSpec


class FakeStream:
    def __init__(self, texts, final):
        self.text_stream = iter(texts)
        self._final = final

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self._final


class FakeClient:
    def __init__(self, final, texts=()):
        self.calls = []
        outer = self

        class Messages:
            def stream(self, **params):
                outer.calls.append(params)
                return FakeStream(list(texts), final)

        self.beta = SimpleNamespace(messages=Messages())


def final(content, stop="end_turn", usage=None):
    return {"content": content, "stop_reason": stop,
            "usage": usage or {"input_tokens": 100, "output_tokens": 20,
                               "cache_read_input_tokens": 50, "cache_creation_input_tokens": 5}}


def test_tool_results_become_user_blocks_and_roles_merge():
    msgs = [
        Message("user", "fix it"),
        Message("assistant", "looking", tool_calls=[ToolCall("t1", "read_file", {"path": "a"}),
                                                     ToolCall("t2", "grep", {"pattern": "x"})]),
        Message("tool", "content a", tool_call_id="t1"),
        Message("tool", "boom", tool_call_id="t2", is_error=True),
        Message("user", "also this"),
    ]
    out = to_anthropic_messages(msgs)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert out[1]["content"][1] == {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a"}}
    results = out[2]["content"]
    assert results[0]["type"] == "tool_result" and results[0]["tool_use_id"] == "t1"
    assert results[1]["is_error"] is True
    assert results[2] == {"type": "text", "text": "also this"}


def test_raw_blocks_replayed_unchanged_only_for_same_provider():
    raw = [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": "ok"}]
    m = Message("assistant", "ok", raw=raw, provider="anthropic")
    assert to_anthropic_messages([Message("user", "q"), m])[1]["content"] == raw
    other = Message("assistant", "ok", raw=["x"], provider="openai")
    assert to_anthropic_messages([Message("user", "q"), other])[1]["content"] == [{"type": "text", "text": "ok"}]


def test_empty_assistant_gets_placeholder():
    out = to_anthropic_messages([Message("user", "q"), Message("assistant", "")])
    assert out[1]["content"] == [{"type": "text", "text": "(no content)"}]


def test_build_params_caching_thinking_effort_fallbacks():
    p = AnthropicProvider(client=object(), effort="xhigh")
    params = p.build_params("sys", [Message("user", "hi")], [ToolSpec("bash", "run", {"type": "object"})])
    assert params["model"] == "claude-opus-5-5"
    assert params["cache_control"] == {"type": "ephemeral"}
    assert params["thinking"] == {"type": "adaptive"}
    assert params["output_config"] == {"effort": "xhigh"}
    assert params["betas"] == [FALLBACK_BETA] and params["fallbacks"] == "default"
    assert params["tools"] == [{"name": "bash", "description": "run", "input_schema": {"type": "object"}}]
    assert "temperature" not in params


def test_no_fallbacks_for_models_without_support():
    p = AnthropicProvider(model="claude-haiku-5-5", client=object())
    params = p.build_params("s", [Message("user", "hi")], [])
    assert "fallbacks" not in params and "betas" not in params and "tools" not in params


def test_complete_streams_text_and_parses_tool_calls():
    content = [{"type": "thinking", "thinking": "", "signature": "s"},
               {"type": "text", "text": "Let me look."},
               {"type": "tool_use", "id": "tu1", "name": "grep", "input": {"pattern": "foo"}}]
    client = FakeClient(final(content, "tool_use"), texts=["Let ", "me look."])
    seen = []
    p = AnthropicProvider(client=client, on_text=seen.append)
    resp = p.complete("sys", [Message("user", "hi")], [])
    assert seen == ["Let ", "me look."]
    assert resp.stop_reason == STOP_TOOL
    assert resp.message.content == "Let me look."
    assert resp.message.tool_calls == [ToolCall("tu1", "grep", {"pattern": "foo"})]
    assert resp.message.raw == content and resp.message.provider == "anthropic"
    assert (resp.usage.input_tokens, resp.usage.cache_read_tokens, resp.usage.cache_write_tokens) == (100, 50, 5)
    assert client.calls[0]["system"] == "sys"


def test_refusal_and_end_turn_mapping():
    p = AnthropicProvider(client=FakeClient(final([], "refusal")))
    assert p.complete("s", [Message("user", "x")], []).stop_reason == STOP_REFUSAL
    p = AnthropicProvider(client=FakeClient(final([{"type": "text", "text": "hi"}])))
    assert p.complete("s", [Message("user", "x")], []).stop_reason == STOP_END


def test_non_object_tool_input_is_flagged():
    content = [{"type": "tool_use", "id": "a", "name": "bash", "input": "oops"}]
    resp = AnthropicProvider(client=FakeClient(final(content, "tool_use"))).complete("s", [Message("user", "x")], [])
    assert resp.message.tool_calls[0].parse_error


def test_sdk_objects_are_converted_with_model_dump():
    class Block:
        def model_dump(self, **kw):
            return {"type": "text", "text": "from sdk"}

    resp = AnthropicProvider(client=FakeClient(final([Block()]))).complete("s", [Message("user", "x")], [])
    assert resp.message.content == "from sdk"


def test_tools_schema_shape():
    assert to_anthropic_tools([ToolSpec("a", "b", {"type": "object"})])[0]["input_schema"] == {"type": "object"}


def test_foreign_call_ids_become_valid_and_unique():
    # BUGS.md #40: after a switch from another model, the API rejected repeated or oddly spelled ids
    turn = [Message("assistant", "", tool_calls=[ToolCall("call_0", "glob", {}), ToolCall("functions.grep:0", "grep", {})]),
            Message("tool", "a", tool_call_id="call_0"), Message("tool", "b", tool_call_id="functions.grep:0")]
    out = to_anthropic_messages([Message("user", "x"), *turn, *turn])
    uses = [b["id"] for m in out for b in m["content"] if b["type"] == "tool_use"]
    results = [b["tool_use_id"] for m in out for b in m["content"] if b["type"] == "tool_result"]
    assert uses == results == ["call_0", "functions_grep_0", "call_0_2", "functions_grep_0_2"]


def test_prompt_too_long_is_reported_as_context_too_large():
    # BUGS.md #41
    from anvil.providers.base import ContextTooLarge

    class E(Exception):
        status_code = 400

    class Client:
        class beta:
            class messages:
                @staticmethod
                def stream(**kw):
                    raise E("prompt is too long: 210000 tokens > 200000 maximum")

    with pytest.raises(ContextTooLarge) as e:
        AnthropicProvider(client=Client()).complete("s", [Message("user", "x")], [])
    assert e.value.limit == 200000
