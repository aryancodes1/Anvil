"""Ollama provider: native /api/chat, tools, text-tool fallback. No real Ollama is contacted."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from anvil.messages import STOP_END, STOP_MAX, STOP_TOOL, Message, ToolCall
from anvil.providers import ProviderError, make_provider
from anvil.providers.base import ToolSpec
from anvil.providers.ollama_provider import (
    OllamaClient, OllamaHTTPError, OllamaProvider, list_models, ollama_host,
    parse_text_tool_calls, to_ollama_messages,
)

TOOLS = [ToolSpec("read_file", "Read a file", {"type": "object", "properties": {"path": {"type": "string"}}})]


class FakeClient:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.bodies = []

    def chat(self, body):
        self.bodies.append(json.loads(json.dumps(body)))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        yield from r


def chunks(text="", tool_calls=None, done_reason="stop"):
    out = [{"message": {"role": "assistant", "content": c}, "done": False} for c in text.split("|") if c]
    if tool_calls:
        out.append({"message": {"role": "assistant", "content": "", "tool_calls": tool_calls}, "done": False})
    out.append({"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": done_reason,
                "prompt_eval_count": 120, "eval_count": 7})
    return out


def test_streams_text_and_sets_context_size():
    seen = []
    p = OllamaProvider(model="qwen3:8b", client=FakeClient(chunks("Hel|lo")), on_text=seen.append, num_ctx=16384)
    r = p.complete("sys", [Message(role="user", content="hi")], TOOLS)
    assert r.message.content == "Hello" and seen == ["Hel", "lo"]
    assert r.stop_reason == STOP_END and r.usage.input_tokens == 120 and r.usage.output_tokens == 7
    body = p.client.bodies[0]
    assert body["options"]["num_ctx"] == 16384 and body["model"] == "qwen3:8b"
    assert body["tools"][0]["function"]["name"] == "read_file"
    assert body["messages"][0]["content"].startswith("sys\n\nTool calls:")  # the short reminder for small models


def test_native_tool_calls_and_length_stop():
    tc = [{"function": {"name": "read_file", "arguments": {"path": "a.py"}}},
          {"function": {"name": "read_file", "arguments": "{bad"}}]
    p = OllamaProvider(client=FakeClient(chunks(tool_calls=tc), chunks("cut", done_reason="length")))
    r = p.complete("s", [Message(role="user", content="x")], TOOLS)
    assert r.stop_reason == STOP_TOOL
    assert r.message.tool_calls[0].arguments == {"path": "a.py"} and r.message.tool_calls[0].parse_error is None
    assert r.message.tool_calls[1].parse_error
    assert p.complete("s", [Message(role="user", content="x")], TOOLS).stop_reason == STOP_MAX


def test_history_replays_tool_calls_and_results():
    msgs = [Message(role="user", content="go"),
            Message(role="assistant", content="", tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a"})]),
            Message(role="tool", content="data", tool_call_id="c1", is_error=True)]
    native = to_ollama_messages("s", msgs, text_tools=False)
    assert native[2]["tool_calls"] == [{"function": {"name": "read_file", "arguments": {"path": "a"}}}]
    assert native[3] == {"role": "tool", "content": "ERROR: data", "tool_name": "read_file"}
    text = to_ollama_messages("s", msgs, text_tools=True)
    assert "<tool_call>" in text[2]["content"] and "tools" not in text[2]
    assert text[3]["role"] == "user" and '<tool_result name="read_file">' in text[3]["content"]


def test_falls_back_to_text_tools_when_model_has_none():
    notices = []
    reply = chunks('Let me look.|\n<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>')
    p = OllamaProvider(model="gemma3", client=FakeClient(OllamaHTTPError(400, "gemma3 does not support tools"), reply))
    p.on_notice = notices.append
    r = p.complete("sys", [Message(role="user", content="x")], TOOLS)
    assert p.text_tools and notices and "text tool calls" in notices[0]
    assert r.stop_reason == STOP_TOOL and r.message.tool_calls[0].name == "read_file"
    assert r.message.tool_calls[0].arguments == {"path": "a.py"} and r.message.content == "Let me look."
    retry = p.client.bodies[1]
    assert "tools" not in retry and "<tool_call>" in retry["messages"][0]["content"]


def test_parse_text_tool_calls_variants():
    names = {"read_file"}
    _, calls = parse_text_tool_calls('```json\n{"name": "read_file", "arguments": {"path": "x"}}\n```', names)
    assert calls[0].arguments == {"path": "x"}
    text, calls = parse_text_tool_calls('Example:\n```json\n{"a": 1}\n```', names)
    assert calls == [] and '{"a": 1}' in text
    _, calls = parse_text_tool_calls("<tool_call>{oops}</tool_call>", names)
    assert calls[0].parse_error
    _, calls = parse_text_tool_calls('<tool_call>{"tool": "read_file", "parameters": "{\\"path\\": \\"y\\"}"}</tool_call>', names)
    assert calls[0].name == "read_file" and calls[0].arguments == {"path": "y"}


def test_missing_model_and_other_errors():
    p = OllamaProvider(model="nope", client=FakeClient(OllamaHTTPError(404, 'model "nope" not found, try pulling it first')))
    with pytest.raises(ProviderError, match="ollama pull nope"):
        p.complete("s", [Message(role="user", content="x")], TOOLS)
    p = OllamaProvider(client=FakeClient(OllamaHTTPError(500, "boom")))
    with pytest.raises(OllamaHTTPError):
        p.complete("s", [Message(role="user", content="x")], [])


def test_host_from_env():
    assert ollama_host({}) == "http://127.0.0.1:11434"
    assert ollama_host({"OLLAMA_HOST": "0.0.0.0:11434"}) == "http://127.0.0.1:11434"
    assert ollama_host({"OLLAMA_HOST": "https://box:1/"}) == "https://box:1"
    assert make_provider("ollama:llama3.2", client=object()).label == "ollama:llama3.2"


@pytest.fixture
def fake_ollama():
    """A local HTTP server that speaks enough of Ollama's API."""
    requests = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({"models": [{"name": "qwen2.5-coder:7b"}, {"name": "llama3.2:3b"}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(req)
            if req["model"] == "missing":
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b'{"error":"model \\"missing\\" not found, try pulling it first"}')
                return
            self.send_response(200)
            self.end_headers()
            for c in chunks("ok|!"):
                self.wfile.write((json.dumps(c) + "\n").encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", requests
    srv.shutdown()


def test_real_http_round_trip(fake_ollama):
    host, requests = fake_ollama
    client = OllamaClient(host)
    assert list_models(client) == ["qwen2.5-coder:7b", "llama3.2:3b"]
    p = OllamaProvider(model="qwen3:8b", client=client)
    assert p.complete("s", [Message(role="user", content="hi")], TOOLS).message.content == "ok!"
    assert requests[0]["stream"] is True and requests[0]["tools"]
    with pytest.raises(ProviderError, match="ollama pull missing"):
        OllamaProvider(model="missing", client=client).complete("s", [Message(role="user", content="hi")], [])


def test_not_running_gives_a_clear_error():
    client = OllamaClient("http://127.0.0.1:9")
    assert list_models(client) == []
    with pytest.raises(ProviderError, match="ollama serve"):
        OllamaProvider(client=client).complete("s", [Message(role="user", content="hi")], [])


def test_pull_progress_sums_layers():
    from anvil.providers.ollama_provider import PullProgress
    p = PullProgress("qwen3:8b")
    assert p.to_dict()["percent"] == 0.0 and not p.to_dict()["done"]
    p.update({"status": "pulling manifest"})
    p.update({"status": "pulling a", "digest": "a", "total": 800, "completed": 400})
    p.update({"status": "pulling b", "digest": "b", "total": 200, "completed": 100})
    d = p.to_dict()
    assert (d["completed"], d["total"], d["percent"]) == (500, 1000, 50.0)
    p.update({"status": "success"})
    d = p.to_dict()
    assert d["done"] and d["percent"] == 100.0 and d["completed"] == 1000


def test_bare_json_call_in_text_is_run_and_not_shown():
    # qwen2.5-coder writes the call as plain JSON in its reply instead of the tool-call channel
    seen = []
    p = OllamaProvider(client=FakeClient(chunks('{"name": "read_file", |"arguments": {"path": "main.py"}}')), on_text=seen.append)
    r = p.complete("s", [Message(role="user", content="x")], TOOLS)
    assert r.stop_reason == STOP_TOOL and r.message.tool_calls[0].name == "read_file"
    assert r.message.tool_calls[0].arguments == {"path": "main.py"} and r.message.content == ""
    assert "".join(seen) == ""  # the raw JSON never reaches the chat


def test_fenced_and_text_calls_in_native_mode_and_plain_json_kept():
    from anvil.providers.ollama_provider import parse_text_tool_calls
    text, calls = parse_text_tool_calls('Reading it.\n```json\n{"name": "read_file", "arguments": {"path": "a"}}\n```', {"read_file"})
    assert [c.name for c in calls] == ["read_file"] and text == "Reading it."
    text, calls = parse_text_tool_calls('Config: {"name": "app", "debug": true} done', {"read_file"})
    assert calls == [] and "debug" in text
    text, calls = parse_text_tool_calls('{"name": "verify"} then {"name": "read_file", "arguments": "{\\"path\\": \\"b\\"}"}', {"read_file", "verify"})
    assert [(c.name, c.arguments) for c in calls] == [("verify", {}), ("read_file", {"path": "b"})]


def test_text_that_only_starts_like_json_is_still_streamed():
    seen = []
    p = OllamaProvider(client=FakeClient(chunks('{"a": 1}| is the config')), on_text=seen.append)
    r = p.complete("s", [Message(role="user", content="x")], TOOLS)
    assert r.message.tool_calls == [] and "".join(seen) == '{"a": 1} is the config'


def test_coder_models_use_text_tool_calls_with_override():
    from anvil.providers.ollama_provider import prefers_text_tools
    assert prefers_text_tools("qwen2.5-coder:7b", env={}) and not prefers_text_tools("qwen3:8b", env={})
    assert not prefers_text_tools("qwen2.5-coder:7b", env={"OLLAMA_TEXT_TOOLS": "0"})
    assert prefers_text_tools("gpt-oss:20b", env={"OLLAMA_TEXT_TOOLS": "1"})
    p = OllamaProvider(model="qwen2.5-coder:7b", client=FakeClient(chunks("x")))
    body = p.build_body("s", [Message(role="user", content="x")], TOOLS)
    assert "tools" not in body and "<tool_call>" in body["messages"][0]["content"]


def test_arguments_only_block_names_its_tool():
    from anvil.providers.base import ToolSpec
    from anvil.providers.ollama_provider import infer_tool, parse_text_tool_calls
    tools = [ToolSpec("grep", "", {"properties": {"pattern": {}, "path": {}}, "required": ["pattern"]}),
             ToolSpec("read_file", "", {"properties": {"path": {}, "offset": {}}, "required": ["path"]})]
    assert infer_tool({"pattern": "def add", "path": "x.py"}, tools) == "grep"
    assert infer_tool({"path": "x.py"}, tools) == "read_file"
    assert infer_tool({"colour": "red"}, tools) is None
    text, calls = parse_text_tool_calls('Look:\n```json\n{"pattern": "def add"}\n```', {"grep", "read_file"}, tools)
    assert [(c.name, c.arguments) for c in calls] == [("grep", {"pattern": "def add"})]
    _, calls = parse_text_tool_calls('```json\n{"colour": "red"}\n```', {"grep", "read_file"}, tools)
    assert calls == []


def test_leaked_template_tokens_are_removed():
    p = OllamaProvider(model="qwen3:8b", client=FakeClient([{"message": {"content": "Reading it.\n<|im_start|>"}},
                                                               {"message": {"content": "done"}, "done": True}]))
    assert p.complete("s", [Message(role="user", content="x")], TOOLS).message.content == "Reading it.\ndone"


def test_context_window_and_unique_call_ids():
    # BUGS.md #32, #40
    p = OllamaProvider(model="llama3.1", client=object(), num_ctx=8192)
    assert p.context_window == 8192
    one = [{"message": {"tool_calls": [{"function": {"name": "glob", "arguments": {"pattern": "*"}}}]}, "done": True}]
    ids = {p._consume(iter(one), []).message.tool_calls[0].id for _ in range(3)}
    assert len(ids) == 3
