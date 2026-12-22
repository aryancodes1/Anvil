"""Local, offline models through Ollama's native API (`/api/chat`).

The native API is used instead of Ollama's OpenAI-compatible `/v1` route because only the native
route honours `options.num_ctx`; without it Ollama silently cuts the prompt to a few thousand
tokens, which breaks a coding agent.

Models whose template has no tool support get a text fallback: the tools are described in the
system prompt, the model writes `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`, and
we parse that back into ToolCalls.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Iterator

from ..messages import STOP_END, STOP_MAX, STOP_TOOL, Message, Response, ToolCall, Usage, new_call_id
from .base import Provider, ProviderError, ToolSpec

DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_NUM_CTX = 32768


def ollama_host(env: Any = None) -> str:
    env = os.environ if env is None else env
    host = (env.get("OLLAMA_HOST") or DEFAULT_HOST).strip().rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    if host.startswith("http://0.0.0.0"):
        host = host.replace("0.0.0.0", "127.0.0.1", 1)
    return host


class OllamaHTTPError(ProviderError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"Ollama error {status}: {message}")
        self.status_code = status
        self.message = message


class OllamaClient:
    """Minimal stdlib client: POST JSON, read JSON or a stream of JSON lines."""

    def __init__(self, host: str | None = None, timeout: float = 600) -> None:
        self.host = host or ollama_host()
        self.timeout = timeout

    def _open(self, method: str, path: str, body: dict[str, Any] | None, timeout: float) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.host + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 (local Ollama URL)
        except urllib.error.HTTPError as e:
            raw = e.read().decode(errors="replace")
            try:
                msg = json.loads(raw).get("error", raw)
            except (json.JSONDecodeError, AttributeError):
                msg = raw
            raise OllamaHTTPError(e.code, msg) from None
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            raise ProviderError(f"cannot reach Ollama at {self.host} ({getattr(e, 'reason', e)}); "
                                "start it with `ollama serve` or open the Ollama app") from None

    def chat(self, body: dict[str, Any]) -> Iterator[dict[str, Any]]:
        resp = self._open("POST", "/api/chat", body, self.timeout)
        with resp:
            if not body.get("stream"):
                yield json.loads(resp.read())
                return
            for line in resp:
                line = line.strip()
                if line:
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise OllamaHTTPError(500, chunk["error"])
                    yield chunk

    def models(self, timeout: float = 1.5) -> list[str]:
        with self._open("GET", "/api/tags", None, timeout) as resp:
            return [m["name"] for m in json.loads(resp.read()).get("models", [])]

    def pull(self, name: str, timeout: float = 3600) -> Iterator[dict[str, Any]]:
        """Download a model (`ollama pull`), yielding Ollama's progress lines:
        {"status": ..., "digest": ..., "total": bytes, "completed": bytes}, ending with {"status": "success"}."""
        with self._open("POST", "/api/pull", {"model": name, "stream": True}, timeout) as resp:
            for line in resp:
                line = line.strip()
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise OllamaHTTPError(500, chunk["error"])
                yield chunk


class PullProgress:
    """Sums Ollama's per-layer progress lines into one figure for a model download."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.layers: dict[str, tuple[int, int]] = {}  # digest -> (completed, total)
        self.status = "starting"
        self.done = False
        self.error: str | None = None

    def update(self, chunk: dict[str, Any]) -> None:
        self.status = chunk.get("status", self.status)
        digest, total = chunk.get("digest"), chunk.get("total")
        if digest and total:
            self.layers[digest] = (int(chunk.get("completed") or 0), int(total))
        if self.status == "success":
            self.done = True

    def to_dict(self) -> dict[str, Any]:
        completed = sum(c for c, _ in self.layers.values())
        total = sum(t for _, t in self.layers.values())
        if self.done and total:
            completed = total
        return {"name": self.name, "status": self.status, "completed": completed, "total": total,
                "percent": round(100 * completed / total, 1) if total else (100.0 if self.done else 0.0),
                "done": self.done, "error": self.error}


def list_models(client: Any = None) -> list[str]:
    """Installed local models, or [] when Ollama is not running."""
    try:
        return (client or OllamaClient()).models()
    except Exception:
        return []


# Coder models whose native tool calls are unreliable in Ollama: they narrate or write calls as plain JSON.
# On qwen2.5-coder:7b fixing a one-line bug, text calls did better than native ones in our runs, though a 7B
# model still finishes only some multi-step tasks.
TEXT_TOOL_MODELS = ("qwen2.5-coder", "deepseek-coder", "codellama", "codegemma", "starcoder", "codeqwen")


def prefers_text_tools(model: str, env: Any = None) -> bool:
    env = os.environ if env is None else env
    forced = (env.get("OLLAMA_TEXT_TOOLS") or "").strip().lower()
    if forced in ("1", "true", "yes", "on"):
        return True
    if forced in ("0", "false", "no", "off"):
        return False
    return model.lower().startswith(TEXT_TOOL_MODELS)


def is_no_tools_error(e: Exception) -> bool:
    return getattr(e, "status_code", None) == 400 and "does not support tools" in str(e).lower()


# ---------- text tool-calling fallback ----------

SPECIAL_TOKENS = re.compile(r"<\|(?:im_start|im_end|endoftext|eot_id|start_header_id|end_header_id)\|>(?:assistant\n)?")
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
FENCED_RE = re.compile(r"```(?:json|tool_call)?\s*(\{.*?\})\s*```", re.S)


# Local models are small: one plain reminder of how a call is made, and of the loop, keeps them on it.
LOCAL_TOOLS_NOTE = ("Tool calls: to use a tool, make a tool call (not a description of one, and not code in your "
                    "reply). Make one call, wait for its result, then decide the next step. When the task is done, "
                    "answer in plain text with no tool call.")


def text_tools_prompt(tools: list[ToolSpec]) -> str:
    lines = ["", "# Tools",
             "You can call tools. To call one, write exactly this (one block per call), then stop and wait:",
             '<tool_call>{"name": "TOOL_NAME", "arguments": {...}}</tool_call>',
             "Tool results come back in the next message. Write no tool_call block when you are done.",
             "Available tools (arguments are JSON Schema):"]
    for t in tools:
        lines.append(f"- {t.name}: {t.description}\n  arguments: {json.dumps(t.parameters, separators=(',', ':'))}")
    return "\n".join(lines)


def _bare_json_calls(text: str, tool_names: set[str], taken: list[tuple[int, int]]) -> list[tuple[int, int, dict]]:
    """JSON objects written straight into the reply that name a known tool, e.g. qwen2.5-coder's
    `{"name": "read_file", "arguments": {...}}`. Ollama leaves these in the text when the model skips
    its template's call markers. Objects that name no tool are ordinary text and stay."""
    dec = json.JSONDecoder()
    found: list[tuple[int, int, dict]] = []
    i = text.find("{")
    while i != -1:
        if any(s <= i < e for s, e in taken):
            i = text.find("{", i + 1)
            continue
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and (obj.get("name") or obj.get("tool")) in tool_names:
            found.append((i, end, obj))
            i = text.find("{", end)
        else:
            i = text.find("{", i + 1)
    return found


def infer_tool(args: dict[str, Any], tools: list[ToolSpec]) -> str | None:
    """A model sometimes writes only the arguments. Name the tool when exactly one fits them: all its
    required arguments are there and every key is one of its arguments."""
    if not args:
        return None
    keys = set(args)
    fits = [t.name for t in tools
            if set((t.parameters or {}).get("required", [])) <= keys <= set((t.parameters or {}).get("properties", {}))]
    return fits[0] if len(fits) == 1 else None


def parse_text_tool_calls(text: str, tool_names: set[str], tools: list[ToolSpec] | None = None) -> tuple[str, list[ToolCall]]:
    """Pull tool calls out of model text: <tool_call> blocks, ```json fences, or bare JSON objects
    naming a known tool. Returns (text without the calls, calls)."""
    calls: list[ToolCall] = []
    spans: list[tuple[int, int]] = []
    for regex in (TOOL_CALL_RE, FENCED_RE):
        for m in regex.finditer(text):
            if any(s <= m.start() < e for s, e in spans):
                continue
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError as e:
                if regex is TOOL_CALL_RE:
                    calls.append(ToolCall(id=new_call_id(), name="", arguments={},
                                          parse_error=f"invalid JSON in tool_call ({e})"))
                    spans.append(m.span())
                continue
            if not isinstance(obj, dict):
                continue
            name = obj.get("name") or obj.get("tool")
            if regex is FENCED_RE and name not in tool_names and tools and not any(k in obj for k in ("name", "tool", "arguments")):
                guess = infer_tool(obj, tools)  # a fenced block holding just the arguments
                if guess:
                    obj, name = {"name": guess, "arguments": obj}, guess
            if regex is FENCED_RE and name not in tool_names:
                continue  # an ordinary JSON code block, not a call
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            err = None if isinstance(args, dict) else "arguments must be a JSON object"
            calls.append(ToolCall(id=new_call_id(), name=str(name or ""),
                                  arguments=args if isinstance(args, dict) else {}, parse_error=err))
            spans.append(m.span())
    for start, end, obj in _bare_json_calls(text, tool_names, spans):
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        ok = isinstance(args, dict)
        calls.append(ToolCall(id=new_call_id(), name=str(obj.get("name") or obj.get("tool")),
                              arguments=args if ok else {}, parse_error=None if ok else "arguments must be a JSON object"))
        spans.append((start, end))
    for s, e in sorted(spans, reverse=True):
        text = text[:s] + text[e:]
    return text.strip(), calls


# ---------- message conversion ----------

def to_ollama_messages(system: str, messages: list[Message], text_tools: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    names: dict[str, str] = {}
    for m in messages:
        if m.role == "user":
            out.append({"role": "user", "content": m.content})
        elif m.role == "assistant":
            for tc in m.tool_calls:
                names[tc.id] = tc.name
            if text_tools:
                blocks = [f'<tool_call>{json.dumps({"name": tc.name, "arguments": tc.arguments})}</tool_call>'
                          for tc in m.tool_calls]
                out.append({"role": "assistant", "content": "\n".join(filter(None, [m.content, *blocks]))})
            else:
                d: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
                if m.tool_calls:
                    d["tool_calls"] = [{"function": {"name": tc.name, "arguments": tc.arguments}} for tc in m.tool_calls]
                out.append(d)
        elif m.role == "tool":
            content = m.content or "(no output)"
            if m.is_error:
                content = "ERROR: " + content
            name = names.get(m.tool_call_id or "", "")
            if text_tools:
                out.append({"role": "user", "content": f'<tool_result name="{name}">\n{content}\n</tool_result>'})
            else:
                out.append({"role": "tool", "content": content, "tool_name": name})
        else:
            raise ValueError(f"unknown role {m.role!r}")
    return out


class OllamaProvider(Provider):
    name = "ollama"
    default_model = "qwen2.5-coder"
    env_key = "OLLAMA_HOST"  # optional: Ollama needs no key
    nudge_unfinished = True  # small models often announce a step and stop; the agent asks for the call

    @property
    def call_format_hint(self) -> str:
        """How a call is written, for the agent's nudge (text mode only: native calls need no format)."""
        return ('Write it exactly like this: <tool_call>{"name": "TOOL_NAME", "arguments": {...}}</tool_call>'
                if self.text_tools else "")

    def __init__(self, *args: Any, num_ctx: int | None = None, text_tools: bool = False, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.num_ctx = num_ctx or int(os.environ.get("OLLAMA_NUM_CTX") or DEFAULT_NUM_CTX)
        # text tool calls: for models known to do better with them, when asked (OLLAMA_TEXT_TOOLS=1/0), or
        # when the model says it has no tool support
        self.text_tools = text_tools or prefers_text_tools(self.model)

    def _make_client(self) -> Any:
        return OllamaClient()

    @property
    def context_window(self) -> int:
        return self.num_ctx  # Ollama silently drops the oldest messages past this; it reports no error

    def build_body(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        from ..prompts import BASE, LOCAL_BASE
        system = system.replace(BASE, LOCAL_BASE, 1)
        if tools and self.text_tools:
            system = system + "\n" + text_tools_prompt(tools)
        elif tools:
            system = system + "\n\n" + LOCAL_TOOLS_NOTE
        body: dict[str, Any] = {
            "model": self.model,
            "messages": to_ollama_messages(system, messages, self.text_tools),
            "stream": True,
            "options": {"num_ctx": self.num_ctx, "num_predict": min(self.max_tokens, self.num_ctx)},
        }
        if tools and not self.text_tools:
            body["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                                "parameters": t.parameters}} for t in tools]
        return body

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> Response:
        try:
            return self._consume(self.client.chat(self.build_body(system, messages, tools)), tools)
        except OllamaHTTPError as e:
            if is_no_tools_error(e) and tools and not self.text_tools:
                self.text_tools = True
                self._notice(f"ollama: {self.model} has no native tool calling; using text tool calls")
                return self._consume(self.client.chat(self.build_body(system, messages, tools)), tools)
            if e.status_code == 404 and "not found" in e.message.lower():
                raise ProviderError(f"model {self.model!r} is not installed; run `ollama pull {self.model}`") from None
            raise

    @staticmethod
    def _may_open_call(text: str) -> bool:
        """Still unsure: the reply so far could be the start of a call written as text."""
        t = text.lstrip()
        if not t:
            return True
        return any(m.startswith(t[:len(m)]) or t.startswith(m) for m in ("{", "```", "<tool_call>"))

    @staticmethod
    def _looks_like_call(text: str) -> bool:
        return "{" in text and ('"name"' in text or '"tool"' in text or "<tool_call>" in text)

    def _consume(self, chunks: Any, tools: list[ToolSpec]) -> Response:
        text: list[str] = []
        native: list[dict[str, Any]] = []
        last: dict[str, Any] = {}
        held = bool(tools)  # hold back a reply that opens like a tool call written as text
        sent = 0
        for chunk in chunks:
            self._check_stop()
            msg = chunk.get("message") or {}
            piece = msg.get("content") or ""
            if piece:
                text.append(piece)
                if not self.text_tools:
                    so_far = "".join(text)
                    if held and not self._may_open_call(so_far):
                        held = False
                    if not held:
                        self._emit(so_far[sent:])
                        sent = len(so_far)
            native.extend(msg.get("tool_calls") or [])
            last = chunk
        content = SPECIAL_TOKENS.sub("", "".join(text))  # chat-template tokens some models leak into text
        calls: list[ToolCall] = []
        for tc in native:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            err = None
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError as e:
                    args, err = {}, f"invalid JSON arguments ({e})"
            if not isinstance(args, dict):
                args, err = {}, err or "arguments must be a JSON object"
            calls.append(ToolCall(id=tc.get("id") or new_call_id(), name=fn.get("name", ""), arguments=args, parse_error=err))
        raw = content
        if tools and not calls and (self.text_tools or self._looks_like_call(content)):
            # small models often write the call as text instead of using the tool-call channel
            content, calls = parse_text_tool_calls(content, {t.name for t in tools}, tools)
            if self.text_tools or sent == 0:
                self._emit(content)  # held back so far: show it without the call markup
        elif not self.text_tools and sent < len(raw):
            self._emit(raw[sent:])  # held back, but it was not a call after all
        usage = Usage(input_tokens=last.get("prompt_eval_count", 0) or 0, output_tokens=last.get("eval_count", 0) or 0)
        stop = STOP_TOOL if calls else (STOP_MAX if last.get("done_reason") == "length" else STOP_END)
        return Response(message=Message(role="assistant", content=content, tool_calls=calls, provider=self.name),
                        usage=usage, stop_reason=stop)
