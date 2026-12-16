"""Shared test fixtures: a scripted fake provider and a tool context in a temp dir."""
from __future__ import annotations

from typing import Any

import pytest

from anvil.messages import STOP_END, STOP_TOOL, Message, Response, ToolCall, Usage
from anvil.permissions import Permissions
from anvil.providers.base import Provider
from anvil.tools import ToolContext


class FakeProvider(Provider):
    """Replays scripted responses; records every request it received."""

    name = "fake"
    default_model = "fake-1"

    def __init__(self, script: list[Response] | None = None, **kw: Any) -> None:
        super().__init__(**kw)
        self.script = list(script or [])
        self.requests: list[dict[str, Any]] = []

    def _make_client(self) -> Any:
        return None

    def complete(self, system, messages, tools):
        self.requests.append({"system": system, "messages": list(messages), "tools": tools})
        if not self.script:
            return reply("done")
        return self.script.pop(0)


def reply(text: str, usage: Usage | None = None) -> Response:
    return Response(Message("assistant", text), usage or Usage(10, 5), STOP_END)


def call(name: str, args: dict, id: str = "c1", text: str = "") -> Response:
    return Response(Message("assistant", text, tool_calls=[ToolCall(id, name, args)]), Usage(10, 5), STOP_TOOL)


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(root=tmp_path, permissions=Permissions("auto"))


@pytest.fixture(autouse=True)
def _no_local_ollama(monkeypatch):
    """Tests never talk to a real Ollama, even when one runs on this machine."""
    import anvil.providers as providers
    monkeypatch.setattr(providers, "list_models", lambda client=None: [])
    try:
        import anvil.ui.server as server
        monkeypatch.setattr(server, "list_models", lambda client=None: [])
    except ImportError:
        pass


@pytest.fixture(autouse=True)
def _fresh_provider_state():
    """Call spacing and learned token caps are shared across provider instances: reset them per test."""
    from anvil.providers import openai_provider
    openai_provider._LAST_CALL.clear()
    openai_provider._MAX_TOKENS.clear()
    yield
    openai_provider._LAST_CALL.clear()
    openai_provider._MAX_TOKENS.clear()


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path_factory, monkeypatch):
    """UI settings (keys, recent folders) go to a temp dir, and no real API key leaks into a test."""
    monkeypatch.setenv("ANVIL_CONFIG_DIR", str(tmp_path_factory.mktemp("anvil-config")))
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "OLLAMA_HOST"):
        monkeypatch.delenv(var, raising=False)
