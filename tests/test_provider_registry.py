import pytest

from anvil.providers import ProviderError, detect_default, make_provider, parse_spec
from anvil.providers.anthropic_provider import AnthropicProvider
from anvil.providers.openai_provider import GroqProvider, OpenAIProvider


def test_parse_spec():
    assert parse_spec("anthropic") == ("anthropic", None)
    assert parse_spec("groq:openai/gpt-oss-120b") == ("groq", "openai/gpt-oss-120b")
    assert parse_spec("claude:claude-sonnet-5-5") == ("anthropic", "claude-sonnet-5-5")
    assert parse_spec("GPT:gpt-6-astra") == ("openai", "gpt-6-astra")
    with pytest.raises(ProviderError):
        parse_spec("nope")


def test_detect_default_order():
    assert detect_default({"GROQ_API_KEY": "x", "OPENAI_API_KEY": "y"}) == "openai"
    assert detect_default({"GROQ_API_KEY": "x"}) == "groq"
    assert detect_default({}, local_models=lambda: []) == "anthropic"


def test_detect_default_uses_running_ollama_when_no_keys():
    assert detect_default({}, local_models=lambda: ["llama3.2:3b", "qwen2.5-coder:7b"]) == "ollama:qwen2.5-coder:7b"
    assert detect_default({}, local_models=lambda: ["llama3.2:3b"]) == "ollama:llama3.2:3b"
    assert detect_default({"GROQ_API_KEY": "x"}, local_models=lambda: ["m"]) == "groq"
    assert parse_spec("ollama:qwen2.5-coder:7b") == ("ollama", "qwen2.5-coder:7b")
    assert parse_spec("local:llama3.2") == ("ollama", "llama3.2")


def test_make_provider():
    p = make_provider("groq:my-model", client=object())
    assert isinstance(p, GroqProvider) and p.model == "my-model" and p.label == "groq:my-model"
    assert isinstance(make_provider("openai", client=object()), OpenAIProvider)
    assert isinstance(make_provider("anthropic", client=object(), effort="low"), AnthropicProvider)
