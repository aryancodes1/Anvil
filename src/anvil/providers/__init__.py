"""Provider registry: `make_provider("groq:openai/gpt-oss-120b")`."""
from __future__ import annotations

import os
from typing import Any, Callable, Mapping

from .anthropic_provider import AnthropicProvider
from .base import Provider, ProviderError, ToolSpec
from .ollama_provider import OllamaProvider, list_models
from .openai_provider import GeminiProvider, GroqProvider, OpenAIProvider

PROVIDERS: dict[str, type[Provider]] = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "groq": GroqProvider,
    "gemini": GeminiProvider,
    "ollama": OllamaProvider,
}
ALIASES = {"claude": "anthropic", "gpt": "openai", "local": "ollama", "google": "gemini"}


def parse_spec(spec: str) -> tuple[str, str | None]:
    """'groq:openai/gpt-oss-120b' -> ('groq', 'openai/gpt-oss-120b'); 'openai' -> ('openai', None)."""
    name, _, model = spec.partition(":")
    name = ALIASES.get(name.strip().lower(), name.strip().lower())
    if name not in PROVIDERS:
        raise ProviderError(f"unknown provider {name!r}; choose one of {', '.join(PROVIDERS)}")
    return name, (model.strip() or None)


def detect_default(env: Mapping[str, str] | None = None, local_models: Callable[[], list[str]] | None = None) -> str:
    """First provider with an API key (Anthropic, OpenAI, Groq, Gemini); else a running Ollama; else Anthropic."""
    env = os.environ if env is None else env
    for name, cls in PROVIDERS.items():
        if name != "ollama" and env.get(cls.env_key):
            return name
    models = (local_models or list_models)()
    if models:
        preferred = [m for m in models if "coder" in m] or models
        return "ollama:" + preferred[0]
    return "anthropic"  # the SDK can still find an `ant auth login` profile


def make_provider(spec: str | None = None, **kw: Any) -> Provider:
    name, model = parse_spec(spec or detect_default())
    return PROVIDERS[name](model=model, **kw)


__all__ = ["PROVIDERS", "list_models", "Provider", "ProviderError", "ToolSpec", "make_provider", "parse_spec", "detect_default"]
