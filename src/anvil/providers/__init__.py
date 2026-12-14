"""Provider registry: `make_provider("groq:openai/gpt-oss-120b")`."""
from __future__ import annotations

import os
from typing import Any, Mapping

from .anthropic_provider import AnthropicProvider
from .base import Provider, ProviderError, ToolSpec
from .openai_provider import GroqProvider, OpenAIProvider

PROVIDERS: dict[str, type[Provider]] = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "groq": GroqProvider,
}
ALIASES = {"claude": "anthropic", "gpt": "openai"}


def parse_spec(spec: str) -> tuple[str, str | None]:
    """'groq:openai/gpt-oss-120b' -> ('groq', 'openai/gpt-oss-120b'); 'openai' -> ('openai', None)."""
    name, _, model = spec.partition(":")
    name = ALIASES.get(name.strip().lower(), name.strip().lower())
    if name not in PROVIDERS:
        raise ProviderError(f"unknown provider {name!r}; choose one of {', '.join(PROVIDERS)}")
    return name, (model.strip() or None)


def detect_default(env: Mapping[str, str] | None = None) -> str:
    """First provider whose API key is present (Anthropic, then OpenAI, then Groq)."""
    env = os.environ if env is None else env
    for name, cls in PROVIDERS.items():
        if env.get(cls.env_key):
            return name
    return "anthropic"  # the SDK can still find an `ant auth login` profile


def make_provider(spec: str | None = None, **kw: Any) -> Provider:
    name, model = parse_spec(spec or detect_default())
    return PROVIDERS[name](model=model, **kw)


__all__ = ["PROVIDERS", "Provider", "ProviderError", "ToolSpec", "make_provider", "parse_spec", "detect_default"]
