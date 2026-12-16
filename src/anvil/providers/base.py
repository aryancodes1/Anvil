"""Provider interface: one method, `complete`, in neutral types."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

from ..messages import Message, Response


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema object


class ProviderError(RuntimeError):
    pass


class ContextTooLarge(ProviderError):
    """One request is bigger than the provider accepts (e.g. Groq 413 'Request too large' over the
    per-minute token limit). `limit` is the token limit the error named, when it named one."""

    def __init__(self, message: str, limit: int | None = None) -> None:
        super().__init__(message)
        self.limit = limit


def get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from an SDK object or a plain dict."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def to_plain(obj: Any) -> Any:
    """SDK model -> plain JSON-able dict (so sessions can be saved and replayed)."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", exclude_none=True)
    if isinstance(obj, dict):
        return obj
    raise TypeError(f"cannot convert {type(obj).__name__}")


class Provider(ABC):
    name: str = ""
    default_model: str = ""
    env_key: str = ""

    def __init__(
        self,
        model: str | None = None,
        client: Any = None,
        max_tokens: int = 32000,
        on_text: Callable[[str], None] | None = None,
    ) -> None:
        self.model = model or self.default_model
        self.max_tokens = max_tokens
        self.on_text = on_text
        self.on_notice: Callable[[str], None] | None = None  # e.g. "rate limited, waiting 20s"
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = self._make_client()
        return self._client

    @abstractmethod
    def _make_client(self) -> Any: ...

    @abstractmethod
    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> Response: ...

    def _notice(self, text: str) -> None:
        if self.on_notice:
            self.on_notice(text)

    def _emit(self, text: str) -> None:
        if text and self.on_text:
            self.on_text(text)

    @property
    def label(self) -> str:
        return f"{self.name}:{self.model}"
