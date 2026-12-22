"""Provider interface: one method, `complete`, in neutral types."""
from __future__ import annotations

import json
import re
import time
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


class TurnStopped(ProviderError):
    """The user pressed Stop while a model call was streaming or waiting to retry."""


_TOO_LONG = re.compile(r"context_length_exceeded|maximum context length|context window|prompt is too long|"
                       r"input token count .*exceeds|reduce the length of the messages")


def context_overflow(e: Exception) -> ContextTooLarge | None:
    """A 400 saying the prompt is longer than the model's context window, else None."""
    if getattr(e, "status_code", None) not in (None, 400, 413):
        return None
    low = (str(e) + json.dumps(getattr(e, "body", None) or {}, default=str)).lower()
    if not _TOO_LONG.search(low):
        return None
    m = re.search(r"(?:maximum context length is|maximum number of tokens allowed \(?|> )\s*([\d,]+)", low)
    limit = int(m.group(1).replace(",", "")) if m else None
    return ContextTooLarge("the conversation is longer than this model's context window"
                           + (f" ({limit} tokens)" if limit else ""), limit)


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
        self.should_stop: Callable[[], bool] | None = None  # set by the agent; checked while streaming and waiting
        self._client = client

    @property
    def context_window(self) -> int | None:
        """Prompt size in tokens this model really gets, when it is known here; the agent compacts before it."""
        return None

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = self._make_client()
        return self._client

    @abstractmethod
    def _make_client(self) -> Any: ...

    @abstractmethod
    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> Response: ...

    def _check_stop(self) -> None:
        if self.should_stop and self.should_stop():
            raise TurnStopped("stopped by the user")

    @staticmethod
    def sleep(seconds: float) -> None:
        time.sleep(seconds)

    def _wait(self, seconds: float) -> None:
        """Sleep, but wake up for Stop: a rate-limit wait can last many minutes."""
        if self.should_stop is None:
            return self.sleep(seconds)
        while seconds > 0:
            self._check_stop()
            self.sleep(min(seconds, 0.5))
            seconds -= 0.5
        self._check_stop()

    def _notice(self, text: str) -> None:
        if self.on_notice:
            self.on_notice(text)

    def _emit(self, text: str) -> None:
        if text and self.on_text:
            self.on_text(text)

    @property
    def label(self) -> str:
        return f"{self.name}:{self.model}"
