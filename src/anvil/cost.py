"""Token and dollar tracking. Prices are USD per million tokens and only cover
models with known list prices; others show tokens without a dollar figure.
Edit PRICES (or pass your own) when prices change."""
from __future__ import annotations

from .messages import Usage

# model: (input, output, cache_read, cache_write)
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-fable-5-2": (8.00, 40.00, 0.20, 10.00),
}


class CostTracker:
    def __init__(self, prices: dict[str, tuple[float, float, float, float]] | None = None) -> None:
        self.prices = PRICES if prices is None else prices
        self.total = Usage()
        self.dollars = 0.0
        self.priced = True  # every call so far had a known price
        self.priced_calls = 0
        self.calls = 0

    def record(self, model: str, usage: Usage) -> None:
        self.calls += 1
        self.total.add(usage)
        p = self.prices.get(model)
        if p is None:
            self.priced = False
            return
        self.priced_calls += 1
        self.dollars += (usage.input_tokens * p[0] + usage.output_tokens * p[1]
                         + usage.cache_read_tokens * p[2] + usage.cache_write_tokens * p[3]) / 1_000_000

    def report(self) -> str:
        t = self.total
        s = (f"{self.calls} calls | in {t.input_tokens:,} | out {t.output_tokens:,} | "
             f"cache read {t.cache_read_tokens:,} | cache write {t.cache_write_tokens:,}")
        if self.priced_calls:  # no dollar figure before any priced call (e.g. Groq, Ollama: tokens only)
            s += f" | ${self.dollars:.4f}" + ("" if self.priced else " (partial: some models unpriced)")
        return s
