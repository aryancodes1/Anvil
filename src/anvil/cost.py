"""Token and dollar tracking. Prices are USD per million tokens and only cover
models with known list prices; others show tokens without a dollar figure.
Edit PRICES (or pass your own) when prices change."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

from .messages import Usage

# model: (input, output, cache_read, cache_write)
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-fable-5-2": (8.00, 40.00, 0.20, 10.00),
    "gemini-2.5-flash-lite": (0.10, 0.40, 0.025, 0.10),
}


class CostTracker:
    def __init__(self, prices: dict[str, tuple[float, float, float, float]] | None = None,
                 on_record: Callable[[str, Usage, float | None], None] | None = None) -> None:
        self.prices = PRICES if prices is None else prices
        self.on_record = on_record  # e.g. the UI: keep history, update the usage panel live
        self.by_model: dict[str, dict[str, Any]] = {}
        self.total = Usage()
        self.dollars = 0.0
        self.priced = True  # every call so far had a known price
        self.priced_calls = 0
        self.calls = 0

    def price(self, model: str, usage: Usage) -> float | None:
        p = self.prices.get(model)
        if p is None:
            return None
        return (usage.input_tokens * p[0] + usage.output_tokens * p[1]
                + usage.cache_read_tokens * p[2] + usage.cache_write_tokens * p[3]) / 1_000_000

    def record(self, model: str, usage: Usage) -> None:
        self.calls += 1
        self.total.add(usage)
        dollars = self.price(model, usage)
        add_usage(self.by_model.setdefault(model, empty_totals()), usage, dollars)
        if dollars is None:
            self.priced = False
        else:
            self.priced_calls += 1
            self.dollars += dollars
        if self.on_record:
            self.on_record(model, usage, dollars)

    def to_dict(self) -> dict[str, Any]:
        t = self.total
        return {"calls": self.calls, "input": t.input_tokens, "output": t.output_tokens,
                "cache_read": t.cache_read_tokens, "cache_write": t.cache_write_tokens,
                "total": t.input_tokens + t.output_tokens + t.cache_read_tokens + t.cache_write_tokens,
                "dollars": round(self.dollars, 6) if self.priced_calls else None, "partial": not self.priced,
                "by_model": self.by_model}

    def report(self) -> str:
        t = self.total
        s = (f"{self.calls} calls | in {t.input_tokens:,} | out {t.output_tokens:,} | "
             f"cache read {t.cache_read_tokens:,} | cache write {t.cache_write_tokens:,}")
        if self.priced_calls:  # no dollar figure before any priced call (e.g. Groq, Ollama: tokens only)
            s += f" | ${self.dollars:.4f}" + ("" if self.priced else " (partial: some models unpriced)")
        return s


def empty_totals() -> dict[str, Any]:
    return {"calls": 0, "input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "dollars": None}


def add_usage(t: dict[str, Any], usage: Usage, dollars: float | None) -> None:
    t["calls"] += 1
    t["input"] += usage.input_tokens
    t["output"] += usage.output_tokens
    t["cache_read"] += usage.cache_read_tokens
    t["cache_write"] += usage.cache_write_tokens
    if dollars is not None:
        t["dollars"] = round((t["dollars"] or 0) + dollars, 6)


class UsageHistory:
    """Token totals that outlive a session: {day: {model: totals}} in one small JSON file on this machine."""

    def __init__(self, path: Path, today: Callable[[], str] | None = None) -> None:
        self.path = path
        self.today = today or (lambda: time.strftime("%Y-%m-%d"))
        try:
            data = json.loads(path.read_text())
            self.days: dict[str, dict[str, dict[str, Any]]] = data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            self.days = {}

    def record(self, model: str, usage: Usage, dollars: float | None) -> None:
        add_usage(self.days.setdefault(self.today(), {}).setdefault(model, empty_totals()), usage, dollars)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.days))
            os.replace(tmp, self.path)
        except OSError:
            pass  # history is a convenience; never break a turn over it

    def summary(self, days: int = 7) -> dict[str, Any]:
        """Totals for today, the last `days` days (one entry per day), and all time, each also by model."""
        def total(day_maps: list[dict[str, dict[str, Any]]]) -> dict[str, Any]:
            out = empty_totals()
            out["by_model"] = {}
            for day in day_maps:
                for model, t in day.items():
                    m = out["by_model"].setdefault(model, empty_totals())
                    for k in ("calls", "input", "output", "cache_read", "cache_write"):
                        m[k] += t.get(k, 0)
                        out[k] += t.get(k, 0)
                    if t.get("dollars") is not None:
                        m["dollars"] = round((m["dollars"] or 0) + t["dollars"], 6)
                        out["dollars"] = round((out["dollars"] or 0) + t["dollars"], 6)
            out["total"] = out["input"] + out["output"] + out["cache_read"] + out["cache_write"]
            return out

        today = self.today()
        y, mo, d = (int(x) for x in today.split("-"))
        base = time.mktime((y, mo, d, 12, 0, 0, 0, 0, -1))
        recent = [time.strftime("%Y-%m-%d", time.localtime(base - i * 86400)) for i in range(days - 1, -1, -1)]
        daily = [{"day": day, **{k: v for k, v in total([self.days.get(day, {})]).items() if k != "by_model"}}
                 for day in recent]
        return {"today": total([self.days.get(today, {})]), "week": total([self.days.get(day, {}) for day in recent]),
                "all": total(list(self.days.values())), "daily": daily}

    def clear(self) -> None:
        self.days = {}
        try:
            self.path.unlink()
        except OSError:
            pass
