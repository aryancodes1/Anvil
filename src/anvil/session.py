"""Sessions are append-only JSONL files in .anvil/sessions/, one message per line,
so a crash loses nothing and `--resume` restores the conversation."""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from .messages import Message


class Session:
    def __init__(self, directory: Path, session_id: str | None = None) -> None:
        self.directory = Path(directory)
        self.id = session_id or time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.path = self.directory / f"{self.id}.jsonl"

    def _write(self, record: dict) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        data = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8", "backslashreplace")
        with self.path.open("ab+") as f:
            if f.tell() > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":  # a crash tore the last line: do not glue this record onto it
                    data = b"\n" + data
            f.write(data)

    def append(self, message: Message) -> None:
        self._write(message.to_dict())

    def mark_compacted(self) -> None:
        """Write a boundary; load() returns only messages after the last one."""
        self._write({"_compacted": True})

    def load(self) -> list[Message]:
        if not self.path.exists():
            return []
        messages: list[Message] = []
        # not splitlines(): JSON strings may hold U+2028, U+0085 ... unescaped, and it splits on those
        for line in self.path.read_text(encoding="utf-8", errors="replace").split("\n"):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn final line from a crash
            if not isinstance(d, dict):
                continue
            if d.get("_compacted"):
                messages = []
                continue
            messages.append(Message.from_dict(d))
        return repair(messages)

    @staticmethod
    def latest(directory: Path) -> str | None:
        files = sorted(Path(directory).glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        return files[-1].stem if files else None


def repair(messages: list[Message]) -> list[Message]:
    """Close any tool calls left without results (e.g. the process was killed mid-tool)."""
    out: list[Message] = []
    pending: list[str] = []
    for m in messages:
        if m.role != "tool" and pending:
            out += [Message("tool", "interrupted before a result was recorded", tool_call_id=i, is_error=True)
                    for i in pending]
            pending = []
        out.append(m)
        if m.role == "assistant":
            pending = [tc.id for tc in m.tool_calls]
        elif m.role == "tool" and m.tool_call_id in pending:
            pending.remove(m.tool_call_id)
    out += [Message("tool", "interrupted before a result was recorded", tool_call_id=i, is_error=True)
            for i in pending]
    return out
