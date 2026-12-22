"""Symbol index and repo map: the agent's way into a large repo.

Instead of reading 50 files to find 3, the agent asks:
- find_symbol("UserService")  -> exact definition sites
- repo_map("payment refund")  -> the most relevant files with their top-level symbols

The index is cached in .anvil/index.json and updated incrementally (only
files whose mtime/size changed are re-parsed), so it stays cheap on big repos.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .walker import list_files, split_lines

MAX_FILE_BYTES = 1_000_000
INDEX_VERSION = 1


@dataclass
class Symbol:
    name: str
    kind: str
    line: int


_PY = [
    (re.compile(r"^(\s*)(?:async\s+)?def\s+([A-Za-z_]\w*)"), "function"),
    (re.compile(r"^(\s*)class\s+([A-Za-z_]\w*)"), "class"),
]
_JS = [
    (re.compile(r"^(\s*)(?:export\s+)?(?:default\s+)?(?:async\s+)?function\*?\s+([A-Za-z_$][\w$]*)"), "function"),
    (re.compile(r"^(\s*)(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)"), "class"),
    (re.compile(r"^(\s*)(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>"), "function"),
    (re.compile(r"^(\s*)(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$][\w$]*)"), "type"),
]
_GO = [
    (re.compile(r"^()func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)"), "function"),
    (re.compile(r"^()type\s+([A-Za-z_]\w*)\s+(?:struct|interface)"), "type"),
]
_RS = [
    (re.compile(r"^(\s*)(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_]\w*)"), "function"),
    (re.compile(r"^(\s*)(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|type|union)\s+([A-Za-z_]\w*)"), "type"),
]
_JAVA = [
    (re.compile(r"^(\s*)(?:(?:public|private|protected|static|final|abstract|sealed|data|open|internal)\s+)*(?:class|interface|enum|record|object)\s+([A-Za-z_]\w*)"), "class"),
    (re.compile(r"^(\s*)(?:(?:public|private|protected|static|final|abstract|synchronized|override|suspend|internal)\s+)+(?:fun\s+)?[\w<>\[\],.? ]*?\b([A-Za-z_]\w*)\s*\("), "function"),
    (re.compile(r"^(\s*)fun\s+(?:<[^>]*>\s*)?(?:[\w.]+\.)?([A-Za-z_]\w*)\s*\("), "function"),
]
_RB = [
    (re.compile(r"^(\s*)def\s+(?:self\.)?([A-Za-z_]\w*[?!=]?)"), "function"),
    (re.compile(r"^(\s*)(?:class|module)\s+([A-Z]\w*)"), "class"),
]
_C = [
    (re.compile(r"^()(?:[A-Za-z_][\w:<>,*& ]*\s+)+\**([A-Za-z_][\w:]*)\s*\([^;]*$"), "function"),
    (re.compile(r"^(\s*)(?:typedef\s+)?(?:struct|class|enum|union|namespace)\s+([A-Za-z_]\w*)"), "type"),
]
_SWIFT = [
    (re.compile(r"^(\s*)(?:(?:public|private|internal|open|fileprivate|static|final|override|@\w+)\s+)*func\s+([A-Za-z_]\w*)"), "function"),
    (re.compile(r"^(\s*)(?:(?:public|private|internal|open|final)\s+)*(?:class|struct|enum|protocol|extension|actor)\s+([A-Za-z_]\w*)"), "type"),
]
_PHP = [
    (re.compile(r"^(\s*)(?:(?:public|private|protected|static|abstract|final)\s+)*function\s+([A-Za-z_]\w*)"), "function"),
    (re.compile(r"^(\s*)(?:abstract\s+|final\s+)?(?:class|interface|trait|enum)\s+([A-Za-z_]\w*)"), "class"),
]

LANGS: dict[str, list] = {
    ".py": _PY, ".pyi": _PY,
    ".js": _JS, ".jsx": _JS, ".mjs": _JS, ".cjs": _JS, ".ts": _JS, ".tsx": _JS, ".mts": _JS, ".vue": _JS, ".svelte": _JS,
    ".go": _GO, ".rs": _RS,
    ".java": _JAVA, ".kt": _JAVA, ".kts": _JAVA, ".scala": _JAVA, ".cs": _JAVA, ".dart": _JAVA,
    ".rb": _RB, ".swift": _SWIFT, ".php": _PHP,
    ".c": _C, ".h": _C, ".cc": _C, ".cpp": _C, ".hpp": _C, ".cxx": _C, ".m": _C, ".mm": _C,
}
_C_NOT_FUNCS = {"if", "for", "while", "switch", "return", "sizeof", "else", "catch"}


def extract_symbols(text: str, suffix: str) -> list[Symbol]:
    patterns = LANGS.get(suffix.lower())
    if not patterns:
        return []
    out: list[Symbol] = []
    for n, line in enumerate(split_lines(text), 1):
        if len(line) > 400:
            continue
        for regex, kind in patterns:
            m = regex.match(line)
            if m:
                name = m.group(2)
                if name in _C_NOT_FUNCS:
                    break
                indent = len(m.group(1).expandtabs(4))
                if kind == "function" and indent > 0:
                    kind = "method"
                out.append(Symbol(name, kind, n))
                break
    return out


def split_words(text: str) -> set[str]:
    """'getUserById payment_refund' -> {'get','user','by','id','payment','refund'}"""
    words = set()
    for tok in re.findall(r"[A-Za-z0-9]+", text):
        for part in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", tok):
            if len(part) > 1:
                words.add(part.lower())
    return words


class RepoIndex:
    def __init__(self, root: Path, cache_path: Path | None = None) -> None:
        self.root = Path(root).resolve()
        self.cache_path = cache_path or (self.root / ".anvil" / "index.json")
        self.files: dict[str, dict] = {}  # rel -> {"mtime":..,"size":..,"symbols":[...]}
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            data = json.loads(self.cache_path.read_text())
            if data.get("version") == INDEX_VERSION:
                self.files = data.get("files", {})
        except (OSError, ValueError):
            self.files = {}

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": INDEX_VERSION, "files": self.files}))
        os.replace(tmp, self.cache_path)

    def refresh(self) -> dict[str, int]:
        """Bring the index up to date. Returns counts of parsed / reused / removed files."""
        self._load()
        current = list_files(self.root)
        seen = set()
        parsed = reused = 0
        for rel in current:
            seen.add(rel)
            p = self.root / rel
            try:
                st = p.stat()
            except OSError:
                continue
            entry = self.files.get(rel)
            if entry and entry["mtime"] == st.st_mtime_ns and entry["size"] == st.st_size:
                reused += 1
                continue
            symbols: list[dict] = []
            if Path(rel).suffix.lower() in LANGS and st.st_size <= MAX_FILE_BYTES:
                try:
                    text = p.read_text(errors="replace")
                    symbols = [asdict(s) for s in extract_symbols(text, Path(rel).suffix)]
                except OSError:
                    pass
            self.files[rel] = {"mtime": st.st_mtime_ns, "size": st.st_size, "symbols": symbols}
            parsed += 1
        removed = [r for r in self.files if r not in seen]
        for r in removed:
            del self.files[r]
        if parsed or removed:
            self.save()
        return {"parsed": parsed, "reused": reused, "removed": len(removed), "files": len(self.files)}

    def find_symbol(self, name: str, limit: int = 50) -> list[tuple[str, Symbol]]:
        """Exact matches first, then case-insensitive, then substring."""
        self._load()
        exact, ci, sub = [], [], []
        low = name.lower()
        for rel, entry in self.files.items():
            for s in entry["symbols"]:
                sym = Symbol(**s)
                if sym.name == name:
                    exact.append((rel, sym))
                elif sym.name.lower() == low:
                    ci.append((rel, sym))
                elif low in sym.name.lower():
                    sub.append((rel, sym))
        key = lambda rs: (rs[0], rs[1].line)
        return (sorted(exact, key=key) + sorted(ci, key=key) + sorted(sub, key=key))[:limit]

    def rank(self, query: str = "") -> list[tuple[float, str]]:
        """Files ranked by relevance to the query (path and symbol-name word overlap)."""
        self._load()
        q = split_words(query)
        scored = []
        for rel, entry in self.files.items():
            path_words = split_words(rel)
            sym_words: set[str] = set()
            for s in entry["symbols"]:
                sym_words |= split_words(s["name"])
            if q:
                score = 3.0 * len(q & path_words) + 1.0 * len(q & sym_words)
                if score == 0:
                    continue
            else:
                score = min(len(entry["symbols"]), 30) / 10.0
            depth = rel.count("/")
            score -= 0.05 * depth
            if re.search(r"(^|/)(tests?|spec|__tests__|fixtures?|vendor|third_party)/", rel):
                score -= 0.5
            scored.append((score, rel))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return scored

    def repo_map(self, query: str = "", max_chars: int = 6000, max_symbols_per_file: int = 12) -> str:
        ranked = self.rank(query)
        if not ranked:
            return "no matching files" if query else "no indexed source files"
        lines: list[str] = []
        used = 0
        shown = 0
        for _, rel in ranked:
            syms = self.files[rel]["symbols"]
            top = [s for s in syms if s["kind"] != "method"][:max_symbols_per_file] or syms[:max_symbols_per_file]
            block = [rel] + [f"  {s['line']:>5} {s['kind']} {s['name']}" for s in top]
            if len(syms) > len(top):
                block.append(f"        ... {len(syms) - len(top)} more symbols")
            chunk = "\n".join(block)
            if used + len(chunk) > max_chars and shown:
                break
            lines.append(chunk)
            used += len(chunk) + 1
            shown += 1
        rest = len(ranked) - shown
        if rest > 0:
            lines.append(f"({rest} more files; pass a more specific query)")
        return "\n".join(lines)

    def overview(self, max_dirs: int = 25) -> str:
        """Short, stable summary for the system prompt: size, languages, top-level layout."""
        self._load()
        by_ext: dict[str, int] = {}
        by_dir: dict[str, int] = {}
        for rel in self.files:
            ext = Path(rel).suffix.lower() or "(none)"
            by_ext[ext] = by_ext.get(ext, 0) + 1
            top = rel.split("/", 1)[0] if "/" in rel else "."
            by_dir[top] = by_dir.get(top, 0) + 1
        langs = ", ".join(f"{e} {c}" for e, c in sorted(by_ext.items(), key=lambda kv: -kv[1])[:8])
        dirs = ", ".join(f"{d}/ ({c})" if d != "." else f"root ({c})"
                         for d, c in sorted(by_dir.items(), key=lambda kv: -kv[1])[:max_dirs])
        return f"{len(self.files)} files. By extension: {langs}.\nTop-level: {dirs}."
