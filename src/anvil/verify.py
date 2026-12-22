"""Deterministic verification: find the project's own checks and run them.

The harness, not the model, decides whether work is verified: it runs real
commands (tests, type checks, lint, build) and reads their exit codes.

Detection, in order of preference:
  1. `verify` list in .anvil/config.json (exact commands)
  2. checks the model ran successfully with the verify tool this session
  3. project files: pyproject/pytest, package.json scripts, Cargo, Go, Makefile
"""
from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .proc import child_env, run_shell

OUTPUT_TAIL = 4000
DEFAULT_TIMEOUT = 600


@dataclass
class Check:
    name: str
    command: str


@dataclass
class CheckResult:
    name: str
    command: str
    passed: bool
    exit_code: int
    duration: float
    output: str  # tail of combined stdout/stderr

    def to_dict(self) -> dict:
        return asdict(self)


def _python(root: Path) -> str:
    for cand in (root / ".venv" / "bin" / "python", root / "venv" / "bin" / "python"):
        if cand.exists():
            return str(cand.relative_to(root))
    return "python3"


def _has_python_tests(root: Path) -> bool:
    if (root / "pytest.ini").exists() or (root / "conftest.py").exists():
        return True
    pyproject = root / "pyproject.toml"
    if pyproject.exists() and "[tool.pytest" in pyproject.read_text(errors="replace"):
        return True
    if any(root.glob("test_*.py")) or any(root.glob("*_test.py")):
        return True
    return any(d.is_dir() and (any(d.rglob("test_*.py")) or any(d.rglob("*_test.py")))  # tests/unit/... too
               for d in (root / "tests", root / "test"))


def _node_runner(root: Path) -> str:
    if (root / "pnpm-lock.yaml").exists():
        return "pnpm"
    if (root / "yarn.lock").exists():
        return "yarn"
    if (root / "bun.lockb").exists() or (root / "bun.lock").exists():
        return "bun"
    return "npm"


def detect_checks(root: Path) -> list[Check]:
    root = Path(root)
    checks: list[Check] = []

    if _has_python_tests(root):
        py = _python(root)
        pyproject = root / "pyproject.toml"
        if pyproject.exists() and "[tool.ruff" in pyproject.read_text(errors="replace"):
            ruff = root / ".venv" / "bin" / "ruff"
            if ruff.exists() or shutil.which("ruff"):
                checks.append(Check("ruff", f"{ruff.relative_to(root) if ruff.exists() else 'ruff'} check ."))
        checks.append(Check("pytest", f"{py} -m pytest -q"))

    pkg = root / "package.json"
    if pkg.exists():
        try:
            scripts = json.loads(pkg.read_text()).get("scripts", {}) or {}
        except (ValueError, AttributeError):
            scripts = {}
        runner = _node_runner(root)
        for name in ("typecheck", "lint", "test", "build"):
            script = scripts.get(name)
            if not script or "no test specified" in script:
                continue
            checks.append(Check(name, f"{runner} run {name}"))

    if (root / "Cargo.toml").exists():
        checks.append(Check("cargo test", "cargo test --quiet"))
    if (root / "go.mod").exists():
        checks.append(Check("go vet", "go vet ./..."))
        checks.append(Check("go test", "go test ./..."))

    if not checks and (root / "Makefile").exists():
        text = (root / "Makefile").read_text(errors="replace")
        if re.search(r"^test\s*:", text, re.M):
            checks.append(Check("make test", "make test"))
    return checks


def configured_checks(root: Path, cfg: dict | None) -> list[Check] | None:
    cmds = (cfg or {}).get("verify")
    if isinstance(cmds, str):
        cmds = [cmds]  # "verify": "pytest -q" means one command, not one per letter
    if not isinstance(cmds, list):
        return None
    cmds = [c for c in cmds if isinstance(c, str) and c.strip()]
    if not cmds:
        return None
    return [Check(c.split()[0], c) for c in cmds]


def run_check(check: Check, root: Path, timeout: int = DEFAULT_TIMEOUT,
              should_stop: Callable[[], bool] | None = None) -> CheckResult:
    env = child_env(CI="1", PAGER="cat", NO_COLOR="1", FORCE_COLOR="0", TERM="dumb")
    start = time.monotonic()
    res = run_shell(check.command, root, env, timeout, should_stop)
    code = res.code
    text = res.output.decode("utf-8", "replace")
    if res.timed_out or res.stopped:
        code = -1
        text += f"\n[timed out after {timeout}s]" if res.timed_out else "\n[stopped by the user]"
    duration = round(time.monotonic() - start, 2)
    tail = text if len(text) <= OUTPUT_TAIL else "...\n" + text[-OUTPUT_TAIL:]
    return CheckResult(check.name, check.command, code == 0, code, duration, tail.strip())


def run_checks(checks: list[Check], root: Path, timeout: int = DEFAULT_TIMEOUT,
               should_stop: Callable[[], bool] | None = None) -> list[CheckResult]:
    """Run every check (no early stop, so the model sees all failures at once). The user's Stop ends it."""
    results = []
    for c in checks:
        results.append(run_check(c, root, timeout, should_stop))
        if should_stop and should_stop():
            break
    return results


def summarize(results: list[CheckResult], with_output: bool = True) -> str:
    if not results:
        return "no checks ran"
    lines = []
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        last = r.output.strip().splitlines()[-1] if r.output.strip() else ""
        lines.append(f"{mark}  {r.name}  ({r.command}, {r.duration}s)  {last[:160]}")
    if with_output:
        for r in results:
            if not r.passed:
                lines.append(f"\n--- {r.name} output (tail) ---\n{r.output}")
    return "\n".join(lines)


def all_passed(results: list[CheckResult]) -> bool:
    return bool(results) and all(r.passed for r in results)


SKIP_MARKERS = re.compile(
    r"pytest\.skip\(|@pytest\.mark\.(skip|xfail)|@unittest\.skip|\b(it|test|describe)\.(skip|only|todo)\(|"
    r"\bx(it|describe|test)\(|\bt\.Skip(Now|f)?\(|#\[ignore\]|@Disabled\b|@Ignore\b")
ASSERT_MARKERS = re.compile(r"\bassert\w*|\bexpect\(|\bshould\b|\bt\.(Error|Fatal)f?\(|\braises\(|\bassert_\w+!")


def is_test_path(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    p = "/" + path
    return ("/tests/" in p or "/test/" in p or "/__tests__/" in p or name.startswith("test_")
            or name.endswith(("_test.py", "_test.go", ".test.ts", ".test.js", ".test.tsx", ".spec.ts", ".spec.js")))


def test_integrity(before: str | None, after: str | None) -> list[str]:
    """Deterministic signs that a test file was weakened: more skips, fewer assertions, or deleted."""
    if after is None:
        return ["test file deleted"] if before else []
    old = before or ""
    warnings = []
    skips_before, skips_after = len(SKIP_MARKERS.findall(old)), len(SKIP_MARKERS.findall(after))
    if skips_after > skips_before:
        warnings.append(f"skips/xfail/only added ({skips_before} -> {skips_after})")
    asserts_before, asserts_after = len(ASSERT_MARKERS.findall(old)), len(ASSERT_MARKERS.findall(after))
    if before is not None and asserts_after < asserts_before:
        warnings.append(f"fewer assertions ({asserts_before} -> {asserts_after})")
    return warnings
