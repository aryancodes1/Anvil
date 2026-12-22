import json

import pytest

from anvil.messages import ToolCall
from anvil.tools import default_registry
from anvil.tools.base import ToolContext, ToolError
from anvil.tools.bash import WRITES_FILES
from anvil.tools.workflow import UpdatePlan, Verify
from anvil.verify import Check, all_passed, configured_checks, detect_checks, run_check, summarize


def names(root):
    return [(c.name, c.command) for c in detect_checks(root)]


def test_detect_python(tmp_path):
    assert names(tmp_path) == []
    (tmp_path / "test_calc.py").write_text("def test_x(): pass\n")
    assert names(tmp_path) == [("pytest", "python3 -m pytest -q")]
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "python").write_text("")
    assert names(tmp_path) == [("pytest", ".venv/bin/python -m pytest -q")]


def test_detect_python_from_pyproject(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    assert names(tmp_path)[0][0] == "pytest"


def test_detect_node_scripts_and_runner(tmp_path):
    pkg = {"scripts": {"test": "vitest run", "lint": "eslint .", "build": "tsc", "dev": "vite"}}
    (tmp_path / "package.json").write_text(json.dumps(pkg))
    (tmp_path / "pnpm-lock.yaml").write_text("")
    assert names(tmp_path) == [("lint", "pnpm run lint"), ("test", "pnpm run test"), ("build", "pnpm run build")]


def test_node_placeholder_test_script_ignored(tmp_path):
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"test": 'echo "Error: no test specified" && exit 1'}}))
    assert names(tmp_path) == []


def test_detect_rust_go_make(tmp_path):
    (tmp_path / "Cargo.toml").write_text("")
    (tmp_path / "go.mod").write_text("")
    assert [n for n, _ in names(tmp_path)] == ["cargo test", "go vet", "go test"]
    other = tmp_path / "m"
    other.mkdir()
    (other / "Makefile").write_text("build:\n\tcc x.c\ntest:\n\t./run\n")
    assert names(other) == [("make test", "make test")]


def test_configured_checks():
    assert configured_checks(None, {}) is None
    assert [c.command for c in configured_checks(None, {"verify": ["make lint", "make test"]})] == ["make lint", "make test"]


def test_run_check_pass_fail_and_timeout(tmp_path):
    ok = run_check(Check("ok", "echo fine"), tmp_path)
    assert ok.passed and ok.exit_code == 0 and ok.output == "fine"
    bad = run_check(Check("bad", "echo broke; exit 2"), tmp_path)
    assert not bad.passed and bad.exit_code == 2
    slow = run_check(Check("slow", "sleep 5"), tmp_path, timeout=1)
    assert not slow.passed and "timed out" in slow.output
    text = summarize([ok, bad])
    assert "PASS  ok" in text and "FAIL  bad" in text and "--- bad output" in text
    assert not all_passed([ok, bad]) and all_passed([ok]) and not all_passed([])


def test_runs_real_pytest(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    (tmp_path / "test_calc.py").write_text("from calc import add\n\ndef test_add():\n    assert add(2, 2) == 4\n")
    import sys
    r = run_check(Check("pytest", f"{sys.executable} -m pytest -q -p no:cacheprovider"), tmp_path)
    assert r.passed and "1 passed" in r.output


def test_update_plan_validates_and_stores(ctx):
    res = UpdatePlan().run({"steps": [{"title": "Write test", "status": "done"},
                                      {"title": "Fix bug", "status": "in_progress"},
                                      {"title": "Verify", "status": "pending"}]}, ctx)
    assert "1/3 done" in res.content and ctx.plan[1] == {"title": "Fix bug", "status": "in_progress"}
    with pytest.raises(ToolError, match="one step"):
        UpdatePlan().run({"steps": [{"title": "a", "status": "in_progress"}, {"title": "b", "status": "in_progress"}]}, ctx)
    with pytest.raises(ToolError, match="status"):
        UpdatePlan().run({"steps": [{"title": "a", "status": "maybe"}]}, ctx)
    with pytest.raises(ToolError, match="title"):
        UpdatePlan().run({"steps": [{"title": " ", "status": "pending"}]}, ctx)
    with pytest.raises(ToolError, match="at least one"):
        UpdatePlan().run({"steps": []}, ctx)


def test_verify_tool_runs_and_learns_commands(ctx):
    with pytest.raises(ToolError, match="no checks detected"):
        Verify().run({}, ctx)
    res = Verify().run({"commands": ["echo all good"]}, ctx)
    assert not res.is_error and "ALL CHECKS PASSED" in res.content
    assert [c.command for c in ctx.checks()] == ["echo all good"] and ctx.is_verified
    res = Verify().run({"commands": ["exit 1"]}, ctx)
    assert res.is_error and "CHECKS FAILED" in res.content
    assert [c.command for c in ctx.learned_checks] == ["echo all good"]  # failing commands are not learned


def test_config_checks_come_first_and_learned_checks_are_added(ctx):
    ctx.config_checks = [Check("lint", "echo lint")]
    ctx.learned_checks = [Check("x", "echo x"), Check("lint", "echo lint")]
    assert [c.command for c in ctx.checks()] == ["echo lint", "echo x"]


def test_verify_commands_cannot_replace_failing_project_tests(tmp_path):
    # BUGS.md #3: verify(["true"]) used to pass the gate while the real tests failed
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("def test_a():\n    assert 1 == 2\n")
    c = ToolContext(root=tmp_path)
    project = [ch.command for ch in c.checks()]
    assert project
    res = Verify().run({"commands": ["true"]}, c)
    assert res.is_error and "CHECKS FAILED" in res.content
    assert not c.is_verified
    assert [ch.command for ch in c.checks()][:len(project)] == project


def test_changes_invalidate_verification(ctx):
    Verify().run({"commands": ["true"]}, ctx)
    assert ctx.is_verified
    reg = default_registry()
    reg.execute(ToolCall("1", "write_file", {"path": "a.txt", "content": "x"}), ctx)
    assert not ctx.is_verified
    Verify().run({}, ctx)
    assert ctx.is_verified
    reg.execute(ToolCall("2", "bash", {"command": "touch b.txt"}), ctx)
    assert not ctx.is_verified


@pytest.mark.parametrize("cmd,writes", [
    ("echo x > f", True), ("sed -i '' s/a/b/ f", True), ("git checkout main", True), ("npm install", True),
    ("pytest -q 2>&1", False), ("ls -la", False), ("git status", False), ("python3 -m pytest", False),
])
def test_bash_write_detection(cmd, writes):
    assert bool(WRITES_FILES.search(cmd)) is writes


def test_verify_needs_permission_in_ask_mode(ctx):
    from anvil.permissions import Permissions
    ctx.permissions = Permissions("ask")
    r = default_registry().execute(ToolCall("1", "verify", {"commands": ["true"]}), ctx)
    assert r.is_error and "permission" in r.content


def test_integrity_flags_weakened_tests():
    from anvil.verify import is_test_path, test_integrity
    before = "def test_a():\n    assert f() == 1\n    assert g() == 2\n"
    assert test_integrity(before, before + "\ndef test_b():\n    assert h()\n") == []
    assert "skips" in test_integrity(before, "import pytest\n" + before.replace("    assert f", "    pytest.skip('x')\n    assert f"))[0]
    assert "fewer assertions" in test_integrity(before, "def test_a():\n    assert f() == 1\n")[0]
    assert test_integrity(before, None) == ["test file deleted"]
    assert test_integrity(None, "it.only('x', () => expect(1).toBe(1))")[0].startswith("skips")
    assert is_test_path("tests/x.py") and not is_test_path("src/contest.py")


def test_update_plan_accepts_loose_shapes_from_small_models(ctx):
    UpdatePlan().run({"steps": ["Read calc.py", {"step": "Fix add", "status": "In Progress"},
                                {"description": "Verify", "status": "todo"}, {"task": "x", "status": "completed"}]}, ctx)
    assert ctx.plan == [{"title": "Read calc.py", "status": "pending"}, {"title": "Fix add", "status": "in_progress"},
                        {"title": "Verify", "status": "pending"}, {"title": "x", "status": "done"}]
    with pytest.raises(ToolError, match='e.g. {"steps"'):
        UpdatePlan().run({"steps": [{"status": "pending"}]}, ctx)
    with pytest.raises(ToolError, match="must be a list"):
        UpdatePlan().run({"steps": "do it"}, ctx)


def test_verify_config_may_be_one_string(tmp_path):
    # BUGS.md #49: it was read as one command per letter
    from anvil.verify import configured_checks
    assert [c.command for c in configured_checks(tmp_path, {"verify": "pytest -q"})] == ["pytest -q"]


def test_nested_tests_are_detected(tmp_path):
    from anvil.verify import detect_checks
    (tmp_path / "tests" / "unit").mkdir(parents=True)
    (tmp_path / "tests" / "unit" / "test_x.py").write_text("")
    assert [c.name for c in detect_checks(tmp_path)] == ["pytest"]
