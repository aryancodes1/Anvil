import subprocess

from anvil.cost import CostTracker
from anvil.messages import Message, ToolCall, Usage
from anvil.prompts import build_system_prompt, project_instructions
from anvil.session import Session, repair


def test_session_append_load_and_latest(tmp_path):
    s = Session(tmp_path, "s1")
    s.append(Message("user", "hi"))
    s.append(Message("assistant", "yo", raw=[{"type": "text", "text": "yo"}], provider="anthropic"))
    loaded = Session(tmp_path, "s1").load()
    assert [m.content for m in loaded] == ["hi", "yo"] and loaded[1].raw == [{"type": "text", "text": "yo"}]
    assert Session.latest(tmp_path) == "s1"
    assert Session.latest(tmp_path / "none") is None


def test_session_compaction_boundary_and_torn_line(tmp_path):
    s = Session(tmp_path, "s2")
    s.append(Message("user", "old"))
    s.mark_compacted()
    s.append(Message("user", "summary"))
    with s.path.open("a") as f:
        f.write('{"role": "assist')  # crash mid-write
    assert [m.content for m in s.load()] == ["summary"]


def test_repair_closes_dangling_tool_calls():
    msgs = [Message("user", "go"),
            Message("assistant", "", tool_calls=[ToolCall("a", "bash", {}), ToolCall("b", "bash", {})]),
            Message("tool", "ok", tool_call_id="a")]
    fixed = repair(msgs)
    assert fixed[-1].tool_call_id == "b" and fixed[-1].is_error


def test_cost_tracker():
    c = CostTracker({"m": (1.0, 2.0, 0.1, 1.25)})
    c.record("m", Usage(1_000_000, 1_000_000, 1_000_000, 0))
    assert round(c.dollars, 4) == 3.1 and "$3.1000" in c.report()
    c.record("unknown", Usage(5, 5))
    assert not c.priced and "partial" in c.report() and c.calls == 2


def test_prompt_includes_env_overview_and_instructions(tmp_path):
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    (tmp_path / "AGENTS.md").write_text("Use pnpm, not npm.")
    (tmp_path / "CLAUDE.md").write_text("@AGENTS.md")  # pointer files are not duplicated
    p = build_system_prompt(tmp_path, overview="3 files", date="2026-12-14")
    assert "Use pnpm" in p and "3 files" in p and "2026-12-14" in p and "Git branch: main" in p
    assert "--- CLAUDE.md ---" not in p


def test_instructions_are_capped(tmp_path):
    (tmp_path / "AGENTS.md").write_text("x" * 50_000)
    assert project_instructions(tmp_path).endswith("[... truncated]")


def test_cost_has_no_dollar_figure_before_a_priced_call():
    # BUGS.md #20
    c = CostTracker({"m": (1.0, 2.0, 0.1, 1.25)})
    assert "$" not in c.report()
    c.record("unknown", Usage(5, 5))
    assert "$" not in c.report()
    c.record("m", Usage(1_000_000, 0))
    assert "$1.0000" in c.report() and "partial" in c.report()
