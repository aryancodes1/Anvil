from anvil.context import ContextManager, estimate_tokens, render_transcript, truncate_output
from anvil.messages import Message, ToolCall


def test_estimate_tokens():
    assert estimate_tokens("") == 0 and estimate_tokens("abcd") == 1 and estimate_tokens("abcde") == 2


def test_truncate_keeps_head_and_tail(tmp_path):
    text = "H" * 100 + "M" * 1000 + "T" * 100
    out = truncate_output(text, 200, tmp_path)
    assert out.startswith("H" * 100) and out.endswith("T" * 80)
    assert "chars omitted" in out
    spill = next(tmp_path.iterdir())
    assert spill.read_text() == text and str(spill) in out


def test_truncate_noop_when_short():
    assert truncate_output("short", 100) == "short"


def test_should_compact_uses_real_tokens_or_estimate():
    cm = ContextManager(compact_at_tokens=1000)
    msgs = [Message("user", "a"), Message("assistant", "b"), Message("user", "c")]
    assert not cm.should_compact(msgs, last_prompt_tokens=10)
    assert cm.should_compact(msgs, last_prompt_tokens=5000)
    big = [Message("user", "x" * 8000), Message("assistant", "y"), Message("user", "z")]
    assert cm.should_compact(big)
    assert not cm.should_compact([Message("user", "x" * 8000)])  # nothing to compact yet


def test_compacted_history_carries_summary_and_last_request():
    cm = ContextManager()
    msgs = [Message("user", "first"), Message("assistant", "ok"), Message("user", "add tests")]
    out = cm.compacted_history("SUMMARY", msgs)
    assert len(out) == 1 and out[0].role == "user"
    assert "SUMMARY" in out[0].content and "add tests" in out[0].content


def test_render_transcript_clips_tool_output():
    msgs = [Message("user", "go"), Message("assistant", "", tool_calls=[ToolCall("1", "bash", {"command": "ls"})]),
            Message("tool", "z" * 5000, tool_call_id="1", is_error=True)]
    out = render_transcript(msgs)
    assert "[tool call] bash" in out and "(error)" in out and "[clipped]" in out and len(out) < 3000
