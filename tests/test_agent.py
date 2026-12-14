import pytest
from conftest import FakeProvider, call, reply

from anvil.agent import Agent
from anvil.context import ContextManager
from anvil.messages import STOP_MAX, STOP_REFUSAL, Message, Response, Usage
from anvil.session import Session
from anvil.tools import default_registry


def make(ctx, script, **kw):
    provider = FakeProvider(script)
    events = []
    agent = Agent(provider, default_registry(), ctx, "SYS", on_event=events.append, **kw)
    return agent, provider, events


def test_plain_answer(ctx):
    agent, provider, _ = make(ctx, [reply("hello")])
    assert agent.run("hi") == "hello"
    assert provider.requests[0]["system"] == "SYS" and len(provider.requests[0]["tools"]) == 8


def test_tool_loop_edits_a_file(ctx):
    (ctx.root / "a.py").write_text("x = 1\n")
    script = [
        call("read_file", {"path": "a.py"}, id="1"),
        call("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}, id="2"),
        reply("changed x"),
    ]
    agent, provider, events = make(ctx, script)
    assert agent.run("set x to 2") == "changed x"
    assert (ctx.root / "a.py").read_text() == "x = 2\n"
    roles = [m.role for m in agent.messages]
    assert roles == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert [e.kind for e in events].count("tool_start") == 2
    # the tool result was sent back on the next call
    assert provider.requests[1]["messages"][-1].tool_call_id == "1"


def test_tool_errors_are_returned_not_raised(ctx):
    agent, provider, _ = make(ctx, [call("read_file", {"path": "missing"}), reply("ok")])
    agent.run("read it")
    tool_msg = agent.messages[2]
    assert tool_msg.is_error and "not found" in tool_msg.content


def test_repeat_detection(ctx):
    script = [call("grep", {"pattern": "zzz"}, id=str(i)) for i in range(3)] + [reply("gave up")]
    agent, _, _ = make(ctx, script)
    agent.run("find zzz")
    assert "not making progress" in agent.messages[-2].content


def test_max_steps(ctx):
    script = [call("glob", {"pattern": f"*{i}"}, id=str(i)) for i in range(10)]
    agent, _, events = make(ctx, script, max_steps=3)
    assert "stopped after 3 steps" in agent.run("loop")


def test_refusal_closes_pending_calls(ctx):
    refusal = Response(Message("assistant", "", tool_calls=[]), Usage(), STOP_REFUSAL)
    agent, _, events = make(ctx, [refusal])
    assert "declined" in agent.run("bad")
    assert any(e.kind == "notice" for e in events)


def test_max_tokens_asks_to_continue(ctx):
    cut = Response(Message("assistant", "part one"), Usage(), STOP_MAX)
    agent, provider, _ = make(ctx, [cut, reply("part two")])
    assert agent.run("write") == "part two"
    assert "cut off" in provider.requests[1]["messages"][-1].content


def test_compaction_replaces_history(ctx, tmp_path):
    session = Session(tmp_path / "sessions", "s")
    big = Usage(input_tokens=500)
    script = [
        Response(call("glob", {"pattern": "*"}).message, big, "tool_use"),
        reply("SUMMARY OF WORK"),  # the compaction call
        reply("finished"),
    ]
    agent, provider, events = make(ctx, script, context=ContextManager(compact_at_tokens=100), session=session)
    assert agent.run("task") == "finished"
    assert any(e.kind == "compact" for e in events)
    assert provider.requests[1]["tools"] == []  # summarizer gets no tools
    final_request = provider.requests[2]["messages"]
    assert len(final_request) == 1 and "SUMMARY OF WORK" in final_request[0].content
    assert [m.content for m in session.load()][-1] == "finished"


def test_interrupt_closes_tool_calls(ctx):
    class Boom(FakeProvider):
        def complete(self, system, messages, tools):
            if len(self.requests) == 1:
                raise KeyboardInterrupt
            return super().complete(system, messages, tools)

    provider = Boom([call("glob", {"pattern": "*"})])
    agent = Agent(provider, default_registry(), ctx, "SYS")
    with pytest.raises(KeyboardInterrupt):
        agent.run("go")
    # history ends with tool results, so the next request is valid
    assert agent.messages[-1].role == "tool"


def test_session_persists_messages(ctx, tmp_path):
    session = Session(tmp_path / "s", "x")
    agent, _, _ = make(ctx, [reply("hey")], session=session)
    agent.run("hi")
    assert [m.role for m in session.load()] == ["user", "assistant"]
