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
    assert provider.requests[0]["system"] == "SYS" and len(provider.requests[0]["tools"]) == 10


def test_tool_loop_edits_a_file(ctx):
    (ctx.root / "a.py").write_text("x = 1\n")
    script = [
        call("read_file", {"path": "a.py"}, id="1"),
        call("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}, id="2"),
        reply("changed x"),
    ]
    agent, provider, events = make(ctx, script, verify_rounds=0)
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
    assert "SUMMARY OF WORK" in final_request[0].content and "task" in final_request[0].content
    assert [m.role for m in final_request] == ["user", "assistant", "tool"]  # the latest step is kept whole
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


# ---------- verification gate ----------

def _project_with_test(root, passing=True):
    (root / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    expected = 4 if passing else 5
    (root / "test_calc.py").write_text(f"from calc import add\n\ndef test_add():\n    assert add(2, 2) == {expected}\n")


def test_gate_auto_runs_checks_and_passes(ctx):
    import sys
    from anvil.verify import Check
    _project_with_test(ctx.root)
    ctx.config_checks = [Check("pytest", f"{sys.executable} -m pytest -q -p no:cacheprovider")]
    script = [call("write_file", {"path": "notes.txt", "content": "x"}), reply("done")]
    agent, provider, events = make(ctx, script)
    assert agent.run("add notes") == "done"
    verify = [e for e in events if e.kind == "verify"]
    assert verify and verify[0].data["passed"] and verify[0].data["auto"]
    summary = [e for e in events if e.kind == "summary"][-1].data
    assert summary["verified"] is True and summary["changed"] == ["notes.txt"]
    assert len(provider.requests) == 2  # no extra round trip when checks pass


def test_gate_feeds_failures_back_until_fixed(ctx):
    import sys
    from anvil.verify import Check
    _project_with_test(ctx.root, passing=False)
    ctx.config_checks = [Check("pytest", f"{sys.executable} -m pytest -q -p no:cacheprovider")]
    script = [
        call("write_file", {"path": "notes.txt", "content": "x"}, id="1"),
        reply("all done"),  # gate runs pytest -> fails -> model is sent back
        call("read_file", {"path": "test_calc.py"}, id="2"),
        call("edit_file", {"path": "test_calc.py", "old_string": "== 5", "new_string": "== 4"}, id="3"),
        reply("fixed the wrong expectation in the test"),
    ]
    agent, provider, events = make(ctx, script)
    assert agent.run("task") == "fixed the wrong expectation in the test"
    sent_back = provider.requests[2]["messages"][-1]
    assert sent_back.role == "user" and "verification FAILED" in sent_back.content and "assert 4 == 5" in sent_back.content
    results = [e.data["passed"] for e in events if e.kind == "verify"]
    assert results == [False, True]
    assert [e for e in events if e.kind == "summary"][-1].data["verified"] is True


def test_gate_gives_up_after_cap(ctx):
    from anvil.verify import Check
    ctx.config_checks = [Check("always-fails", "exit 1")]
    script = [call("write_file", {"path": "a.txt", "content": "x"})] + [reply(f"done {i}") for i in range(5)]
    agent, provider, events = make(ctx, script, verify_rounds=2)
    agent.run("task")
    assert [e.data["passed"] for e in events if e.kind == "verify"] == [False, False]
    assert [e for e in events if e.kind == "summary"][-1].data["verified"] is False
    assert any("not verified" in e.data.get("text", "") for e in events if e.kind == "notice")


def test_gate_asks_for_a_test_when_none_detected(ctx):
    script = [call("write_file", {"path": "a.py", "content": "x = 1\n"}),
              reply("done"),
              call("verify", {"commands": ["true"]}, id="v"),
              reply("verified with a test")]
    agent, provider, events = make(ctx, script)
    assert agent.run("task") == "verified with a test"
    assert "no test command" in provider.requests[2]["messages"][-1].content
    assert [e for e in events if e.kind == "summary"][-1].data["verified"] is True


def test_no_gate_when_nothing_changed(ctx):
    from anvil.verify import Check
    ctx.config_checks = [Check("x", "exit 1")]
    agent, provider, events = make(ctx, [call("read_file", {"path": "x"}), reply("just reading")])
    assert agent.run("explain") == "just reading"
    assert not [e for e in events if e.kind == "verify"]
    assert [e for e in events if e.kind == "summary"][-1].data["verified"] is None


def test_plan_events(ctx):
    steps = [{"title": "a", "status": "done"}, {"title": "b", "status": "pending"}]
    agent, _, events = make(ctx, [call("update_plan", {"steps": steps}), reply("ok")])
    agent.run("plan it")
    assert [e.data["steps"] for e in events if e.kind == "plan"] == [steps]


def test_summary_warns_when_a_test_is_weakened(ctx):
    (ctx.root / "test_x.py").write_text("def test_x():\n    assert 1 == 1\n    assert 2 == 2\n")
    script = [call("read_file", {"path": "test_x.py"}, id="r"),
              call("edit_file", {"path": "test_x.py", "old_string": "    assert 2 == 2\n", "new_string": ""}, id="e"),
              reply("done")]
    agent, _, events = make(ctx, script, verify_rounds=0)
    agent.run("simplify test")
    summary = [e for e in events if e.kind == "summary"][-1].data
    assert "fewer assertions" in summary["test_warnings"]["test_x.py"][0]
    assert any("Check test_x.py" in e.data.get("text", "") for e in events if e.kind == "notice")


def test_request_too_large_compacts_and_retries(ctx):
    # BUGS.md #6: a Groq 413 over the per-minute token limit used to end the session
    from anvil.providers.base import ContextTooLarge

    class TooBigOnce(FakeProvider):
        def complete(self, system, messages, tools):
            if not getattr(self, "raised", False) and len(messages) > 1:
                self.raised = True
                raise ContextTooLarge("request too large (8000 tokens per minute)", limit=8000)
            return super().complete(system, messages, tools)

    provider = TooBigOnce([reply("summary of work"), reply("answer")])
    events = []
    agent = Agent(provider, default_registry(), ctx, "SYS", on_event=events.append,
                  messages=[Message("user", "old"), Message("assistant", "old reply")])
    assert agent.run("next") == "answer"
    assert agent.compact_limit == 4800
    assert any(e.kind == "compact" for e in events)
    assert len(provider.requests[0]["messages"][0].content) < 8000 * 4  # the summary request fits the limit


def test_single_request_too_large_is_reported(ctx):
    from anvil.providers.base import ContextTooLarge, ProviderError

    class AlwaysTooBig(FakeProvider):
        def complete(self, system, messages, tools):
            raise ContextTooLarge("request too large", limit=8000)

    agent = Agent(AlwaysTooBig(), default_registry(), ctx, "SYS")
    with pytest.raises(ProviderError, match="too big"):
        agent.run("x" * 100)


def test_summary_only_carries_a_plan_set_this_turn(ctx):
    # BUGS.md #21
    plan = {"steps": [{"title": "do it", "status": "done"}]}
    agent, _, events = make(ctx, [call("update_plan", plan), reply("one"), reply("two")])
    agent.run("first")
    agent.run("second")
    summaries = [e.data["plan"] for e in events if e.kind == "summary"]
    assert summaries[0] and summaries[1] == []


def test_stop_ends_the_turn_before_the_next_tool(ctx):
    # BUGS.md #8 (the agent side of the Stop button)
    agent, _, events = make(ctx, [call("bash", {"command": "touch x.txt"}), reply("not reached")])
    agent.on_event = lambda e: (events.append(e), agent.stop() if e.kind == "notice" else None)
    agent.stop_requested = False
    real = agent._run_tool

    def run_tool(c):
        agent.stop()
        return real(c)
    agent.provider.script.insert(0, call("bash", {"command": "echo hi"}, id="a"))
    agent._run_tool = run_tool
    assert agent.run("go") == "[stopped by the user]"
    assert not (ctx.root / "x.txt").exists()
    assert agent.messages[-1].role == "tool"  # the unanswered call got a result


def test_shell_write_that_cannot_be_undone_gets_a_notice(ctx):
    # BUGS.md #26, #30: a binary file is noticed, but its old content is not kept
    agent, _, events = make(ctx, [call("bash", {"command": "printf 'a\\0b' > data.bin"}), reply("done")], verify_rounds=0)
    agent.run("write data")
    assert any(e.kind == "notice" and "cannot restore" in e.data["text"] for e in events)
    agent2, _, events2 = make(ctx, [call("bash", {"command": "ls"}), reply("done")])
    agent2.run("list")
    assert not any(e.kind == "notice" and "cannot restore" in e.data.get("text", "") for e in events2)


def test_announces_next_step():
    from anvil.agent import announces_next_step
    assert announces_next_step("The bug is in calc.py. Let's read test_calc.py next.")
    assert announces_next_step("### Current Step: Read the file\n\n```bash\n\n```")
    assert announces_next_step("Now I will run the tests:")
    assert not announces_next_step("Fixed `add` in calc.py; test_calc.py passes and verify is green.")


def test_small_model_nudged_to_make_the_call(ctx):
    provider = FakeProvider([reply("Found it. Let me read calc.py now."), call("read_file", {"path": "f.txt"}),
                             reply("Done: it says hi.")])
    provider.nudge_unfinished = True
    (ctx.root / "f.txt").write_text("hi\n")
    agent = Agent(provider, default_registry(), ctx, "sys")
    assert agent.run("what does f.txt say?") == "Done: it says hi."
    assert any("made no tool call" in m.content for m in agent.messages if m.role == "user")


def test_nudges_are_capped_and_off_by_default(ctx):
    talk = [reply("Let's look again.") for _ in range(4)]
    provider = FakeProvider(list(talk))
    agent = Agent(provider, default_registry(), ctx, "sys")
    assert agent.run("hi") == "Let's look again."  # cloud models: never nudged
    provider = FakeProvider(list(talk))
    provider.nudge_unfinished = True
    agent = Agent(provider, default_registry(), ctx, "sys")
    agent.run("hi")
    assert sum("made no tool call" in m.content for m in agent.messages if m.role == "user") == 2


def test_nudge_shows_call_format_for_text_mode_models(ctx):
    provider = FakeProvider([reply("Let's run the verification now."), reply("All good.")])
    provider.nudge_unfinished = True
    provider.call_format_hint = 'Write it exactly like this: <tool_call>{"name": "TOOL_NAME", "arguments": {...}}</tool_call>'
    agent = Agent(provider, default_registry(), ctx, "sys")
    agent.run("check it")
    nudge = [m.content for m in agent.messages if m.role == "user" and "made no tool call" in m.content][0]
    assert '<tool_call>{"name": "verify"' in nudge


def test_script_that_writes_files_triggers_the_verification_gate(ctx):
    # BUGS.md #30: `python gen.py` looked harmless to the text guess, so the gate was skipped
    (ctx.root / "test_a.py").write_text("def test_a():\n    assert False\n")
    write = "python3 -c \"open('b.py', 'w').write('x = 1')\""
    agent, provider, events = make(ctx, [call("bash", {"command": write}), reply("done"), reply("gave up")], verify_rounds=1)
    agent.run("generate b.py")
    assert "verification FAILED" in provider.requests[2]["messages"][-1].content
    summary = [e for e in events if e.kind == "summary"][-1].data
    assert summary["changed"] == ["b.py"] and summary["verified"] is False


def test_compaction_carries_the_users_request_not_a_harness_message(ctx):
    # BUGS.md #31
    agent, _, _ = make(ctx, [reply("SUM"), reply("SUM2")])
    agent.messages = [Message("user", "REAL TASK"), Message("assistant", "x" * 200_000),
                      Message("user", "Automatic verification FAILED: test_a", request="")]
    assert agent.compact()
    text = agent.messages[0].content
    assert "most recent request was:\nREAL TASK" in text and "verification FAILED: test_a" in text
    agent.messages.append(Message("assistant", "y" * 200_000))
    agent.compact()  # a second compaction still knows the request, and does not nest the first
    assert "most recent request was:\nREAL TASK\n" in agent.messages[0].content
    assert agent.messages[0].content.count("This session was compacted") == 1


def test_compaction_without_a_summary_keeps_the_history(ctx):
    # BUGS.md #31
    agent, _, events = make(ctx, [reply("  ")])
    agent.messages = [Message("user", "t"), Message("assistant", "a"), Message("assistant", "b")]
    assert agent.compact() is False and len(agent.messages) == 3
    assert any("no summary" in e.data.get("text", "") for e in events)


def test_compact_limit_follows_the_model(ctx):
    # BUGS.md #32, #42: a small window lowers the limit; another model does not inherit it
    from conftest import FakeProvider as FP

    class Small(FP):
        context_window = 10_000

    agent, big, _ = make(ctx, [])
    assert agent.compact_limit == 120_000
    agent._limits[big.label] = 4800
    assert agent.compact_limit == 4800
    agent.provider = Small(model="small")
    assert agent.compact_limit == 6000


def test_error_mid_tools_leaves_a_valid_history(ctx):
    # BUGS.md #34: the call stayed unanswered, so every later request was rejected by the API
    agent, _, _ = make(ctx, [call("glob", {"pattern": "*"}), reply("ok")])
    agent._run_tool = lambda c: 1 / 0
    with pytest.raises(ZeroDivisionError):
        agent.run("go")
    assert agent.messages[-1].role == "tool" and agent.messages[-1].is_error


def test_non_utf8_file_does_not_poison_the_session(ctx, tmp_path):
    # BUGS.md #33
    (ctx.root / "old.txt").write_bytes(b"caf\xe9\n")
    session = Session(tmp_path / "s", "x")
    agent, provider, _ = make(ctx, [call("read_file", {"path": "old.txt"}), reply("half \ud83d")], session=session)
    agent.run("read it")
    for m in agent.messages:
        m.content.encode("utf-8")
    assert "caf\ufffd" in agent.messages[2].content and len(session.load()) == 4


def test_stop_ends_a_rate_limit_wait(ctx):
    # BUGS.md #35
    from anvil.providers.base import TurnStopped

    class Waiting(FakeProvider):
        def complete(self, system, messages, tools):
            agent.stop()
            self._wait(600)

    provider = Waiting()
    agent = Agent(provider, default_registry(), ctx, "SYS")
    assert agent.run("go") == "[stopped by the user]"
    provider.should_stop = lambda: True
    with pytest.raises(TurnStopped):
        provider._check_stop()


def test_rerunning_a_test_after_an_edit_is_not_called_a_loop(ctx):
    # BUGS.md #49
    script = []
    for i in range(4):
        script += [call("bash", {"command": "echo test"}, id=f"t{i}"),
                   call("write_file", {"path": f"f{i}.txt", "content": "x"}, id=f"w{i}")]
    agent, _, events = make(ctx, script + [reply("ok")], verify_rounds=0)
    agent.run("fix")
    assert not any("not making progress" in e.data["content"] for e in events if e.kind == "tool_end")
