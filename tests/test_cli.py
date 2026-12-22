import io

from conftest import FakeProvider, call, reply

from anvil.cli import App, build_parser, main


def make_app(tmp_path, script, argv=(), inputs=()):
    args = build_parser().parse_args(["-C", str(tmp_path), "--no-color", *argv])
    provider = FakeProvider(script)
    answers = iter(inputs)
    out = io.StringIO()

    def factory(spec, **kw):
        provider.on_text = kw.get("on_text")
        provider.spec = spec
        return provider

    app = App(args, out=out, input_fn=lambda prompt: next(answers), provider_factory=factory)
    return app, provider, out


def test_parser_defaults():
    a = build_parser().parse_args([])
    assert a.prompt is None and a.mode is None and a.cwd == "."
    assert build_parser().parse_args(["--resume"]).resume == "last"


def test_one_shot_task_runs_tools(tmp_path):
    (tmp_path / "f.txt").write_text("hello")
    app, provider, out = make_app(tmp_path, [call("read_file", {"path": "f.txt"}), reply("it says hello")],
                                  ["--mode", "auto"])
    assert app.run_task("what does f.txt say") == "it says hello"
    text = out.getvalue()
    assert "● read_file f.txt" in text and "indexed" in text


def test_permission_prompt_in_ask_mode(tmp_path):
    script = [call("write_file", {"path": "new.txt", "content": "x"}), reply("done")]
    app, _, out = make_app(tmp_path, script, ["--mode", "ask"], inputs=["n"])
    app.run_task("make a file")
    assert not (tmp_path / "new.txt").exists()
    assert "user declined" in app.agent.messages[2].content


def test_slash_commands(tmp_path):
    app, provider, out = make_app(tmp_path, [])
    assert app.command("/mode readonly") and app.permissions.mode == "readonly"
    app.command("/cost")
    app.command("/undo")
    app.command("/bogus")
    app.command("/help")
    text = out.getvalue()
    assert "mode: readonly" in text and "nothing to undo" in text and "unknown command" in text and "/model" in text
    assert app.command("/exit") is False


def test_model_switch(tmp_path):
    app, provider, out = make_app(tmp_path, [])
    app.command("/model groq:openai/gpt-oss-120b")
    assert provider.spec == "groq:openai/gpt-oss-120b"


def test_repl_loop_and_resume(tmp_path):
    app, provider, out = make_app(tmp_path, [reply("first answer")], inputs=["hello", "/exit"])
    assert app.repl() == 0
    resumed, _, out2 = make_app(tmp_path, [], ["--resume"])
    assert [m.content for m in resumed.agent.messages] == ["hello", "first answer"]
    assert "resumed session" in out2.getvalue()


def test_provider_errors_keep_session_alive(tmp_path):
    class Failing(FakeProvider):
        def complete(self, *a):
            raise ConnectionError("network down")

    args = build_parser().parse_args(["-C", str(tmp_path), "--no-color"])
    out = io.StringIO()
    app = App(args, out=out, input_fn=lambda p: "", provider_factory=lambda spec, **kw: Failing())
    assert app.run_task("hi") == ""
    assert "network down" in out.getvalue()


def test_main_version(capsys):
    try:
        main(["--version"])
    except SystemExit as e:
        assert e.code == 0
    assert "anvil" in capsys.readouterr().out


def test_notices_start_on_a_new_line_after_streamed_text(tmp_path):
    # BUGS.md #18
    class Streaming(FakeProvider):
        def complete(self, system, messages, tools):
            if len(messages) == 1:
                self.on_text("Editing.")
                return call("write_file", {"path": "calc.py", "content": "x = 1\n"}, text="Editing.")
            self.on_text("All tests now pass.")
            return reply("All tests now pass.")

    args = build_parser().parse_args(["-C", str(tmp_path), "--no-color", "--mode", "auto"])
    out = io.StringIO()
    p = Streaming()
    app = App(args, out=out, input_fn=lambda prompt: "", provider_factory=lambda spec, **kw: (setattr(p, "on_text", kw.get("on_text")), p)[1])
    app.agent.verify_rounds = 0
    app.run_task("fix it")
    text = out.getvalue()
    assert "All tests now pass.\n· changed: calc.py" in text and "pass.·" not in text


def test_one_shot_exits_non_zero_on_error(tmp_path, monkeypatch):
    # BUGS.md #19
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("anvil.cli.load_env", lambda root: None)
    assert main(["-C", str(tmp_path), "--no-color", "-m", "openai", "-p", "hi"]) == 1


def test_clear_resets_plan_and_learned_checks(tmp_path):
    # BUGS.md #21
    from anvil.verify import Check
    app, _, _ = make_app(tmp_path, [])
    app.ctx.plan = [{"title": "old", "status": "done"}]
    app.ctx.learned_checks = [Check("true", "true")]
    app.command("/clear")
    assert app.ctx.plan == [] and app.ctx.learned_checks == []


def test_undo_refuses_after_a_later_edit(tmp_path):
    # BUGS.md #12
    (tmp_path / "f.txt").write_text("v1\n")
    script = [call("read_file", {"path": "f.txt"}, id="r"),
              call("edit_file", {"path": "f.txt", "old_string": "v1", "new_string": "v2"}, id="e"), reply("ok")]
    app, _, out = make_app(tmp_path, script, ["--mode", "auto"])
    app.agent.verify_rounds = 0
    app.run_task("edit")
    (tmp_path / "f.txt").write_text("user work\n")
    app.command("/undo")
    assert (tmp_path / "f.txt").read_text() == "user work\n" and "changed after" in out.getvalue()


def test_web_flag_parses():
    from anvil.cli import build_parser
    args = build_parser().parse_args(["--ui", "--web"])
    assert args.ui and args.web
    assert build_parser().parse_args([]).web is False


def test_project_config_cannot_turn_approvals_off(tmp_path):
    # BUGS.md #29
    (tmp_path / ".anvil").mkdir()
    cfg = tmp_path / ".anvil" / "config.json"
    cfg.write_text('{"mode": "auto", "max_steps": 7}')
    app, _, out = make_app(tmp_path, [])
    assert app.permissions.mode == "ask" and app.agent.max_steps == 7 and "ignored" in out.getvalue()
    assert make_app(tmp_path, [], ["--mode", "auto"])[0].permissions.mode == "auto"  # the user's own choice
    cfg.write_text('{"mode": "readonly"}')
    assert make_app(tmp_path, [])[0].permissions.mode == "readonly"  # stricter is fine
    for bad in ("[1]", "{oops", '{"mode": "yolo"}'):
        cfg.write_text(bad)
        assert make_app(tmp_path, [])[0].permissions.mode == "ask"


def test_failing_slash_command_does_not_end_the_session(tmp_path):
    # BUGS.md #49: /compact with no network ended the REPL with a traceback
    app, _, out = make_app(tmp_path, [], inputs=["/compact", "/cost", "/exit"])
    app.agent.messages = [None] * 3
    app.agent.compact = lambda: (_ for _ in ()).throw(ConnectionError("offline"))
    assert app.repl() == 0 and "offline" in out.getvalue()
