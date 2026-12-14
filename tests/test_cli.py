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
