import pytest

from anvil.messages import ToolCall
from anvil.tools import default_registry
from anvil.tools.base import ToolError
from anvil.tools.files import EditFile, ReadFile, WriteFile, apply_edit


def run(tool, args, ctx):
    return tool.run(args, ctx)


def test_read_numbers_lines_and_pages(ctx):
    (ctx.root / "a.txt").write_text("\n".join(f"line{i}" for i in range(1, 11)))
    out = run(ReadFile(), {"path": "a.txt", "offset": 3, "limit": 2}, ctx).content
    assert "     3\tline3" in out and "     4\tline4" in out and "line5" not in out
    assert "continue with offset=5" in out


def test_read_errors(ctx):
    with pytest.raises(ToolError):
        run(ReadFile(), {"path": "missing.txt"}, ctx)
    (ctx.root / "bin").write_bytes(b"\x00\x01\x02")
    with pytest.raises(ToolError, match="binary"):
        run(ReadFile(), {"path": "bin"}, ctx)
    (ctx.root / "d").mkdir()
    with pytest.raises(ToolError, match="directory"):
        run(ReadFile(), {"path": "d"}, ctx)


def test_long_lines_are_cut(ctx):
    (ctx.root / "long.txt").write_text("x" * 5000)
    assert "chars cut" in run(ReadFile(), {"path": "long.txt"}, ctx).content


def test_write_new_file_and_refuse_unread_overwrite(ctx):
    res = run(WriteFile(), {"path": "sub/new.py", "content": "print(1)\n"}, ctx)
    assert "created" in res.content and (ctx.root / "sub/new.py").read_text() == "print(1)\n"
    (ctx.root / "old.py").write_text("keep")
    with pytest.raises(ToolError, match="Read it first"):
        run(WriteFile(), {"path": "old.py", "content": "x"}, ctx)
    run(ReadFile(), {"path": "old.py"}, ctx)
    assert "updated" in run(WriteFile(), {"path": "old.py", "content": "x"}, ctx).content


def test_write_outside_root_refused(ctx, tmp_path_factory):
    outside = tmp_path_factory.mktemp("elsewhere") / "x.txt"
    with pytest.raises(ToolError, match="outside the project root"):
        run(WriteFile(), {"path": str(outside), "content": "x"}, ctx)


def test_edit_requires_read_and_fresh(ctx):
    p = ctx.root / "m.py"
    p.write_text("a = 1\nb = 2\n")
    with pytest.raises(ToolError, match="before editing"):
        run(EditFile(), {"path": "m.py", "old_string": "a = 1", "new_string": "a = 3"}, ctx)
    run(ReadFile(), {"path": "m.py"}, ctx)
    p.write_text("a = 1\nb = 99\n")  # changed by someone else
    with pytest.raises(ToolError, match="changed on disk"):
        run(EditFile(), {"path": "m.py", "old_string": "a = 1", "new_string": "a = 3"}, ctx)


def test_edit_exact_and_diff(ctx):
    p = ctx.root / "m.py"
    p.write_text("a = 1\nb = 2\n")
    run(ReadFile(), {"path": "m.py"}, ctx)
    res = run(EditFile(), {"path": "m.py", "old_string": "b = 2", "new_string": "b = 3"}, ctx)
    assert p.read_text() == "a = 1\nb = 3\n"
    assert "-b = 2" in res.content and "+b = 3" in res.content
    # a second edit works without re-reading, since our own write is tracked
    run(EditFile(), {"path": "m.py", "old_string": "a = 1", "new_string": "a = 0"}, ctx)
    assert p.read_text() == "a = 0\nb = 3\n"


def test_apply_edit_ambiguous_and_replace_all():
    text = "x = 1\nx = 1\n"
    with pytest.raises(ToolError, match="matches 2 places .lines 1, 2"):
        apply_edit(text, "x = 1", "x = 2")
    assert apply_edit(text, "x = 1", "x = 2", replace_all=True)[0] == "x = 2\nx = 2\n"


def test_apply_edit_whitespace_tolerant_with_reindent():
    text = "def f():\n    if a:\n        return 1\n    return 2\n"
    old = "if a:\n    return 1"  # model dropped the indentation
    new = "if a:\n    return 10"
    out, how = apply_edit(text, old, new)
    assert out == "def f():\n    if a:\n        return 10\n    return 2\n"
    assert "whitespace" in how


def test_apply_edit_not_found_hint():
    with pytest.raises(ToolError, match="line.s. 2"):
        apply_edit("a\nfoo bar\n", "foo bar\nnot here", "x")
    with pytest.raises(ToolError, match="identical"):
        apply_edit("a", "a", "a")
    with pytest.raises(ToolError, match="empty"):
        apply_edit("a", "", "b")


def test_edit_preserves_crlf(ctx):
    p = ctx.root / "w.txt"
    p.write_bytes(b"one\r\ntwo\r\n")
    run(ReadFile(), {"path": "w.txt"}, ctx)
    run(EditFile(), {"path": "w.txt", "old_string": "two", "new_string": "2"}, ctx)
    assert p.read_bytes() == b"one\r\n2\r\n"


def test_undo_restores_edits_and_removes_created_files(ctx):
    p = ctx.root / "u.txt"
    p.write_text("v1")
    run(ReadFile(), {"path": "u.txt"}, ctx)
    run(EditFile(), {"path": "u.txt", "old_string": "v1", "new_string": "v2"}, ctx)
    run(WriteFile(), {"path": "new.txt", "content": "n"}, ctx)
    assert ctx.file_state.undo().endswith("new.txt") and not (ctx.root / "new.txt").exists()
    ctx.file_state.undo()
    assert p.read_text() == "v1"
    assert ctx.file_state.undo() is None


def test_registry_validates_and_reports_errors(ctx):
    reg = default_registry()
    assert reg.execute(ToolCall("1", "nope", {}), ctx).is_error
    assert "missing required" in reg.execute(ToolCall("1", "read_file", {}), ctx).content
    assert "must be integer" in reg.execute(ToolCall("1", "read_file", {"path": "x", "offset": "3"}), ctx).content
    assert "could not parse" in reg.execute(ToolCall("1", "bash", {}, parse_error="bad json"), ctx).content
    r = reg.execute(ToolCall("1", "read_file", {"path": "missing"}), ctx)
    assert r.is_error and "not found" in r.content


def test_registry_truncates_and_spills(ctx):
    ctx.output_limit = 200
    (ctx.root / "big.txt").write_text("\n".join(f"line {i}" for i in range(500)))
    r = default_registry().execute(ToolCall("1", "read_file", {"path": "big.txt", "limit": 500}), ctx)
    assert "chars omitted" in r.content and "full output saved to" in r.content
    assert list((ctx.state_dir / "spill").iterdir())


def test_fuzzy_edit_does_not_add_a_blank_line():
    # BUGS.md #10
    assert apply_edit("a\nb  \nc\n", "b\n", "B\n")[0] == "a\nB\nc\n"
    assert apply_edit("def f():\n    x = 1\n    y = 2\n", "x = 1  \ny = 2\n", "x = 10\ny = 20\n")[0] == \
        "def f():\n    x = 10\n    y = 20\n"


def _run(ctx, name, **args):
    from anvil.messages import ToolCall
    from anvil.tools import default_registry
    return default_registry().execute(ToolCall("1", name, args), ctx)


def test_undo_works_on_crlf_files(ctx):
    # BUGS.md #37: the undo check read the file with newline translation, so it always saw "a later edit"
    p = ctx.root / "w.txt"
    p.write_bytes(b"one\r\ntwo\r\n")
    _run(ctx, "read_file", path="w.txt")
    assert not _run(ctx, "edit_file", path="w.txt", old_string="one", new_string="1").is_error
    ctx.file_state.undo()
    assert p.read_bytes() == b"one\r\ntwo\r\n"


@pytest.mark.parametrize("before,old,new,after", [
    (b"one\r\ntwo\nthree\n", "three", "3", b"one\r\ntwo\n3\n"),
    (b"a\r\nb\r\nc\nd\r\n", "b\nc", "b\nx\nc", b"a\r\nb\r\nx\r\nc\nd\r\n"),
    (b"a\nb\r\nc", "c", "z", b"a\nb\r\nz"),
    (b"a\r\nb", "b", "z", b"a\r\nz"),
])
def test_edit_keeps_the_line_endings_of_untouched_lines(ctx, before, old, new, after):
    # BUGS.md #37
    p = ctx.root / "m.txt"
    p.write_bytes(before)
    _run(ctx, "read_file", path="m.txt")
    assert not _run(ctx, "edit_file", path="m.txt", old_string=old, new_string=new).is_error
    assert p.read_bytes() == after


def test_failed_write_leaves_the_file_alone(ctx):
    # BUGS.md #38: the file was opened (and emptied) before the text was encoded
    p = ctx.root / "a.txt"
    p.write_text("precious")
    _run(ctx, "read_file", path="a.txt")
    assert _run(ctx, "write_file", path="a.txt", content="half an emoji \ud83d").is_error
    assert p.read_text() == "precious"


@pytest.mark.parametrize("path", [".git/hooks/pre-commit", ".GIT/config", "sub/.git/config", ".anvil/config.json"])
def test_agent_cannot_write_files_that_run_later(ctx, path):
    # BUGS.md #44
    r = _run(ctx, "write_file", path=path, content="x")
    assert r.is_error and "refusing" in r.content and not (ctx.root / path).exists()


def test_line_numbers_match_the_editor(ctx):
    # BUGS.md #49: a form feed or U+2028 is not a line break
    (ctx.root / "f.py").write_text("a\x0c\nb = '\u2028'\nc\n", encoding="utf-8")
    assert "     3\tc" in _run(ctx, "read_file", path="f.py").content
    assert "f.py:3: c" in _run(ctx, "grep", pattern="^c$").content


def test_wrong_argument_types_are_an_error_result(ctx):
    # BUGS.md #34: summary() ran before validation and raised
    from anvil.tools import default_registry
    assert _run(ctx, "write_file", path="a", content=5).is_error
    assert not _run(ctx, "verify", commands=[1]).content.startswith("permission")
    assert "5" in default_registry().tools["write_file"].describe({"path": "a", "content": 5})


def test_fuzzy_edit_reindents_when_old_string_starts_with_a_blank_line(ctx):
    # BUGS.md #49
    from anvil.tools.files import apply_edit
    out, _ = apply_edit("class A:\n\n    def f(self):\n        pass\n", "\ndef f(self):\n    pass", "\ndef g(self):\n    return 1")
    assert out == "class A:\n\n    def g(self):\n        return 1\n"
