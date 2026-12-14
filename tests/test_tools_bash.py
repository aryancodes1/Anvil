from anvil.messages import ToolCall
from anvil.permissions import Permissions
from anvil.tools import default_registry
from anvil.tools.bash import Bash, split_cwd, wrap


def test_runs_and_reports_exit_code(ctx):
    r = Bash().run({"command": "echo hi; exit 3"}, ctx)
    assert r.content.startswith("hi") and "[exit code 3]" in r.content and r.is_error


def test_success_has_no_footer(ctx):
    r = Bash().run({"command": "echo ok"}, ctx)
    assert r.content == "ok" and not r.is_error


def test_stderr_is_captured(ctx):
    assert "oops" in Bash().run({"command": "echo oops >&2"}, ctx).content


def test_cwd_persists_between_calls(ctx):
    (ctx.root / "sub").mkdir()
    Bash().run({"command": "cd sub"}, ctx)
    assert ctx.cwd == (ctx.root / "sub").resolve()
    assert Bash().run({"command": "pwd"}, ctx).content.endswith("sub")


def test_timeout_kills_process(ctx):
    r = Bash().run({"command": "sleep 5", "timeout": 1}, ctx)
    assert r.is_error and "timed out" in r.content


def test_split_cwd():
    assert split_cwd("out\n__ANVIL_CWD__/tmp") == ("out", "/tmp")
    assert split_cwd("no marker") == ("no marker", None)
    assert "exit $__anvil_ec" in wrap("ls")


def test_permission_flow_through_registry(ctx):
    reg = default_registry()
    ctx.permissions = Permissions("readonly")
    assert not reg.execute(ToolCall("1", "bash", {"command": "ls"}), ctx).is_error
    denied = reg.execute(ToolCall("1", "bash", {"command": "touch x"}), ctx)
    assert denied.is_error and "read-only" in denied.content and not (ctx.root / "x").exists()
    ctx.permissions = Permissions("auto")
    assert "deny list" in reg.execute(ToolCall("1", "bash", {"command": "rm -rf /"}), ctx).content
