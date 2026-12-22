import os
import signal
import subprocess
import threading
import time

import pytest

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


def _alive(marker):
    return subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True).stdout.split()


def test_ctrl_c_kills_the_command(ctx):
    # BUGS.md #35: it runs in its own session, so the terminal's Ctrl-C never reached it
    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # ignored when pytest runs in the background
    threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    try:
        with pytest.raises(KeyboardInterrupt):
            Bash().run({"command": "sleep 41.4142"}, ctx)
    finally:
        signal.signal(signal.SIGINT, before)
    time.sleep(0.2)
    assert not _alive("sleep 41.4142")


def test_stop_kills_the_command(ctx):
    # BUGS.md #35
    ctx.should_stop = lambda: True
    start = time.monotonic()
    r = Bash().run({"command": "sleep 42.4242"}, ctx)
    assert r.is_error and "stopped by the user" in r.content and time.monotonic() - start < 5
    assert not _alive("sleep 42.4242")


def test_huge_output_is_bounded_and_keeps_both_ends(ctx):
    # BUGS.md #36
    r = Bash().run({"command": "echo first; head -c 30000000 /dev/zero | tr '\\0' a; echo; echo last"}, ctx)
    assert len(r.content) < 5_000_000
    assert r.content.startswith("first") and r.content.endswith("last") and "bytes of output dropped" in r.content


def test_background_child_holding_the_pipe_does_not_block(ctx):
    # BUGS.md #36: `server &` without a redirect used to run into the full timeout
    start = time.monotonic()
    r = Bash().run({"command": "sleep 6.6262 & echo started"}, ctx)
    assert r.content == "started" and time.monotonic() - start < 5
    subprocess.run(["pkill", "-f", "sleep 6.6262"])


def test_shell_changes_can_be_undone(ctx):
    # BUGS.md #30: edit, create and delete, each restored exactly
    (ctx.root / "a.txt").write_bytes(b"one\r\ncaf\xe9\n")
    (ctx.root / "gone.txt").write_text("bye\n")
    cmd = "python3 -c \"import os; open('a.txt','w').write('two'); open('new.txt','w').write('n'); os.remove('gone.txt')\""
    Bash().run({"command": cmd}, ctx)
    assert len(ctx.file_state.checkpoints) == 3 and not ctx.untracked_writes
    while ctx.file_state.undo():
        pass
    assert (ctx.root / "a.txt").read_bytes() == b"one\r\ncaf\xe9\n"
    assert (ctx.root / "gone.txt").read_text() == "bye\n" and not (ctx.root / "new.txt").exists()


def test_undo_of_a_shell_change_respects_later_user_work(ctx):
    from anvil.tools.base import ToolError
    (ctx.root / "a.txt").write_text("one")
    Bash().run({"command": "echo two > a.txt"}, ctx)
    (ctx.root / "a.txt").write_text("mine")
    with pytest.raises(ToolError, match="changed after"):
        ctx.file_state.undo()
    assert (ctx.root / "a.txt").read_text() == "mine"


def test_command_that_changes_nothing_leaves_no_trace(ctx):
    (ctx.root / "a.txt").write_text("one")
    Bash().run({"command": "python3 -c 'print(1)'"}, ctx)
    assert ctx.file_state.changes == 0 and not ctx.file_state.checkpoints


def test_git_checkout_is_not_offered_for_undo(ctx):
    git = "git -c user.name=t -c user.email=t@t "
    subprocess.run(f"git init -q . && echo 1 > a.txt && git add . && {git} commit -qm 1 && echo 2 > a.txt && {git} commit -qam 2",
                   shell=True, cwd=ctx.root, check=True)
    Bash().run({"command": "git checkout -q HEAD~1"}, ctx)
    assert ctx.file_state.changes and not ctx.file_state.checkpoints and ctx.untracked_writes


def test_keys_loaded_by_anvil_are_hidden_from_commands(ctx, monkeypatch):
    # BUGS.md #43
    import anvil.env as env
    monkeypatch.setattr(env, "_loaded_keys", set())
    monkeypatch.setenv("GROQ_API_KEY", "exported-by-user")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (ctx.root / ".env").write_text("OPENAI_API_KEY=sk-from-dotenv\n")
    env.load_env(ctx.root, home=ctx.root / "nohome")
    try:
        out = Bash().run({"command": "printenv"}, ctx).content
        assert os.environ["OPENAI_API_KEY"] == "sk-from-dotenv" and "sk-from-dotenv" not in out
        assert "exported-by-user" in out  # the user's own shell environment is left alone
    finally:
        os.environ.pop("OPENAI_API_KEY", None)
