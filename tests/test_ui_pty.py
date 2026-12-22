import base64
import json
import threading
import time
import urllib.request

import pytest

from anvil.ui import pty_term
from anvil.ui.pty_term import Terminal, Terminals

pytestmark = pytest.mark.skipif(not pty_term.available(), reason="needs a POSIX pty")
SH = ["/bin/sh"]


def read_until(term, text, timeout=10, offset=0):
    """All output from `offset` until `text` shows up; the output and the end offset."""
    out, end = b"", offset
    deadline = time.time() + timeout
    while time.time() < deadline:
        data, end = term.read(end, 0.2)
        out += data
        if text.encode() in out:
            return out.decode(errors="replace"), end
    raise AssertionError(f"{text!r} never came; got {out.decode(errors='replace')!r}")


@pytest.fixture
def term(tmp_path):
    t = Terminal(tmp_path, 100, 30, shell=SH)
    yield t
    t.close()


def test_programs_see_a_tty_with_colors_in_the_folder(term, tmp_path):
    term.write("test -t 0 && test -t 1 && echo IS_A_TTY; echo T=$TERM; pwd\r")
    out, _ = read_until(term, str(tmp_path.resolve()).split("/")[-1] + "\r\n")
    assert "IS_A_TTY" in out and "T=xterm-256color" in out


def test_output_streams_while_the_command_runs(term):
    term.write("for i in 1 2 3; do echo tick$i; sleep 0.4; done\r")
    out, end = read_until(term, "tick1\r\n")
    assert "tick3\r\n" not in out  # tick1 arrived before the loop finished
    read_until(term, "tick3\r\n", offset=end)


def test_ctrl_c_stops_a_long_running_command(term):
    term.write("sleep 30; echo status=$?\r")
    time.sleep(0.5)
    started = time.time()
    term.write("\x03")
    read_until(term, "status=130", timeout=5)  # sleep died of SIGINT (128 + 2), long before 30 s
    assert time.time() - started < 5


def test_interactive_input_reaches_the_program(term):
    term.write("read name; echo hello-$name\r")
    time.sleep(0.3)
    term.write("anvil\r")
    read_until(term, "hello-anvil")


def test_resize_changes_what_programs_see(term):
    term.resize(120, 40)
    term.write("stty size\r")
    read_until(term, "40 120")


def test_reconnecting_replays_from_any_offset(term):
    term.write("echo ONE\r")
    _, end = read_until(term, "ONE\r\n")
    term.write("echo TWO\r")
    later, _ = read_until(term, "TWO\r\n", offset=end)
    assert "ONE\r\n" not in later
    again, _ = read_until(term, "TWO\r\n", offset=0)  # a reloaded page gets the scrollback
    assert "ONE\r\n" in again


def test_exit_and_close(tmp_path):
    t = Terminal(tmp_path, shell=SH)
    t.write("exit 3\r")
    deadline = time.time() + 5
    while t.alive and time.time() < deadline:
        t.read(0, 0.2)
    assert t.exit_code == 3
    t2 = Terminal(tmp_path, shell=SH)
    t2.write("sleep 60\r")
    time.sleep(0.3)
    t2.close()
    time.sleep(0.2)
    assert not t2.alive


def test_entered_lines_are_reported(tmp_path):
    lines = []
    t = Terminal(tmp_path, shell=SH, on_line=lines.append)
    try:
        t.write("ech\x7fho  hi\r")
        read_until(t, "hi\r\n")
        t.write("junk\x15ls\r")  # Ctrl+U wipes the line typed so far
        assert lines == ["echo  hi", "ls"]
    finally:
        t.close()


def test_manager_limits_and_lookups(tmp_path, monkeypatch):
    monkeypatch.setattr(pty_term, "MAX_TERMINALS", 2)
    terms = Terminals()
    try:
        a = terms.open(tmp_path, "abc", None, shell=SH)  # bad sizes fall back to defaults
        terms.open(tmp_path, 80, 24, shell=SH)
        with pytest.raises(OSError):
            terms.open(tmp_path, shell=SH)
        assert len(terms.list()) == 2
        terms.close(a.id)
        with pytest.raises(KeyError):
            terms.get(a.id)
        terms.open(tmp_path, shell=SH)
    finally:
        terms.close_all()
    assert terms.list() == []


# ---- through the UI server ----
from test_ui_server import req, ui  # noqa: E402,F401


def stream(base, state, tid, start=0):
    r = urllib.request.Request(f"{base}/api/term/stream?id={tid}&from={start}", headers={"X-Anvil-Token": state.token})
    return urllib.request.urlopen(r, timeout=15)


def test_server_terminal_round_trip(ui, monkeypatch):
    state, _, base = ui
    monkeypatch.setattr(pty_term, "default_shell", lambda: "/bin/sh")
    assert json.loads(req(base, "/api/info", state)[1])["pty"] is True
    tid = json.loads(req(base, "/api/term/open", state, "POST", {"cols": 90, "rows": 20})[1])["id"]
    assert req(base, "/api/term/resize", state, "POST", {"id": tid, "cols": 91, "rows": 21})[0] == 200
    req(base, "/api/term/input", state, "POST", {"id": tid, "data": "stty size; touch made.txt; exit 0\r"})
    out, last = b"", None
    with stream(base, state, tid) as resp:
        for line in resp:
            if line.startswith(b"data: "):
                last = json.loads(line[6:])
                if "d" in last:
                    out += base64.b64decode(last["d"])
                if "exit" in last:
                    break
    assert b"21 91" in out and last == {"exit": 0}
    assert (state.root / "made.txt").exists()
    assert state.ctx.file_state.changes >= 1  # `touch` typed in the terminal: verification is due again
    assert req(base, "/api/term/input", state, "POST", {"id": "nope", "data": "x"})[0] == 404
    assert req(base, "/api/term/stream?id=nope", state)[0] == 404
    assert req(base, "/api/term/open", state, "POST", {}, token=False)[0] == 403


def test_opening_another_folder_hangs_up_terminals(ui, tmp_path_factory, monkeypatch):
    state, _, base = ui
    monkeypatch.setattr(pty_term, "default_shell", lambda: "/bin/sh")
    tid = json.loads(req(base, "/api/term/open", state, "POST", {})[1])["id"]
    term = state.terminals.get(tid)
    other = tmp_path_factory.mktemp("other")
    assert req(base, "/api/open", state, "POST", {"path": str(other)})[0] == 200
    assert state.terminals.list() == [] and not term.alive


def test_ctrl_c_works_when_anvil_was_started_in_the_background(tmp_path):
    # BUGS.md #50: a background process ignores SIGINT and the shell inherited that
    import signal
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        t = Terminal(tmp_path, shell=["/bin/sh"])
    finally:
        signal.signal(signal.SIGINT, before)
    try:
        t.write("sleep 30; echo status=$?\r")
        time.sleep(0.5)
        t.write("\x03")
        read_until(t, "status=130", timeout=5)
    finally:
        t.close()
