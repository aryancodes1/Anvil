import json
import threading
import time
import urllib.error
import urllib.request

import pytest
from conftest import FakeProvider, call, reply

from anvil.ui.server import UIState, serve


@pytest.fixture
def ui(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hi')\n")
    (tmp_path / "node_modules").mkdir()
    provider = FakeProvider([])

    def factory(spec, **kw):
        provider.on_text = kw.get("on_text")
        provider.spec = spec
        return provider

    state = UIState(tmp_path, mode="ask", provider_factory=factory)
    server = serve(state, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield state, provider, base
    state.terminals.close_all()
    server.shutdown()
    server.server_close()


def req(base, path, state, method="GET", body=None, token=True, host=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Anvil-Token"] = state.token
    if host:
        headers["Host"] = host
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(r, timeout=10) as resp:
            raw = resp.read().decode()
            return resp.status, raw
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def events(raw, usage=False):
    """The streamed events; live token-usage updates are left out unless asked for."""
    evs = [json.loads(line[6:]) for line in raw.split("\n\n") if line.startswith("data: ")]
    return evs if usage else [e for e in evs if e["type"] != "usage"]


def test_page_has_token_and_api_needs_it(ui):
    state, _, base = ui
    code, html = req(base, "/", state, token=False)
    assert code == 200 and state.token in html and "Explorer" in html
    assert req(base, "/api/info", state, token=False)[0] == 403
    assert req(base, "/api/info", state, host="evil.example.com")[0] == 403
    code, body = req(base, "/api/info", state)
    info = json.loads(body)
    assert code == 200 and info["mode"] == "ask" and info["model"] == "fake:fake-1"


def test_tree_lists_dirs_first_and_skips_heavy(ui):
    state, _, base = ui
    (state.root / "a.txt").write_text("x")
    items = json.loads(req(base, "/api/tree?path=", state)[1])
    names = [i["name"] for i in items]
    assert names == ["src", "a.txt"]
    assert json.loads(req(base, "/api/tree?path=src", state)[1])[0]["path"] == "src/main.py"
    assert req(base, "/api/tree?path=..", state)[0] == 400


def test_read_and_save_file(ui):
    state, _, base = ui
    body = json.loads(req(base, "/api/file?path=src/main.py", state)[1])
    assert body["content"] == "print('hi')\n"
    assert req(base, "/api/file", state, "PUT", {"path": "src/main.py", "content": "print(2)\n"})[0] == 200
    assert (state.root / "src" / "main.py").read_text() == "print(2)\n"
    assert req(base, "/api/file?path=../etc/passwd", state)[0] == 400
    assert req(base, "/api/file", state, "PUT", {"path": "/tmp/anvil-outside.txt", "content": "x"})[0] == 400


def test_terminal_runs_commands_and_keeps_cwd(ui):
    state, _, base = ui
    r = json.loads(req(base, "/api/run", state, "POST", {"command": "cd src && ls"})[1])
    assert "main.py" in r["output"] and r["cwd"].endswith("src") and not r["error"]
    assert json.loads(req(base, "/api/run", state, "POST", {"command": "rm -rf /"})[1])["error"]


def test_chat_streams_text_tools_and_done(ui):
    state, provider, base = ui
    provider.script = [call("read_file", {"path": "src/main.py"}), reply("It prints hi.")]
    code, raw = req(base, "/api/chat", state, "POST", {"text": "what does main.py do"})
    evs = events(raw)
    kinds = [e["type"] for e in evs]
    assert code == 200 and kinds == ["tool_start", "tool_end", "summary", "done"]
    assert evs[0]["summary"] == "src/main.py" and "print('hi')" in evs[1]["content"]
    assert evs[-1]["text"] == "It prints hi."


def test_chat_permission_round_trip(ui):
    state, provider, base = ui
    provider.script = [call("bash", {"command": "echo made > new.txt"}), reply("created")]
    result = {}

    def chat():
        result["raw"] = req(base, "/api/chat", state, "POST", {"text": "make new.txt"})[1]

    t = threading.Thread(target=chat)
    t.start()
    for _ in range(100):  # wait for the permission request
        if state.pending:
            break
        time.sleep(0.02)
    pid = next(iter(state.pending))
    assert json.loads(req(base, "/api/approve", state, "POST", {"id": pid, "answer": "yes"})[1])["ok"]
    t.join(10)
    kinds = [e["type"] for e in events(result["raw"])]
    assert kinds[0] == "tool_start" and "permission" in kinds and kinds[-1] == "done"
    assert (state.root / "new.txt").read_text().strip() == "made"


def test_live_edits_land_at_once_and_stream_file_changed(ui):
    state, provider, base = ui
    (state.root / "a.py").write_text("x = 1\ny = 2\n")
    provider.script = [call("read_file", {"path": "a.py"}, id="r"),
                       call("edit_file", {"path": "a.py", "old_string": "y = 2", "new_string": "y = 3"}, id="e1"),
                       call("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 0"}, id="e2"),
                       call("write_file", {"path": "b.py", "content": "new\n"}, id="w"), reply("done")]
    evs = events(req(base, "/api/chat", state, "POST", {"text": "edit"})[1])
    assert "permission" not in [e["type"] for e in evs]  # no Allow prompt: the edit is written, then reviewed
    changed = [e for e in evs if e["type"] == "file_changed"]
    assert [e["path"] for e in changed] == ["a.py", "a.py", "b.py"]
    assert changed[0]["content"] == "x = 1\ny = 3\n" and changed[1]["original"] == "x = 1\ny = 2\n"
    assert changed[2]["new"] is True
    assert (state.root / "a.py").read_text() == "x = 0\ny = 3\n"  # real file, not a staging copy
    assert not list((state.root / ".anvil").rglob("a.py"))
    pending = json.loads(req(base, "/api/reviews", state)[1])["reviews"]
    assert {r["path"] for r in pending} == {"a.py", "b.py"}


def test_review_keep_and_undo(ui):
    state, provider, base = ui
    (state.root / "a.py").write_text("old\n")
    provider.script = [call("read_file", {"path": "a.py"}, id="r"),
                       call("edit_file", {"path": "a.py", "old_string": "old", "new_string": "new"}, id="e"),
                       call("write_file", {"path": "b.py", "content": "b\n"}, id="w"),
                       call("write_file", {"path": "c.py", "content": "c\n"}, id="w2"), reply("done")]
    req(base, "/api/chat", state, "POST", {"text": "go"})
    assert json.loads(req(base, "/api/review", state, "POST", {"path": "a.py", "action": "undo"})[1])["action"] == "undo"
    assert (state.root / "a.py").read_text() == "old\n"
    req(base, "/api/review", state, "POST", {"path": "b.py", "action": "undo"})
    assert not (state.root / "b.py").exists()  # a new file is removed on undo
    req(base, "/api/review", state, "POST", {"path": "c.py", "action": "keep"})
    assert (state.root / "c.py").read_text() == "c\n"
    assert json.loads(req(base, "/api/reviews", state)[1])["reviews"] == []
    assert json.loads(req(base, "/api/undo", state, "POST")[1])["restored"] is None  # reviewed edits leave /undo
    status, body = req(base, "/api/review", state, "POST", {"path": "c.py", "action": "keep"})
    assert status == 400 and "no pending" in body
    # the agent hears about the undo on its next turn, and must re-read before editing a.py again
    provider.script = [call("edit_file", {"path": "a.py", "old_string": "old", "new_string": "x"}, id="e3"), reply("ok")]
    evs = events(req(base, "/api/chat", state, "POST", {"text": "again"})[1])
    firsts = [r["messages"] for r in provider.requests if any("again" in (m.content or "") for m in r["messages"])]
    assert any("undid your changes to: a.py, b.py" in (m.content or "") for m in firsts[0])
    assert [e for e in evs if e["type"] == "tool_end"][0]["is_error"]


def test_readonly_mode_still_blocks_live_edits(ui):
    state, provider, base = ui
    state.permissions.mode = "readonly"
    provider.script = [call("write_file", {"path": "z.py", "content": "z"}), reply("no")]
    evs = events(req(base, "/api/chat", state, "POST", {"text": "go"})[1])
    assert not (state.root / "z.py").exists() and not [e for e in evs if e["type"] == "file_changed"]


def test_chat_rejects_empty_and_concurrent(ui):
    state, _, base = ui
    assert req(base, "/api/chat", state, "POST", {"text": "  "})[0] == 400
    state.busy.acquire()
    try:
        assert req(base, "/api/chat", state, "POST", {"text": "hi"})[0] == 409
    finally:
        state.busy.release()


def test_chat_streams_provider_text(ui):
    state, provider, base = ui

    class Streaming(FakeProvider):
        def complete(self, system, messages, tools):
            self.on_text("Hel")
            self.on_text("lo")
            return reply("Hello")

    s = Streaming()
    s.on_text = provider.on_text
    state.provider = state.agent.provider = s
    evs = events(req(base, "/api/chat", state, "POST", {"text": "hi"})[1])
    assert [e.get("text") for e in evs if e["type"] == "text"] == ["Hel", "lo"]


def test_model_mode_undo_clear(ui):
    state, provider, base = ui
    req(base, "/api/model", state, "POST", {"spec": "groq:openai/gpt-oss-20b"})
    assert provider.spec == "groq:openai/gpt-oss-20b"
    assert json.loads(req(base, "/api/mode", state, "POST", {"mode": "auto"})[1])["mode"] == "auto"
    assert req(base, "/api/mode", state, "POST", {"mode": "nope"})[0] == 400
    assert json.loads(req(base, "/api/undo", state, "POST", {})[1])["restored"] is None
    state.agent.messages.append(object())
    req(base, "/api/clear", state, "POST", {})
    assert state.agent.messages == []
    assert req(base, "/api/nope", state, "POST", {})[0] == 404


def test_browse_lists_subfolders(ui, tmp_path):
    state, _, base = ui
    (tmp_path / "zeta").mkdir()
    (tmp_path / ".hidden").mkdir()
    r = json.loads(req(base, "/api/browse?path=" + str(tmp_path), state)[1])
    names = [d["name"] for d in r["dirs"]]
    assert "src" in names and "zeta" in names and ".hidden" not in names and "main.py" not in names
    assert r["parent"] == str(tmp_path.resolve().parent) and r["places"][0]["name"] == "Home"
    assert req(base, "/api/browse?path=/no/such/dir", state)[0] == 400
    assert req(base, "/api/browse", state, token=False)[0] == 403


def test_open_folder_switches_workspace(ui, tmp_path_factory):
    state, _, base = ui
    other = tmp_path_factory.mktemp("other")
    (other / "readme.md").write_text("hello")
    state.agent.messages.append(object())
    info = json.loads(req(base, "/api/open", state, "POST", {"path": str(other)})[1])
    assert info["root"] == str(other.resolve()) and state.agent.messages == []
    assert [i["name"] for i in json.loads(req(base, "/api/tree?path=", state)[1])] == ["readme.md"]
    assert json.loads(req(base, "/api/file?path=readme.md", state)[1])["content"] == "hello"
    assert json.loads(req(base, "/api/run", state, "POST", {"command": "pwd"})[1])["output"] == str(other.resolve())
    assert req(base, "/api/open", state, "POST", {"path": str(other / "nope")})[0] == 400


def test_open_folder_refused_while_agent_busy(ui, tmp_path_factory):
    state, _, base = ui
    state.busy.acquire()
    try:
        assert req(base, "/api/open", state, "POST", {"path": str(tmp_path_factory.mktemp("x"))})[0] == 400
    finally:
        state.busy.release()


def test_verify_button_and_info_checks(ui):
    state, _, base = ui
    info = json.loads(req(base, "/api/info", state)[1])
    assert info["checks"] == [] and info["verified"] is None
    assert "no checks" in json.loads(req(base, "/api/verify", state, "POST", {})[1])["error"]
    (state.root / ".anvil").mkdir(exist_ok=True)
    (state.root / ".anvil" / "config.json").write_text(json.dumps({"verify": ["echo ok", "exit 3"]}))
    state.open_folder(str(state.root))  # reload config
    r = json.loads(req(base, "/api/verify", state, "POST", {})[1])
    assert r["passed"] is False and [x["passed"] for x in r["results"]] == [True, False]
    assert [c["command"] for c in json.loads(req(base, "/api/info", state)[1])["checks"]] == ["echo ok", "exit 3"]


def test_chat_streams_plan_verify_and_summary(ui):
    state, provider, base = ui
    from anvil.verify import Check
    state.ctx.config_checks = [Check("ok", "true")]
    provider.script = [
        call("update_plan", {"steps": [{"title": "Edit", "status": "in_progress"}, {"title": "Verify", "status": "pending"}]}, id="p"),
        call("write_file", {"path": "tests/test_new.py", "content": "def test_x():\n    assert True\n"}, id="w"),
        reply("done"),
    ]
    state.permissions.mode = "auto"
    evs = events(req(base, "/api/chat", state, "POST", {"text": "go"})[1])
    kinds = [e["type"] for e in evs]
    assert kinds.index("plan") < kinds.index("verify_start") < kinds.index("verify") < kinds.index("summary")
    summary = next(e for e in evs if e["type"] == "summary")
    assert summary["verified"] is True and summary["changed"] == ["tests/test_new.py"]
    assert summary["tests"] == ["tests/test_new.py"]


def test_is_test_path():
    from anvil.ui.server import is_test_path
    assert all(map(is_test_path, ["tests/a.py", "test_a.py", "src/a.test.ts", "pkg/a_test.go", "x/__tests__/y.js"]))
    assert not any(map(is_test_path, ["src/a.py", "testing.md", "src/contest.py"]))


def fs(base, state, **body):
    status, raw = req(base, "/api/fs", state, "POST", body)
    return status, json.loads(raw)


def test_explorer_create_rename_duplicate(ui):
    state, provider, base = ui
    assert fs(base, state, op="create", path="pkg/new.py") == (200, {"path": "pkg/new.py", "dir": False})
    assert (state.root / "pkg" / "new.py").is_file()
    assert fs(base, state, op="create", path="docs", dir=True)[0] == 200 and (state.root / "docs").is_dir()
    status, body = fs(base, state, op="create", path="docs", dir=True)
    assert status == 400 and "already exists" in body["error"]
    assert fs(base, state, op="rename", path="pkg/new.py", to="docs/moved.py")[1] == {"from": "pkg/new.py", "to": "docs/moved.py"}
    assert (state.root / "docs" / "moved.py").is_file() and not (state.root / "pkg" / "new.py").exists()
    assert fs(base, state, op="rename", path="docs", to="docs/inner")[0] == 400  # folder into itself
    (state.root / "docs" / "moved.py").write_text("x")
    assert fs(base, state, op="duplicate", path="docs/moved.py")[1] == {"path": "docs/moved copy.py"}
    assert fs(base, state, op="duplicate", path="docs/moved.py")[1] == {"path": "docs/moved copy 2.py"}
    assert fs(base, state, op="duplicate", path="docs")[1] == {"path": "docs copy"}
    assert (state.root / "docs copy" / "moved.py").read_text() == "x"


def test_explorer_stays_inside_workspace(ui, tmp_path_factory):
    state, provider, base = ui
    outside = tmp_path_factory.mktemp("outside")
    (outside / "keep.txt").write_text("k")
    for body in ({"op": "create", "path": "../evil.txt"}, {"op": "create", "path": str(outside / "x")},
                 {"op": "delete", "path": "../" + outside.name + "/keep.txt"}, {"op": "delete", "path": "."},
                 {"op": "rename", "path": "src/main.py", "to": "../../x.py"}, {"op": "rename", "path": "", "to": "a"}):
        assert fs(base, state, **body)[0] == 400, body
    (state.root / "link").symlink_to(outside)
    assert fs(base, state, op="create", path="link/inside.txt")[0] == 400
    assert (outside / "keep.txt").exists() and not (outside / "inside.txt").exists()
    assert fs(base, state, op="frobnicate", path="src")[0] == 400


def test_explorer_delete_goes_to_trash_and_syncs_agent_state(ui, tmp_path_factory, monkeypatch):
    state, provider, base = ui
    trash = tmp_path_factory.mktemp("trash")
    monkeypatch.setattr(state, "trash_dir", lambda: trash)
    (state.root / "a.py").write_text("old\n")
    provider.script = [call("read_file", {"path": "a.py"}, id="r"),
                       call("edit_file", {"path": "a.py", "old_string": "old", "new_string": "new"}, id="e"), reply("ok")]
    req(base, "/api/chat", state, "POST", {"text": "edit"})
    assert [r["path"] for r in json.loads(req(base, "/api/reviews", state)[1])["reviews"]] == ["a.py"]
    fs(base, state, op="rename", path="a.py", to="b.py")  # a pending review follows its file
    assert [r["path"] for r in json.loads(req(base, "/api/reviews", state)[1])["reviews"]] == ["b.py"]
    assert not state.ctx.file_state.was_read(state.root / "a.py")
    status, body = fs(base, state, op="delete", path="b.py")
    assert status == 200 and (trash / "b.py").read_text() == "new\n" and not (state.root / "b.py").exists()
    assert json.loads(req(base, "/api/reviews", state)[1])["reviews"] == []
    (state.root / "b.py").write_text("again")
    fs(base, state, op="delete", path="b.py")
    assert (trash / "b 1.py").read_text() == "again"  # no clobbering in the trash
    fs(base, state, op="delete", path="src")
    assert (trash / "src" / "main.py").exists()
    assert fs(base, state, op="delete", path="nope.py")[0] == 400


def test_explorer_reveal(ui, monkeypatch):
    state, provider, base = ui
    launched = []
    monkeypatch.setattr(state, "launch", launched.append)
    assert fs(base, state, op="reveal", path="src/main.py")[0] == 200
    assert launched and str(state.root / "src" / "main.py") in launched[0] or str(state.root / "src") in launched[0]
    assert fs(base, state, op="reveal", path="")[0] == 200  # the workspace root
    assert fs(base, state, op="reveal", path="missing")[0] == 400


# ---- BUGS.md #7, #8, #11, #12, #13, #14, #15 ----

def test_user_save_makes_agent_reread_before_writing(ui):
    state, provider, base = ui
    (state.root / "f.txt").write_text("v1\n")
    state.permissions.mode = "auto"
    provider.script = [call("read_file", {"path": "f.txt"}), reply("read")]
    req(base, "/api/chat", state, "POST", {"text": "read f"})
    state.ctx.verified_changes = state.ctx.file_state.changes
    assert req(base, "/api/file", state, "PUT", {"path": "f.txt", "content": "user work\n"})[0] == 200
    assert not state.ctx.is_verified  # the user's change is not covered by the old verification
    provider.script = [call("write_file", {"path": "f.txt", "content": "agent\n"}), reply("done")]
    evs = events(req(base, "/api/chat", state, "POST", {"text": "overwrite f"})[1])
    end = next(e for e in evs if e["type"] == "tool_end")
    assert end["is_error"] and "has not been read" in end["content"]
    assert (state.root / "f.txt").read_text() == "user work\n"


def test_dropped_stream_answers_permission_no_and_frees_the_agent(ui, monkeypatch):
    import http.client
    import anvil.ui.server as server_mod
    monkeypatch.setattr(server_mod, "HEARTBEAT", 0.05)
    state, provider, base = ui
    provider.script = [call("bash", {"command": "touch b.txt"}), reply("should not get here")]
    host, port = base.split("//")[1].split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=5)
    conn.request("POST", "/api/chat", body=json.dumps({"text": "touch b"}),
                 headers={"X-Anvil-Token": state.token, "Content-Type": "application/json"})
    resp = conn.getresponse()
    for _ in range(200):
        if state.pending:
            break
        time.sleep(0.02)
    assert state.pending
    resp.close()
    conn.close()  # the page reloads
    for _ in range(200):
        if not state.busy.locked():
            break
        time.sleep(0.02)
    assert not state.busy.locked() and not state.pending
    assert not (state.root / "b.txt").exists()
    provider.script = [reply("hello again")]
    assert events(req(base, "/api/chat", state, "POST", {"text": "hi"})[1])[-1]["text"] == "hello again"


def test_stop_button_ends_a_turn_waiting_for_permission(ui):
    state, provider, base = ui
    provider.script = [call("bash", {"command": "touch c.txt"}), reply("not reached")]
    result = {}
    t = threading.Thread(target=lambda: result.update(raw=req(base, "/api/chat", state, "POST", {"text": "x"})[1]))
    t.start()
    for _ in range(200):
        if state.pending:
            break
        time.sleep(0.02)
    assert json.loads(req(base, "/api/stop", state, "POST", {})[1])["stopped"] is True
    t.join(10)
    evs = events(result["raw"])
    assert evs[-1]["type"] == "done" and evs[-1]["text"] == "[stopped by the user]"
    assert not (state.root / "c.txt").exists() and not state.busy.locked()


def test_terminal_has_its_own_cwd(ui):
    state, _, base = ui
    req(base, "/api/run", state, "POST", {"command": "cd src"})
    assert state.ctx.cwd == state.root  # the agent's bash still starts at the root
    r = json.loads(req(base, "/api/run", state, "POST", {"command": "pwd"})[1])
    assert r["output"].strip().endswith("src")


def test_bad_json_body_gets_400(ui):
    state, _, base = ui
    for body in (b"{not json", b"[]", b'"x"'):
        r = urllib.request.Request(base + "/api/fs", data=body, method="POST",
                                   headers={"X-Anvil-Token": state.token, "Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as info:
            urllib.request.urlopen(r, timeout=5)
        assert info.value.code == 400 and "invalid JSON" in info.value.read().decode()
    r = urllib.request.Request(base + "/api/file", data=b"{bad", method="PUT", headers={"X-Anvil-Token": state.token})
    with pytest.raises(urllib.error.HTTPError) as info:
        urllib.request.urlopen(r, timeout=5)
    assert info.value.code == 400


def test_global_undo_tells_the_agent_and_forgets_the_file(ui):
    state, provider, base = ui
    (state.root / "a.py").write_text("x = 1\n")
    provider.script = [call("read_file", {"path": "a.py"}, id="r"),
                       call("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}, id="e"),
                       reply("edited")]
    req(base, "/api/chat", state, "POST", {"text": "edit"})
    assert json.loads(req(base, "/api/undo", state, "POST", {})[1])["restored"].endswith("a.py")
    assert (state.root / "a.py").read_text() == "x = 1\n"
    assert not state.ctx.file_state.was_read(state.root / "a.py") and state.review_notes == ["a.py"]
    provider.script = [reply("ok")]
    req(base, "/api/chat", state, "POST", {"text": "next"})
    assert "undid your changes to: a.py" in provider.requests[-1]["messages"][-1].content


def test_undo_refuses_to_overwrite_a_later_user_edit(ui):
    state, provider, base = ui
    (state.root / "a.py").write_text("v1\n")
    provider.script = [call("read_file", {"path": "a.py"}, id="r"),
                       call("edit_file", {"path": "a.py", "old_string": "v1", "new_string": "v2"}, id="e"),
                       reply("edited")]
    req(base, "/api/chat", state, "POST", {"text": "edit"})
    (state.root / "a.py").write_text("user work\n")
    code, body = req(base, "/api/undo", state, "POST", {})
    assert code == 400 and "changed after" in body
    assert (state.root / "a.py").read_text() == "user work\n"


@pytest.mark.parametrize("path,body", [
    ("/api/clear", {}), ("/api/model", {"spec": "groq"}), ("/api/undo", {}),
    ("/api/review", {"path": "x", "action": "keep"}), ("/api/fs", {"op": "create", "path": "n.txt"}),
])
def test_state_changes_refused_while_agent_busy(ui, path, body):
    state, _, base = ui
    state.busy.acquire()
    try:
        code, raw = req(base, path, state, "POST", body)
        assert code == 400 and "wait for the agent" in raw
    finally:
        state.busy.release()
    assert not (state.root / "n.txt").exists()


def test_clear_resets_plan_and_learned_checks(ui):
    # BUGS.md #21
    from anvil.verify import Check
    state, _, base = ui
    state.ctx.plan = [{"title": "old", "status": "done"}]
    state.ctx.learned_checks = [Check("true", "true")]
    req(base, "/api/clear", state, "POST", {})
    assert state.ctx.plan == [] and state.ctx.learned_checks == []


ORIGIN = "https://anvil-ui.vercel.app"


def req_origin(base, path, state, origin, method="GET", body=None):
    headers = {"Content-Type": "application/json", "X-Anvil-Token": state.token, "Origin": origin}
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(r, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode()


def test_hosted_page_origin_gets_cors_others_refused(ui):
    state, _, base = ui
    state.allowed_origins = {ORIGIN}
    code, headers, _ = req_origin(base, "/api/info", state, ORIGIN)
    assert code == 200 and headers["Access-Control-Allow-Origin"] == ORIGIN
    code, headers, _ = req_origin(base, "/api/info", state, "https://evil.example.com")
    assert code == 403 and "Access-Control-Allow-Origin" not in headers
    code, headers, _ = req_origin(base, "/api/info", state, base)  # the local page itself
    assert code == 200
    code, headers, _ = req_origin(base, "/api/info", state, ORIGIN, method="OPTIONS")
    assert code == 204 and "X-Anvil-Token" in headers["Access-Control-Allow-Headers"]
    assert headers["Access-Control-Allow-Private-Network"] == "true"
    assert req_origin(base, "/api/info", state, "https://evil.example.com", method="OPTIONS")[0] == 403
    code, body = req(base, "/api/hello", state, token=False)
    assert code == 200 and json.loads(body)["anvil"] is True


def test_keys_saved_from_ui_never_returned(ui, monkeypatch):
    state, provider, base = ui
    provider.name = "anthropic"
    code, body = req(base, "/api/keys", state, "POST", {"provider": "groq", "key": "gsk_secretvalue9876"})
    assert code == 200 and "gsk_secretvalue9876" not in body
    data = json.loads(body)
    assert data["keys"]["groq"]["set"] and data["keys"]["groq"]["hint"] == "…9876"
    assert provider.spec == "groq"  # the model in use had no key, so it switched
    assert json.loads(req(base, "/api/info", state)[1])["keys"]["groq"] is True
    assert "gsk_secretvalue9876" not in req(base, "/api/settings", state)[1]
    assert req(base, "/api/keys", state, "POST", {"provider": "nope", "key": "x"})[0] == 400
    req(base, "/api/keys", state, "POST", {"provider": "groq", "key": ""})
    assert json.loads(req(base, "/api/info", state)[1])["keys"]["groq"] is False


def test_pick_folder_and_recent(ui, tmp_path):
    state, _, base = ui
    other = tmp_path / "picked"
    other.mkdir()
    state.picker = lambda: str(other)
    assert json.loads(req(base, "/api/pick", state, "POST", {})[1]) == {"path": str(other)}
    state.picker = lambda: None
    assert json.loads(req(base, "/api/pick", state, "POST", {})[1]) == {"path": None}
    req(base, "/api/open", state, "POST", {"path": str(other)})
    browse = json.loads(req(base, "/api/browse?path=" + str(tmp_path), state)[1])
    assert browse["recent"][0]["path"] == str(other.resolve())


def test_ollama_settings(ui, monkeypatch):
    state, _, base = ui
    import anvil.ui.server as server

    class FakeClient:
        def __init__(self, host=None):
            pass

        def models(self, timeout=1.5):
            return ["qwen2.5-coder:7b"]

        def pull(self, name):
            if name == "broken":
                raise RuntimeError("pull model manifest: file does not exist")
            yield {"status": "pulling x", "digest": "x", "total": 100, "completed": 30}
            yield {"status": "success"}

    monkeypatch.setattr(server, "OllamaClient", FakeClient)
    code, body = req(base, "/api/ollama", state, "POST", {"host": "localhost:11500"})
    state._ram = 16.0
    code, body = req(base, "/api/ollama", state, "POST", {"host": "localhost:11500"})
    data = json.loads(body)
    assert code == 200 and data["host"] == "http://localhost:11500" and data["models"] == ["qwen2.5-coder:7b"]
    assert data["ram_gb"] == 16 and data["recommended"][0]["name"] == "qwen3:14b"
    assert [r["installed"] for r in data["recommended"] if r["name"] == "qwen2.5-coder:7b"] == [True]
    code, body = req(base, "/api/ollama/pull", state, "POST", {"model": "llama3.2"})
    assert code == 200 and json.loads(body)["name"] == "llama3.2"
    req(base, "/api/ollama/pull", state, "POST", {"model": "broken"})
    for _ in range(50):
        pulls = {p["name"]: p for p in json.loads(req(base, "/api/ollama/pulls", state)[1])["pulls"]}
        if pulls["llama3.2"]["done"] and pulls["broken"]["error"]:
            break
        time.sleep(0.05)
    assert pulls["llama3.2"]["percent"] == 100.0 and pulls["llama3.2"]["total"] == 100
    assert "does not exist" in pulls["broken"]["error"]
    status = json.loads(req(base, "/api/ollama/pulls", state)[1])
    assert "recommended" in status and "models" in status
    req(base, "/api/ollama/forget", state, "POST", {"model": "broken"})
    assert [p["name"] for p in json.loads(req(base, "/api/ollama/pulls", state)[1])["pulls"]] == ["llama3.2"]
    assert req(base, "/api/ollama/pull", state, "POST", {"model": ""})[0] == 400


def test_busy_port_moves_to_next(ui):
    from anvil.ui.server import serve as serve_
    state, _, base = ui
    taken = int(base.rsplit(":", 1)[1])
    with pytest.raises(OSError):
        serve_(state, port=taken)
    other = serve_(state, port=taken, tries=3)
    try:
        assert other.server_address[1] != taken
    finally:
        other.server_close()


def test_running_ui_is_found_and_reused(ui, tmp_path):
    from anvil.ui.server import clear_running, find_running, open_in_running, record_running, running_file
    state, _, base = ui
    port = int(base.rsplit(":", 1)[1])
    assert find_running() is None
    record_running(port, state.token)
    assert oct(running_file().stat().st_mode & 0o777) == "0o600"
    running = find_running()
    assert running["port"] == port and running["token"] == state.token
    other = tmp_path / "elsewhere"
    other.mkdir()
    assert open_in_running(running, other) is None and state.root == other.resolve()
    assert "not a folder" in open_in_running(running, tmp_path / "missing")
    record_running(port, "wrong-token")
    assert find_running() is None  # an answer without our token is not ours
    clear_running(port)
    assert not running_file().exists()


def test_token_usage_live_and_history(ui, tmp_path):
    state, provider, base = ui
    from conftest import reply
    from anvil.messages import Usage
    provider.script = [reply("hi", Usage(1200, 300, cache_read_tokens=50))]
    code, raw = req(base, "/api/chat", state, "POST", {"text": "hello"})
    ev = [e for e in events(raw, usage=True) if e["type"] == "usage"][0]
    assert ev["call"] == {"input": 1200, "output": 300, "cache_read": 50, "cache_write": 0}
    assert ev["session"]["total"] == 1550 and ev["context"]["used"] == 1250
    data = json.loads(req(base, "/api/usage", state)[1])
    assert data["session"]["calls"] == 1 and data["session"]["output"] == 300
    model = next(iter(data["session"]["by_model"]))
    assert data["session"]["by_model"][model]["input"] == 1200
    assert data["history"]["today"]["total"] == 1550 and data["history"]["all"]["calls"] == 1
    assert len(data["history"]["daily"]) == 7 and data["history"]["daily"][-1]["total"] == 1550
    data = json.loads(req(base, "/api/usage/clear", state, "POST", {})[1])
    assert data["history"]["all"]["calls"] == 0 and data["session"]["calls"] == 1


def test_page_cannot_be_framed(ui):
    # BUGS.md #47: another site could frame the page and steal a click on "Allow"
    _, _, base = ui
    with urllib.request.urlopen(base + "/") as r:
        assert r.headers["X-Frame-Options"] == "DENY" and "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]


def test_always_allow_does_not_carry_over_to_another_folder(ui, tmp_path_factory):
    # BUGS.md #47
    state, _, base = ui
    state.permissions.always.add("bash")
    req(base, "/api/open", state, "POST", {"path": str(tmp_path_factory.mktemp("other"))})
    assert not state.permissions.always


def test_file_undo_refuses_to_overwrite_a_later_user_edit(ui):
    # BUGS.md #48
    state, provider, base = ui
    (state.root / "a.py").write_text("v1\n")
    provider.script = [call("read_file", {"path": "a.py"}, id="r"),
                       call("edit_file", {"path": "a.py", "old_string": "v1", "new_string": "v2"}, id="e"), reply("ok")]
    req(base, "/api/chat", state, "POST", {"text": "edit"})
    req(base, "/api/file", state, "PUT", {"path": "a.py", "content": "v2 and my work\n"})
    code, body = req(base, "/api/review", state, "POST", {"path": "a.py", "action": "undo"})
    assert code == 400 and "edited after" in body and (state.root / "a.py").read_text() == "v2 and my work\n"
    assert req(base, "/api/review", state, "POST", {"path": "a.py", "action": "keep"})[0] == 200


def test_shell_changes_get_a_review_and_undo(ui):
    # BUGS.md #30 in the UI
    state, provider, base = ui
    state.permissions.mode = "auto"
    (state.root / "a.txt").write_text("v1\n")
    provider.script = [call("bash", {"command": "python3 -c \"open('a.txt','w').write('v2')\""}), reply("ok"), reply("ok"),
                       reply("ok"), reply("ok"), reply("ok")]
    _, raw = req(base, "/api/chat", state, "POST", {"text": "go"})
    changed = [e for e in events(raw) if e["type"] == "file_changed"]
    assert [(e["path"], e["original"], e["content"]) for e in changed] == [("a.txt", "v1\n", "v2")]
    assert req(base, "/api/review", state, "POST", {"path": "a.txt", "action": "undo"})[0] == 200
    assert (state.root / "a.txt").read_text() == "v1\n"


@pytest.mark.parametrize("path,method,body", [
    ("/api/file", "PUT", {"path": "a.txt", "content": 5}), ("/api/file", "PUT", {"path": "src", "content": "x"}),
    ("/api/chat", "POST", {"text": 5}), ("/api/run", "POST", {"command": ["ls"]}),
])
def test_wrong_json_types_get_400(ui, path, method, body):
    # BUGS.md #49: the connection was dropped with no answer
    state, _, base = ui
    assert req(base, path, state, method, body)[0] == 400
