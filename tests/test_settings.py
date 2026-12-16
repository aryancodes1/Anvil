import json
import os
import stat
import subprocess

import pytest

from anvil.settings import Settings, _pick_command, config_dir, pick_folder


def test_key_saved_owner_only_and_applied(tmp_path):
    env = {}
    s = Settings(tmp_path / "settings.json", env=env)
    s.set_key("groq", "gsk_1234567890abcd")
    assert env["GROQ_API_KEY"] == "gsk_1234567890abcd"
    assert stat.S_IMODE(os.stat(tmp_path / "settings.json").st_mode) == 0o600
    status = s.key_status()["groq"]
    assert status == {"set": True, "hint": "…abcd", "source": "ui", "variable": "GROQ_API_KEY"}
    assert "gsk_1234567890abcd" not in json.dumps(s.key_status())
    env2 = {"GROQ_API_KEY": "from-shell"}
    Settings(tmp_path / "settings.json", env=env2).apply()
    assert env2["GROQ_API_KEY"] == "gsk_1234567890abcd"  # the UI's key wins


def test_remove_key_only_unsets_ui_keys(tmp_path):
    env = {"OPENAI_API_KEY": "sk-from-shell-0000"}
    s = Settings(tmp_path / "s.json", env=env)
    s.set_key("openai", "")
    assert env["OPENAI_API_KEY"] == "sk-from-shell-0000"
    assert s.key_status()["openai"]["source"] == "environment"
    s.set_key("anthropic", "sk-ant-xxxxxxxxxxxx")
    s.set_key("anthropic", "")
    assert "ANTHROPIC_API_KEY" not in env and "anthropic" not in s.data["keys"]


def test_bad_key_or_provider(tmp_path):
    s = Settings(tmp_path / "s.json", env={})
    with pytest.raises(ValueError):
        s.set_key("ollama", "x")
    with pytest.raises(ValueError):
        s.set_key("groq", "two words")


def test_ollama_host_and_recent(tmp_path):
    env = {}
    s = Settings(tmp_path / "s.json", env=env)
    assert s.set_ollama_host("192.168.1.5:11434/") == "http://192.168.1.5:11434"
    assert env["OLLAMA_HOST"] == "http://192.168.1.5:11434"
    s.set_ollama_host("")
    assert "OLLAMA_HOST" not in env
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    s.add_recent(str(a)); s.add_recent(str(b)); s.add_recent(str(a))
    assert s.recent() == [str(a), str(b)]
    b.rmdir()
    assert s.recent() == [str(a)]


def test_config_dir_env(tmp_path):
    assert config_dir({"ANVIL_CONFIG_DIR": str(tmp_path)}) == tmp_path


def test_corrupt_settings_file(tmp_path):
    (tmp_path / "s.json").write_text("[1, 2]")
    assert Settings(tmp_path / "s.json", env={}).data == {}


def test_pick_commands():
    assert _pick_command("darwin", lambda n: None)[0] == "osascript"
    assert _pick_command("win32", lambda n: None)[0] == "powershell"
    assert _pick_command("linux", lambda n: n == "zenity")[0] == "zenity"
    assert _pick_command("linux", lambda n: n == "kdialog")[0] == "kdialog"
    assert _pick_command("linux", lambda n: None) is None


def test_pick_folder_result_and_cancel():
    ok = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "/Users/me/Desktop/proj/\n", "")
    assert pick_folder(run=ok, platform="darwin") == "/Users/me/Desktop/proj"
    cancel = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "User canceled. (-128)")
    assert pick_folder(run=cancel, platform="darwin") is None
    with pytest.raises(RuntimeError):
        pick_folder(platform="linux", which=lambda n: None)
