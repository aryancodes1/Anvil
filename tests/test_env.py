from anvil.env import load_env, parse_dotenv


def test_parse_dotenv():
    text = "# c\nA=1\nexport B='two'\nC=\"three\"\nD=x # note\n\nbad line\nE=\n"
    assert parse_dotenv(text) == {"A": "1", "B": "two", "C": "three", "D": "x", "E": ""}


def test_load_env_does_not_override_and_reads_home(tmp_path):
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / ".env").write_text("GROQ_API_KEY=from_project\nKEEP=new\n")
    (tmp_path / "home" / ".config" / "anvil").mkdir(parents=True)
    (tmp_path / "home" / ".config" / "anvil" / ".env").write_text("OPENAI_API_KEY=from_home\nGROQ_API_KEY=ignored\n")
    env = {"KEEP": "old"}
    loaded = load_env(tmp_path / "proj", env, home=tmp_path / "home")
    assert env == {"KEEP": "old", "GROQ_API_KEY": "from_project", "OPENAI_API_KEY": "from_home"}
    assert sorted(loaded) == ["GROQ_API_KEY", "OPENAI_API_KEY"]
