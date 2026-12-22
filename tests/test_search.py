import shutil
import re
import subprocess

import pytest

from anvil.index.walker import list_files
from anvil.tools.search import Glob, Grep, python_grep


@pytest.fixture
def repo(ctx):
    root = ctx.root
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text("def handler():\n    return 'TODO fix'\n")
    (root / "src" / "util.ts").write_text("export function todoList() {}\n// TODO later\n")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "dep.js").write_text("TODO in dependency")
    (root / "ignored.log").write_text("TODO in log")
    (root / ".gitignore").write_text("*.log\n")
    return ctx


def test_walker_skips_heavy_dirs_and_gitignore(repo):
    files = list_files(repo.root, use_git=False)
    assert "src/app.py" in files and "node_modules/dep.js" not in files and "ignored.log" not in files


def test_walker_uses_git_when_available(repo):
    subprocess.run(["git", "init", "-q"], cwd=repo.root, check=True)
    files = list_files(repo.root)
    assert "src/app.py" in files and "ignored.log" not in files and "node_modules/dep.js" not in files


def test_grep_content(repo):
    out = Grep().run({"pattern": "TODO"}, repo).content
    assert out.startswith("2 matches")
    assert "src/app.py:2:" in out and "src/util.ts:2:" in out and "dependency" not in out


def test_grep_glob_case_and_modes(repo):
    assert "util.ts" not in Grep().run({"pattern": "TODO", "glob": "*.py"}, repo).content
    assert "no matches" == Grep().run({"pattern": "todo", "glob": "*.py"}, repo).content
    assert "app.py" in Grep().run({"pattern": "todo", "glob": "*.py", "ignore_case": True}, repo).content
    files = Grep().run({"pattern": "TODO", "output": "files"}, repo).content
    assert "src/app.py" in files and ":2:" not in files
    count = Grep().run({"pattern": "o", "output": "count"}, repo).content
    assert "src/" in count


def test_grep_cap_tells_model_to_narrow(repo):
    (repo.root / "many.txt").write_text("hit\n" * 50)
    out = Grep().run({"pattern": "hit", "max_results": 5}, repo).content
    assert "showing first 5" in out and out.count("many.txt:") == 5


def test_grep_single_file_path_and_bad_regex(repo):
    assert "src/app.py:2:" in Grep().run({"pattern": "TODO", "path": "src/app.py"}, repo).content
    with pytest.raises(Exception, match="invalid regex"):
        Grep().run({"pattern": "("}, repo)


def test_python_grep_fallback(repo):
    hits, total = python_grep(repo.root, repo.root, re.compile("TODO"), None, 10)
    assert total == 2 and {h[0] for h in hits} == {"src/app.py", "src/util.ts"}


def test_glob(repo):
    assert "src/app.py" in Glob().run({"pattern": "**/*.py"}, repo).content
    assert "src/util.ts" in Glob().run({"pattern": "*.ts"}, repo).content
    assert Glob().run({"pattern": "*.rb"}, repo).content == "no files match"


def test_walker_stops_at_limit(tmp_path):
    from anvil.index.walker import _walk_files
    for i in range(5):
        (tmp_path / f"d{i}").mkdir()
        for j in range(3):
            (tmp_path / f"d{i}" / f"f{j}.txt").write_text("x")
    assert len(_walk_files(tmp_path, limit=4)) < 15


def test_grep_outside_project_and_globstar_matches_zero_dirs(repo, tmp_path_factory):
    # BUGS.md #23
    other = tmp_path_factory.mktemp("other")
    (other / "note.txt").write_text("hello there\n")
    res = Grep().run({"pattern": "hello", "path": str(other)}, repo)
    assert "note.txt:1: hello there" in res.content
    (repo.root / "src").mkdir(exist_ok=True)
    (repo.root / "src" / "x.py").write_text("hello = 1\n")
    assert "src/x.py" in Glob().run({"pattern": "src/**/*.py"}, repo).content
    assert "src/x.py" in Grep().run({"pattern": "hello", "glob": "src/**/*.py"}, repo).content


@pytest.mark.skipif(not shutil.which("rg"), reason="ripgrep is not installed")
@pytest.mark.parametrize("args", [{}, {"glob": "*.js"}, {"glob": "src/**/*.py"}, {"path": "src"}, {"path": "src/app.py"}])
def test_ripgrep_and_python_search_agree(repo, monkeypatch, args):
    # BUGS.md #51: with ripgrep installed, a project outside git got node_modules and ignored files too
    import anvil.tools.search as search
    (repo.root / ".github").mkdir()
    (repo.root / ".github" / "ci.yml").write_text("# TODO ci\n")
    (repo.root / "a:1:b.txt").write_text("TODO colon\n")
    (repo.root / ".env").write_text("TODO=secret\n")
    find = lambda: sorted(Grep().run({"pattern": "TODO", **args}, repo).content.splitlines())
    with_rg = find()
    monkeypatch.setattr(search, "rg_grep", lambda *a: None)
    assert with_rg == find() and not any("secret" in line for line in with_rg)
