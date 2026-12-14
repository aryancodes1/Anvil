import time

import pytest

from anvil.index.repomap import RepoIndex, extract_symbols, split_words
from anvil.tools.code_index import FindSymbol, RepoMap


@pytest.mark.parametrize("suffix,src,expected", [
    (".py", "class Foo:\n    def bar(self):\n        pass\nasync def baz():\n    pass\n",
     [("Foo", "class", 1), ("bar", "method", 2), ("baz", "function", 4)]),
    (".ts", "export class Api {}\nexport async function load() {}\nconst add = (a, b) => a + b\nexport interface User {}\n",
     [("Api", "class", 1), ("load", "function", 2), ("add", "function", 3), ("User", "type", 4)]),
    (".go", "func (s *Server) Start() error {\n}\ntype Config struct {\n}\n",
     [("Start", "function", 1), ("Config", "type", 3)]),
    (".rs", "pub fn run() {}\npub struct App;\nimpl App {\n    fn new() {}\n}\n",
     [("run", "function", 1), ("App", "type", 2), ("new", "method", 4)]),
    (".java", "public class Svc {\n    public void doIt(int x) {\n    }\n}\n",
     [("Svc", "class", 1), ("doIt", "method", 2)]),
    (".rb", "module Billing\n  class Invoice\n    def total\n    end\n  end\nend\n",
     [("Billing", "class", 1), ("Invoice", "class", 2), ("total", "method", 3)]),
])
def test_extract_symbols(suffix, src, expected):
    got = [(s.name, s.kind, s.line) for s in extract_symbols(src, suffix)]
    assert got == expected


def test_c_skips_control_flow():
    syms = extract_symbols("int main(int argc) {\n  if (x) {\n  }\n}\n", ".c")
    assert [s.name for s in syms] == ["main"]


def test_unknown_language_has_no_symbols():
    assert extract_symbols("whatever", ".txt") == []


def test_split_words():
    assert split_words("getUserById payment_refund HTTPServer") >= {"get", "user", "by", "id", "payment", "refund", "http", "server"}


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "billing").mkdir()
    (tmp_path / "billing" / "refunds.py").write_text("class RefundService:\n    def issue_refund(self):\n        pass\n")
    (tmp_path / "billing" / "invoice.py").write_text("def make_invoice():\n    pass\n")
    (tmp_path / "web.ts").write_text("export function renderPage() {}\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_refunds.py").write_text("def test_refund():\n    pass\n")
    return tmp_path


def test_refresh_is_incremental_and_cached(repo):
    idx = RepoIndex(repo)
    first = idx.refresh()
    assert first["parsed"] == 4 and first["files"] == 4
    assert idx.refresh()["parsed"] == 0
    time.sleep(0.01)
    (repo / "web.ts").write_text("export function renderPage() {}\nexport function renderNav() {}\n")
    (repo / "billing" / "invoice.py").unlink()
    again = RepoIndex(repo)  # loads the on-disk cache
    stats = again.refresh()
    assert stats == {"parsed": 1, "reused": 2, "removed": 1, "files": 3}
    assert again.find_symbol("renderNav")


def test_find_symbol_ordering(repo):
    idx = RepoIndex(repo)
    idx.refresh()
    hits = idx.find_symbol("issue_refund")
    assert hits[0][0] == "billing/refunds.py" and hits[0][1].line == 2
    partial = [s.name for _, s in idx.find_symbol("refund")]
    assert set(partial) >= {"RefundService", "issue_refund", "test_refund"}


def test_repo_map_ranks_by_query_and_demotes_tests(repo):
    idx = RepoIndex(repo)
    idx.refresh()
    out = idx.repo_map("refund")
    assert out.index("billing/refunds.py") < out.index("tests/test_refunds.py")
    assert "RefundService" in out and "web.ts" not in out
    assert idx.repo_map("zzzz") == "no matching files"


def test_repo_map_budget(repo):
    idx = RepoIndex(repo)
    idx.refresh()
    out = idx.repo_map("", max_chars=40)
    assert "more files" in out


def test_overview(repo):
    idx = RepoIndex(repo)
    idx.refresh()
    ov = idx.overview()
    assert ov.startswith("4 files") and ".py 3" in ov and "billing/ (2)" in ov


def test_tools(ctx, repo):
    ctx.root = repo
    ctx.state_dir = repo / ".anvil"
    assert "billing/refunds.py:1  class RefundService" in FindSymbol().run({"name": "RefundService"}, ctx).content
    assert "no definition" in FindSymbol().run({"name": "Nope"}, ctx).content
    assert "refunds.py" in RepoMap().run({"query": "refund"}, ctx).content
