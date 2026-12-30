"""Code-map tools that ask git, and the parse cache, on throwaway projects."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts import mcp_server


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    for name in ("PROJECT_ROOT", "CODE_ROOT"):
        monkeypatch.setattr(mcp_server, name, root)
    monkeypatch.setattr(mcp_server, "KNOWLEDGE_DIR", tmp_path / "knowledge")
    monkeypatch.setattr(mcp_server, "_cache", mcp_server.ParseCache())

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=root, text=True, stderr=subprocess.DEVNULL,
        ).strip()

    git("init", "-q", "-b", "main")
    return root, git


def _write(root: Path, rel: str, text: str) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text, encoding="utf-8")


def _commit(root: Path, git, rel: str) -> None:
    _write(root, rel, rel)
    git("add", "-A")
    git("commit", "-qm", rel)


def test_branches_ahead_and_their_ancestry(repo):
    root, git = repo
    _commit(root, git, "base.txt")
    git("branch", "merged")
    git("switch", "-qc", "parent")
    _commit(root, git, "parent.txt")
    git("switch", "-qc", "child")
    _commit(root, git, "child.txt")
    git("branch", "backup/child")
    git("switch", "-q", "main")
    git("switch", "-qc", "other")
    _commit(root, git, "other.txt")

    assert sorted(mcp_server._branches_ahead_of("main")) == ["child", "other", "parent"]
    commit = git("rev-parse", "parent")
    assert mcp_server._branch_ancestry(["parent", "child", "other"]) == {("parent", "child")}
    assert mcp_server._branch_ancestry([commit, "child"]) == {(commit, "child")}


def test_report_names_the_branches_it_left_out(repo):
    root, git = repo
    _commit(root, git, "base.txt")
    for name in ("one", "two", "three"):
        git("switch", "-q", "main")
        git("switch", "-qc", name)
        _commit(root, git, f"{name}.txt")

    report = mcp_server._build_merge_order_risk("main", max_branches=2)

    assert "Branches compared: 2" in report
    assert "1 more were left out" in report


def test_a_ref_that_is_a_git_option_is_refused(repo, tmp_path):
    root, git = repo
    _commit(root, git, "base.txt")
    target = tmp_path / "victim.txt"

    for answer in (
        mcp_server._build_impact_of_change(since_ref=f"--output={target}"),
        mcp_server._build_merge_order_risk(base=f"--output={target}"),
        mcp_server._build_merge_order_risk(branches=[f"--output={target}"]),
    ):
        assert "not a git" in answer.lower()
    assert not target.exists()


CONTROLLER = """<?php
namespace App\\Controller;
class ThingController {
    #[Route('/thing', methods: ['GET'])]
    public function show() {
        return 1;
    }
    #[Route('/thing', methods: ['POST'])]
    public function save() {
        return 2;
    }
}
"""


def test_changed_action_affects_its_own_route_only(repo):
    root, git = repo
    _write(root, "src/Controller/ThingController.php", CONTROLLER)
    git("add", "-A")
    git("commit", "-qm", "add")
    _write(root, "src/Controller/ThingController.php", CONTROLLER.replace("return 2", "return 3"))

    report = mcp_server._build_impact_of_change()

    assert "**POST `/thing`**" in report
    assert "**GET" not in report
    assert "cannot compare" in mcp_server._build_impact_of_change(since_ref="no-such-ref")


def test_route_tools_pick_the_action_by_method(repo):
    root, _git = repo
    _write(root, "src/Controller/ThingController.php", CONTROLLER)

    assert "Action: `save`" in mcp_server._build_trace_route("post", "/thing")
    assert "(handles: GET, POST)" in mcp_server._build_trace_route("PUT", "/thing")
    explored = mcp_server._build_explore("/thing")
    assert "ThingController::show" in explored and "`POST` → `save`" in explored
    table = mcp_server._build_route_map("/thing")
    assert "| GET |" in table and "| POST |" in table


def test_parse_cache_notices_a_deleted_file(repo):
    root, _git = repo
    _write(root, "src/A.php", "<?php\nnamespace App;\nclass A { function a() {} }")
    _write(root, "src/B.php", "<?php\nnamespace App;\nclass B { function b() {} }")
    assert set(mcp_server._cache.get_call_graph()["symbols"]) == {"App\\A::a", "App\\B::b"}

    (root / "src" / "A.php").unlink()

    assert set(mcp_server._cache.get_call_graph()["symbols"]) == {"App\\B::b"}
    assert list(mcp_server._cache.get_php_graph()["nodes"]) == ["src/B.php"]


def test_community_lookup_lists_the_best_connected_siblings_only(repo, tmp_path, monkeypatch):
    leaves = [f"n{i:03}" for i in range(200)]
    links = " ".join(f"[[concepts/{name}]]" for name in leaves)
    _write(tmp_path, "knowledge/concepts/hub.md", f"{links} [[concepts/zz-second]]")
    for name in leaves:
        _write(tmp_path, f"knowledge/concepts/{name}.md", "text")
    _write(tmp_path, "knowledge/concepts/zz-second.md", "[[concepts/n000]]")

    members = list(mcp_server._cache.get_unified_graph()["nodes"])
    everything = {"community_id": 0, "label": "all", "hub_node": members[0], "size": 202, "members": members}
    monkeypatch.setattr(mcp_server._cache, "get_communities", lambda: [everything])

    answer = mcp_server._build_find_community("article:concepts/hub")

    siblings = [line for line in answer.splitlines() if line.startswith("- `article:")]
    assert len(siblings) == mcp_server._MAX_SIBLINGS
    assert siblings[1].startswith("- `article:concepts/zz-second`"), "after n000, which has as many links"
    assert "less connected members" in answer
