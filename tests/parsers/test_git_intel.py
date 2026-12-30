"""Tests for git intelligence parser."""
import json
from pathlib import Path

from scripts.parsers import PROJECT_ROOT, git_intel


def test_parse_returns_expected_shape():
    result = git_intel.parse(PROJECT_ROOT)
    assert "head" in result
    assert "generated_at" in result
    assert "hotspots" in result
    assert "stats" in result


def test_head_matches_git_rev_parse(tmp_path):
    """The cached HEAD should match git rev-parse HEAD at the time of parse."""
    import subprocess
    result = git_intel.parse(PROJECT_ROOT)
    current_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), text=True
    ).strip()
    assert result["head"] == current_head[:12], f"Expected HEAD {current_head[:12]}, got {result['head']}"


def test_hotspots_are_ranked_by_score():
    result = git_intel.parse(PROJECT_ROOT)
    scores = [h["score"] for h in result["hotspots"]]
    assert scores == sorted(scores, reverse=True), "Hotspots must be ranked by score descending"


def test_hotspot_has_required_fields():
    result = git_intel.parse(PROJECT_ROOT)
    if not result["hotspots"]:
        return  # Fresh repo — acceptable
    h = result["hotspots"][0]
    assert "file" in h
    assert "score" in h
    assert "commits_total" in h
    assert "primary_owner" in h
    assert "co_change_partners" in h


def _commit(repo, name: str) -> str:
    import subprocess

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=repo, text=True,
        )

    (repo / name).write_text(name + (repo / name).read_text() if (repo / name).exists() else name)
    git("add", "-A")
    git("commit", "-qm", f"change {name}")
    return git("rev-parse", "HEAD").strip()


def _repo(tmp_path):
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.check_call(["git", "init", "-q", str(repo)])
    return repo


def _counts(intel: dict) -> dict[str, int]:
    return {h["file"]: h["commits_total"] for h in intel["hotspots"]}


def test_new_commits_extend_the_kept_log(tmp_path, monkeypatch):
    repo, log = _repo(tmp_path), tmp_path / "log.txt"
    _commit(repo, "a.php")
    git_intel.parse(repo, log)
    first = _commit(repo, "a.php")
    asked = []
    real = git_intel._git_log
    monkeypatch.setattr(git_intel, "_git_log", lambda root, revs: asked.append(revs) or real(root, revs))

    second = git_intel.parse(repo, log)

    assert len(asked) == 1 and ".." in asked[0], "only the new commits are read"
    assert _counts(second) == {"a.php": 2}
    assert second["head"] == first[:12]
    assert git_intel.parse(repo)["hotspots"] == second["hotspots"], "same result as a full read"


def test_rewritten_history_is_read_from_scratch(tmp_path):
    import subprocess

    repo, log = _repo(tmp_path), tmp_path / "log.txt"
    _commit(repo, "a.php")
    _commit(repo, "gone.php")
    git_intel.parse(repo, log)
    subprocess.check_call(["git", "reset", "-q", "--hard", "HEAD~1"], cwd=repo)
    _commit(repo, "b.php")

    assert _counts(git_intel.parse(repo, log)) == {"a.php": 1, "b.php": 1}


def test_commits_that_left_the_window_are_dropped():
    raw = "__COMMIT__abc|a@b.c|2020-01-01T00:00:00+00:00|1577836800|old\n\n1\t1\told.php\n"
    assert git_intel._parse_git_log(raw) == ({}, [])


def test_cache_roundtrip(tmp_path):
    """load_or_parse should use cache when HEAD is unchanged."""
    cache_file = tmp_path / "git-intel.json"
    first = git_intel.load_or_parse(PROJECT_ROOT, cache_file=cache_file)
    assert cache_file.exists(), "Cache file should be written"
    second = git_intel.load_or_parse(PROJECT_ROOT, cache_file=cache_file)
    # Same HEAD → same generated_at (cache hit)
    assert first["generated_at"] == second["generated_at"]


def test_summary_returns_short_string():
    s = git_intel.summary(PROJECT_ROOT)
    assert isinstance(s, str)
    assert len(s) < 500
