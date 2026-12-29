"""Upgrade must fail closed when required setup cannot complete."""

from __future__ import annotations

import sys


def _prepare_main(tmp_path, monkeypatch):
    import upgrade

    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    version = root / "VERSION"
    version.write_text("1.0.0", encoding="utf-8")
    state = tmp_path / "state"
    monkeypatch.setattr(upgrade, "_ROOT", root)
    monkeypatch.setattr(upgrade, "VERSION_FILE", version)
    monkeypatch.setattr(upgrade, "_state_dir", lambda: state)
    monkeypatch.setattr(upgrade, "_local_work", lambda *_a: [])
    monkeypatch.setattr(upgrade, "_ensure_clean_or_stash", lambda: None)
    monkeypatch.setattr(upgrade, "_run", lambda *_a, **_k: (0, "", ""))
    monkeypatch.setattr(
        sys,
        "argv",
        ["upgrade.py", "--remote", "origin", "--branch", "main"],
    )
    return upgrade, state


def test_dependency_failure_returns_nonzero_without_success_marker(
    tmp_path, monkeypatch,
) -> None:
    upgrade, state = _prepare_main(tmp_path, monkeypatch)

    class Failed:
        returncode = 9

    monkeypatch.setattr(upgrade.subprocess, "run", lambda *_a, **_k: Failed())
    monkeypatch.setattr(upgrade, "_run_migrations", lambda *_a: None)

    assert upgrade.main() != 0
    assert not (state / "just-upgraded-from").exists()


def test_migration_failure_returns_nonzero_without_success_marker(
    tmp_path, monkeypatch,
) -> None:
    upgrade, state = _prepare_main(tmp_path, monkeypatch)

    class Success:
        returncode = 0

    monkeypatch.setattr(upgrade.subprocess, "run", lambda *_a, **_k: Success())
    monkeypatch.setattr(
        upgrade,
        "_run_migrations",
        lambda *_a: (_ for _ in ()).throw(RuntimeError("migration failed")),
    )

    assert upgrade.main() != 0
    assert not (state / "just-upgraded-from").exists()


# ── against real repositories ────────────────────────────────────────────────

import subprocess  # noqa: E402

import pytest  # noqa: E402


def _git(cwd, *args) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    done = subprocess.run(
        ["git", *identity, *args], cwd=cwd, capture_output=True, text=True, check=True,
    )
    return done.stdout.strip()


def _commit(repo, name: str, content: str) -> None:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", name)


@pytest.fixture
def repos(tmp_path, monkeypatch):
    """A published repository one release ahead of an install of it."""
    import upgrade

    remote = tmp_path / "remote"
    remote.mkdir()
    _git(remote, "init", "-q", "-b", "main")
    _commit(remote, ".gitignore", ".cache/\n")
    _commit(remote, "VERSION", "1.0.0\n")
    install = tmp_path / "install"
    _git(tmp_path, "clone", "-q", str(remote), str(install))
    for key, value in (("user.name", "t"), ("user.email", "t@example.invalid")):
        _git(install, "config", key, value)
    _commit(remote, "VERSION", "1.1.0\n")

    monkeypatch.setattr(upgrade, "_ROOT", install)
    monkeypatch.setattr(upgrade, "VERSION_FILE", install / "VERSION")
    monkeypatch.setattr(upgrade, "MIGRATIONS_DIR", install / "migrations")
    monkeypatch.setattr(upgrade, "_state_dir", lambda: tmp_path / "state")
    monkeypatch.setattr(sys, "argv", ["upgrade.py", "--no-deps"])
    return upgrade, remote, install, tmp_path / "state" / "just-upgraded-from"


def test_upgrade_moves_to_the_release_and_says_whose_it_was(repos) -> None:
    upgrade, _remote, install, marker = repos
    assert upgrade.main() == 0
    assert (install / "VERSION").read_text(encoding="utf-8").strip() == "1.1.0"
    assert marker.read_text(encoding="utf-8").splitlines() == ["1.0.0", install.as_posix()]
    assert not (install / ".cache" / "upgrading-from").exists()
    assert _git(install, "stash", "list") == ""


@pytest.mark.parametrize("work", ["commit", "edit", "new file", "branch"])
def test_an_install_with_work_of_its_own_is_left_alone(repos, capsys, work) -> None:
    """Upgrades start by themselves; a local fix must not vanish from use."""
    upgrade, _remote, install, marker = repos
    if work == "commit":
        _commit(install, "mine.py", "committed = True\n")
    elif work == "edit":
        (install / ".gitignore").write_text(".cache/\nmine\n", encoding="utf-8")
    elif work == "new file":
        (install / "mine.py").write_text("untracked\n", encoding="utf-8")
    else:
        _git(install, "switch", "-qc", "mine")
    before = (_git(install, "rev-parse", "HEAD"), _git(install, "status", "--porcelain"))

    assert upgrade.main() == 5

    assert "mine" in capsys.readouterr().err or work == "edit"
    assert before == (_git(install, "rev-parse", "HEAD"), _git(install, "status", "--porcelain"))
    assert (install / "VERSION").read_text(encoding="utf-8").strip() == "1.0.0"
    assert _git(install, "stash", "list") == ""
    assert not marker.exists()


def test_local_edits_and_local_commits_survive(repos, capsys, monkeypatch) -> None:
    upgrade, _remote, install, _marker = repos
    monkeypatch.setattr(sys, "argv", ["upgrade.py", "--no-deps", "--replace-local"])
    _commit(install, "mine.py", "committed = True\n")
    (install / "VERSION").write_text("1.0.0-local\n", encoding="utf-8")
    (install / "new.txt").write_text("untracked\n", encoding="utf-8")

    assert upgrade.main() == 0

    hints = capsys.readouterr().out
    stash = _git(install, "rev-parse", "refs/stash")
    assert f"stash apply {stash}" in hints
    assert _git(install, "show", f"{stash}^3:new.txt") == "untracked"
    backup = _git(install, "branch", "--list", "backup/*", "--format=%(refname:short)")
    assert backup in hints
    assert _git(install, "show", f"{backup}:mine.py") == "committed = True"


def test_offline_leaves_everything_as_it_was(repos) -> None:
    upgrade, _remote, install, marker = repos
    _git(install, "remote", "set-url", "origin", str(install / "nowhere"))
    (install / "new.txt").write_text("untracked\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        upgrade.main()
    assert (install / "new.txt").exists()
    assert _git(install, "stash", "list") == ""
    assert not marker.exists()


def test_a_failed_migration_is_still_owed_after_the_next_run(repos, capfd) -> None:
    """The second run starts on the new version, so it must remember the old."""
    upgrade, remote, install, marker = repos
    _commit(remote, "migrations/v1.1.0.py", "print('cannot reach the index')\nraise SystemExit(1)\n")

    assert upgrade.main() == 4
    assert "cannot reach the index" in capfd.readouterr().out
    assert not marker.exists()

    _commit(remote, "migrations/v1.1.0.py", "print('migrated')\n")
    assert upgrade.main() == 0
    assert "migrated" in capfd.readouterr().out
    assert marker.read_text(encoding="utf-8").splitlines()[0] == "1.0.0"


def test_without_uv_nothing_is_touched(repos, monkeypatch) -> None:
    upgrade, _remote, install, _marker = repos
    monkeypatch.setattr(sys, "argv", ["upgrade.py"])
    monkeypatch.setattr(upgrade, "_find_uv", lambda: None)
    assert upgrade.main() == 3
    assert (install / "VERSION").read_text(encoding="utf-8").strip() == "1.0.0"
