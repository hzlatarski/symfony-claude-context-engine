"""The update check, whose state folder is shared by every project."""
from __future__ import annotations

import time

import pytest

import check_update


@pytest.fixture
def install(tmp_path, monkeypatch):
    """``install(version)`` switches to a project on that version."""
    state = tmp_path / "state"
    monkeypatch.setenv("MEMORY_COMPILER_STATE_DIR", str(state))
    monkeypatch.delenv("MEMORY_COMPILER_UPDATE_CHECK", raising=False)

    def switch(version: str, name: str = "project"):
        root = tmp_path / name
        root.mkdir(exist_ok=True)
        (root / "VERSION").write_text(version, encoding="utf-8")
        monkeypatch.setattr(check_update, "_ROOT", root)
        return root

    switch.state = state
    return switch


@pytest.fixture
def remote(monkeypatch):
    """The published version, and how often it was asked for."""
    class Remote:
        version: str | None = "1.1.0"
        requests = 0

        def fetch(self, _url):
            self.requests += 1
            return self.version

    server = Remote()
    monkeypatch.setattr(check_update, "_fetch_remote_version", server.fetch)
    return server


def test_every_project_hears_about_the_update_from_one_request(install, remote):
    for name in ("one", "two", "three"):
        install("1.0.0", name)
        assert check_update.probe() == "UPGRADE_AVAILABLE 1.0.0 1.1.0"
    assert remote.requests == 1


def test_an_answer_counts_in_the_second_it_was_saved(install, remote, monkeypatch):
    monkeypatch.setattr(check_update.time, "time", lambda: 1_800_000_000.7)
    install("1.0.0")
    check_update.probe()
    check_update.probe()
    assert remote.requests == 1


def test_an_upgraded_project_is_silent_while_the_others_are_not(install, remote):
    install("1.0.0", "old")
    assert check_update.probe()
    install("1.1.0", "new")
    assert check_update.probe() is None


def test_the_marker_of_an_older_release_counts_as_no_answer(install, remote):
    """0.16 and older only touched the file."""
    install("1.0.0")
    install.state.mkdir()
    (install.state / "last-update-check").touch()
    assert check_update.probe() == "UPGRADE_AVAILABLE 1.0.0 1.1.0"


def test_offline_keeps_the_last_answer_and_does_not_ask_again(install, remote):
    install("1.0.0")
    check_update.probe()
    cache = install.state / "last-update-check"
    cache.write_text(f"{time.time() - 7 * 3600:.0f} 1.1.0", encoding="utf-8")
    remote.version = None
    assert check_update.probe() == "UPGRADE_AVAILABLE 1.0.0 1.1.0"
    assert check_update.probe() == "UPGRADE_AVAILABLE 1.0.0 1.1.0"
    assert remote.requests == 2


def test_an_interrupted_request_is_not_repeated_by_the_next_session(install, remote, monkeypatch):
    install("1.0.0")

    def killed(_url):
        raise KeyboardInterrupt

    monkeypatch.setattr(check_update, "_fetch_remote_version", killed)
    with pytest.raises(KeyboardInterrupt):
        check_update.probe()
    monkeypatch.setattr(check_update, "_fetch_remote_version", remote.fetch)
    assert check_update.probe() is None
    assert remote.requests == 0


def test_just_upgraded_is_reported_to_the_upgraded_project_only(install, remote):
    mine = install("1.1.0", "mine")
    install.state.mkdir()
    marker = install.state / "just-upgraded-from"
    marker.write_text(f"1.0.0\n{mine.as_posix()}\n", encoding="utf-8")

    install("1.1.0", "other")
    assert check_update.probe() is None
    assert marker.exists()
    install("1.1.0", "mine")
    assert check_update.probe() == "JUST_UPGRADED 1.0.0 1.1.0"


def test_an_upgrade_that_stopped_half_way_is_offered_again(install, remote):
    root = install("1.1.0")
    (root / ".cache").mkdir()
    (root / ".cache" / "upgrading-from").write_text("1.0.0", encoding="utf-8")
    assert check_update.probe() == "UPGRADE_AVAILABLE 1.0.0 1.1.0"


def test_a_marker_written_by_an_older_upgrade_still_works(install, remote):
    install("1.1.0")
    install.state.mkdir()
    marker = install.state / "just-upgraded-from"
    marker.write_text("1.0.0", encoding="utf-8")
    assert check_update.probe() == "JUST_UPGRADED 1.0.0 1.1.0"
    marker.write_text("1.1.0", encoding="utf-8")
    assert check_update.probe() is None
    assert not marker.exists()


def test_snooze_and_force(install, remote):
    install("1.0.0")
    install.state.mkdir()
    (install.state / "update-snoozed").write_text(f"1.1.0 1 {time.time():.0f}", encoding="utf-8")
    assert check_update.probe() is None
    assert check_update.probe(force=True) == "UPGRADE_AVAILABLE 1.0.0 1.1.0"
    assert check_update.probe() == "UPGRADE_AVAILABLE 1.0.0 1.1.0"


def test_a_hanging_request_does_not_hold_up_the_session(monkeypatch):
    import importlib.util
    import threading
    from pathlib import Path

    from scripts import check_update as imported_by_the_hook

    path = Path(__file__).parent.parent / "hooks" / "session-start.py"
    spec = importlib.util.spec_from_file_location("session_start_hook", path)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)

    release = threading.Event()
    monkeypatch.setattr(hook, "UPDATE_PROBE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(imported_by_the_hook, "probe", lambda: release.wait(10))
    try:
        assert hook.get_update_notice() is None
    finally:
        release.set()

    monkeypatch.setattr(hook, "UPDATE_PROBE_TIMEOUT_S", 5)
    monkeypatch.setattr(imported_by_the_hook, "probe", lambda: "UPGRADE_AVAILABLE 1.0.0 1.1.0")
    assert "v1.0.0 → v1.1.0" in hook.get_update_notice()
