"""Tests for install.py hook generation and repair.

Regression cover for the 2026-07-26 incident: the installer emitted hook
commands calling a bare ``uv``, which Git Bash on Windows cannot resolve. Hooks
failed silently and three projects stopped capturing knowledge — two for about
a month, one had never captured anything.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def inst() -> types.ModuleType:
    """Load install.py without executing main()."""
    src = (_ROOT / "install.py").read_text(encoding="utf-8")
    mod = types.ModuleType("install_under_test")
    mod.__file__ = str(_ROOT / "install.py")
    saved = sys.argv
    sys.argv = ["install.py"]
    try:
        exec(compile(src, str(_ROOT / "install.py"), "exec"), mod.__dict__)
    finally:
        sys.argv = saved
    return mod


BARE = "cd .claude/memory-compiler && uv run python hooks/session-end.py"


# ── command construction ─────────────────────────────────────────────────────

def test_generated_hooks_do_not_depend_on_uv_path(inst, monkeypatch) -> None:
    monkeypatch.setattr(inst, "_find_uv", lambda: "C:\\tools\\uv\\uv.exe")
    for entries in inst._build_hooks().values():
        command = entries[0]["hooks"][0]["command"]
        assert ".venv/Scripts/python.exe" in command
        assert "uv run" not in command
        assert not inst._is_broken_uv_command(command), command


def test_generated_hooks_execute_project_virtualenv_python(inst) -> None:
    for entries in inst._build_hooks().values():
        command = entries[0]["hooks"][0]["command"]
        assert "uv run" not in command
        assert ".venv/" in command
        assert "python" in command.lower()


def test_prefix_never_degrades_to_bare_uv_when_uv_is_absent(inst, monkeypatch) -> None:
    monkeypatch.setattr(inst, "_find_uv", lambda: None)
    prefix = inst._uv_hook_prefix()
    assert "uv run" not in prefix
    assert ".venv/Scripts/python.exe" in prefix


def test_prefix_unsets_virtualenv(inst) -> None:
    # An activated venv makes uv resolve the wrong environment.
    assert "unset VIRTUAL_ENV" in inst._uv_hook_prefix()


def test_build_hooks_covers_every_spec(inst) -> None:
    built = inst._build_hooks()
    assert set(built) == {event for event, _s, _t in inst._HOOK_SPECS}
    for event, script, timeout in inst._HOOK_SPECS:
        entry = built[event][0]["hooks"][0]
        assert entry["command"].endswith(script)
        assert entry["timeout"] == timeout


def test_hooks_find_the_engine_from_a_subfolder(inst) -> None:
    assert inst._uv_hook_prefix().startswith('cd "${CLAUDE_PROJECT_DIR:-.}/.claude/memory-compiler"')


# ── ownership / brokenness predicates ────────────────────────────────────────

def test_bare_uv_is_broken_but_prefixed_is_not(inst) -> None:
    assert inst._is_broken_uv_command(BARE)
    assert not inst._is_broken_uv_command(
        'cd .claude/memory-compiler && PATH="$PATH:/c/uv" uv run python hooks/session-end.py'
    )


@pytest.mark.parametrize("command", [
    # An incidental "PATH=" substring must not mask a genuinely dead hook —
    # otherwise it is never repaired and the project silently stops capturing.
    "cd .claude/memory-compiler && MYPATH=x && uv run python hooks/session-end.py",
    "cd .claude/memory-compiler && echo PATH=missing && uv run python hooks/session-end.py",
])
def test_incidental_path_substring_still_counts_as_broken(inst, command) -> None:
    assert inst._is_broken_uv_command(command)


def test_user_hook_sharing_our_filename_is_not_ours(inst) -> None:
    """The suffix-collision hijack: must not claim someone else's hook."""
    assert not inst._is_our_hook(
        "python .claude/my/hooks/session-end.py", "hooks/session-end.py"
    )
    assert inst._is_our_hook(BARE, "hooks/session-end.py")


@pytest.mark.parametrize("command", [
    # Recognising these matters: an unrecognised hook of ours gets a second
    # copy appended, so the event fires twice.
    "cd .claude\\memory-compiler && uv run python hooks\\session-end.py",
    "cd .claude/memory-compiler && uv run python hooks/session-end.py 2>>hook.err",
    "cd C:/project/.claude/memory-compiler && uv run python hooks/session-end.py",
])
def test_our_hook_recognised_across_spellings(inst, command) -> None:
    assert inst._is_our_hook(command, "hooks/session-end.py")


@pytest.mark.parametrize("entry", [
    {"hooks": []}, {"hooks": "nonsense"}, {}, "not-a-dict", {"hooks": [{}]},
])
def test_malformed_entries_do_not_raise(inst, entry) -> None:
    assert inst._inner_hooks(entry) == []


def test_a_neighbour_in_the_same_entry_is_not_overwritten(inst, tmp_path) -> None:
    """The repair once went to the first hook of the entry, whoever's it was."""
    existing = {"hooks": {"SessionEnd": [{"matcher": "", "hooks": [
        {"type": "command", "command": "echo unrelated"},
        {"type": "command", "command": BARE},
    ]}]}}
    _settings(tmp_path).write_text(json.dumps(existing), encoding="utf-8")

    data = _run_merge(inst, tmp_path)

    assert len(data["hooks"]["SessionEnd"]) == 1
    neighbour, ours = data["hooks"]["SessionEnd"][0]["hooks"]
    assert neighbour["command"] == "echo unrelated"
    assert ours["command"].endswith("hooks/session-end.py")
    assert not inst._is_broken_uv_command(ours["command"])


# ── merge behaviour ──────────────────────────────────────────────────────────

def _settings(tmp_path: Path) -> Path:
    (tmp_path / ".claude").mkdir(parents=True, exist_ok=True)
    return tmp_path / ".claude" / "settings.json"


def _run_merge(inst, tmp_path: Path) -> dict:
    inst.CLAUDE_DIR = tmp_path / ".claude"
    inst.PROJECT_ROOT = tmp_path
    inst.merge_settings_json()
    return json.loads(_settings(tmp_path).read_text(encoding="utf-8"))


def test_fresh_install_writes_all_hooks(inst, tmp_path: Path) -> None:
    _settings(tmp_path)
    data = _run_merge(inst, tmp_path)
    assert sum(len(v) for v in data["hooks"].values()) == len(inst._HOOK_SPECS)


def test_stale_bare_uv_hooks_are_repaired_without_duplicating(inst, tmp_path) -> None:
    stale = {"hooks": {
        event: [{"matcher": "", "hooks": [{
            "type": "command",
            "command": f"cd .claude/memory-compiler && uv run python {script}",
            "timeout": timeout,
        }]}]
        for event, script, timeout in inst._HOOK_SPECS
    }}
    _settings(tmp_path).write_text(json.dumps(stale), encoding="utf-8")

    data = _run_merge(inst, tmp_path)

    commands = [b["hooks"][0]["command"] for v in data["hooks"].values() for b in v]
    assert len(commands) == len(inst._HOOK_SPECS), "must repair, not duplicate"
    assert not any(inst._is_broken_uv_command(c) for c in commands)


def test_merge_is_idempotent(inst, tmp_path: Path) -> None:
    _settings(tmp_path)
    first = _run_merge(inst, tmp_path)
    assert _run_merge(inst, tmp_path) == first


def test_deliberate_customisation_is_preserved(inst, tmp_path: Path) -> None:
    """A working custom command must survive a re-run."""
    custom = ('cd .claude/memory-compiler && FOO=1 && PATH="$PATH:/c/uv" '
              'uv run python hooks/session-end.py')
    existing = {"hooks": {"SessionEnd": [
        {"matcher": "", "hooks": [{"type": "command", "command": custom, "timeout": 99}]}
    ]}}
    _settings(tmp_path).write_text(json.dumps(existing), encoding="utf-8")

    data = _run_merge(inst, tmp_path)

    session_end = [b["hooks"][0] for b in data["hooks"]["SessionEnd"]]
    assert any(h["command"] == custom and h["timeout"] == 99 for h in session_end)


def test_unrelated_user_hook_is_left_alone(inst, tmp_path: Path) -> None:
    """A user hook whose filename collides must not be rewritten."""
    theirs = "python .claude/my/hooks/session-end.py"
    existing = {"hooks": {"SessionEnd": [
        {"matcher": "", "hooks": [{"type": "command", "command": theirs, "timeout": 7}]}
    ]}}
    _settings(tmp_path).write_text(json.dumps(existing), encoding="utf-8")

    data = _run_merge(inst, tmp_path)

    commands = [b["hooks"][0]["command"] for b in data["hooks"]["SessionEnd"]]
    assert theirs in commands, "user's own hook must survive untouched"
    assert len(commands) == 2, "ours should be added alongside theirs"


def test_malformed_existing_entry_does_not_abort_install(inst, tmp_path: Path) -> None:
    existing = {"hooks": {"SessionEnd": [{"matcher": "", "hooks": []}]}}
    _settings(tmp_path).write_text(json.dumps(existing), encoding="utf-8")

    data = _run_merge(inst, tmp_path)  # must not raise IndexError

    commands = [h["command"] for b in data["hooks"]["SessionEnd"] for h in inst._inner_hooks(b)]
    assert any(c.endswith("hooks/session-end.py") for c in commands)


def test_backslash_spelled_hook_is_repaired_not_duplicated(inst, tmp_path) -> None:
    """A Windows-spelled command must be recognised as ours, else it doubles."""
    existing = {"hooks": {"SessionEnd": [{"matcher": "", "hooks": [{
        "type": "command",
        "command": "cd .claude\\memory-compiler && uv run python hooks\\session-end.py",
        "timeout": 10,
    }]}]}}
    _settings(tmp_path).write_text(json.dumps(existing), encoding="utf-8")

    data = _run_merge(inst, tmp_path)

    commands = [b["hooks"][0]["command"] for b in data["hooks"]["SessionEnd"]]
    assert len(commands) == 1, "must repair in place, not append a second copy"
    assert not inst._is_broken_uv_command(commands[0])


def test_every_shipped_hook_file_is_registered(inst) -> None:
    """A hook that ships but is never wired is dead weight.

    hooks/user-prompt-submit.py shipped in every install yet went unregistered,
    so 4 of 7 projects silently lacked auto-injection.
    """
    shipped = {p.name for p in (_ROOT / "hooks").glob("*.py")
               if not p.name.startswith("_")}
    registered = {Path(script).name for _e, script, _t in inst._HOOK_SPECS}
    assert shipped == registered, f"unregistered hook files: {shipped - registered}"


@pytest.mark.parametrize("former", [
    'cd .claude/memory-compiler && unset VIRTUAL_ENV && PATH="$PATH:/c/uv" uv run python hooks/session-end.py',
    'cd .claude/memory-compiler && unset VIRTUAL_ENV && ".venv/Scripts/python.exe" hooks/session-end.py',
    'cd .claude/memory-compiler && unset VIRTUAL_ENV && ".venv/bin/python" hooks/session-end.py',
])
def test_what_older_installers_wrote_is_brought_up_to_date(inst, tmp_path, former) -> None:
    existing = {"hooks": {"SessionEnd": [
        {"matcher": "", "hooks": [{"type": "command", "command": former, "timeout": 30}]}
    ]}}
    _settings(tmp_path).write_text(json.dumps(existing), encoding="utf-8")

    data = _run_merge(inst, tmp_path)

    (entry,) = data["hooks"]["SessionEnd"]
    assert entry["hooks"][0]["command"] == f"{inst._uv_hook_prefix()} hooks/session-end.py"
    assert entry["hooks"][0]["timeout"] == 30


@pytest.mark.parametrize("content", ['{"permissions": {"allow": ["x"]},}', "[]", '{"hooks": []}'])
def test_unreadable_settings_are_never_replaced(inst, tmp_path, content) -> None:
    path = _settings(tmp_path)
    path.write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit):
        _run_merge(inst, tmp_path)
    assert path.read_text(encoding="utf-8") == content


def test_other_settings_and_their_language_are_kept(inst, tmp_path) -> None:
    path = _settings(tmp_path)
    path.write_text('{"model": "opus", "note": "Grüße"}', encoding="utf-8")
    data = _run_merge(inst, tmp_path)
    assert data["model"] == "opus"
    assert "Grüße" in path.read_text(encoding="utf-8")
    assert list(path.parent.iterdir()) == [path], "no temporary file may stay behind"


# ── MCP servers ──────────────────────────────────────────────────────────────

@pytest.fixture
def home(inst, tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(inst, "PROJECT_ROOT", tmp_path / "My Project")
    return tmp_path


def _servers(home) -> dict:
    return json.loads((home / ".claude.json").read_text(encoding="utf-8"))["mcpServers"]


def test_servers_start_without_uv_and_keep_the_users_env(inst, home) -> None:
    (home / ".claude.json").write_text(json.dumps({"mcpServers": {
        "other": {"command": "x"},
        "my-project-knowledge": {
            "type": "stdio", "command": "uv", "args": ["run"],
            "env": {"MEMORY_COMPILER_LINKED_PROJECTS": "/a"},
        },
    }}), encoding="utf-8")

    inst.merge_mcp_json()

    servers = _servers(home)
    assert servers["other"] == {"command": "x"}
    assert set(servers) == {"other", "my-project-knowledge", "my-project-code-intel"}
    ours = servers["my-project-knowledge"]
    assert ours["env"] == {"MEMORY_COMPILER_LINKED_PROJECTS": "/a"}
    assert ours["type"] == "stdio"
    assert "/.venv/" in ours["command"]
    (script,) = ours["args"]
    assert Path(script).is_file() and Path(script).is_absolute()


def test_a_second_run_writes_nothing(inst, home) -> None:
    (home / ".claude.json").write_text("{}", encoding="utf-8")
    inst.merge_mcp_json()
    before = {p.name: p.read_bytes() for p in home.iterdir()}
    inst.merge_mcp_json()
    assert {p.name: p.read_bytes() for p in home.iterdir()} == before


# ── CLAUDE.md and the memory folder ──────────────────────────────────────────

def _patch(inst, monkeypatch, tmp_path, content: str) -> bytes:
    path = tmp_path / ".claude" / "CLAUDE.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode("utf-8"))
    monkeypatch.setattr(inst, "CLAUDE_DIR", path.parent)
    monkeypatch.setattr(inst, "PROJECT_ROOT", tmp_path)
    inst.patch_claude_md()
    return path.read_bytes()


def test_claude_md_names_the_servers_as_they_are_registered(inst, monkeypatch, tmp_path) -> None:
    root = tmp_path / "My Project"
    text = _patch(inst, monkeypatch, root, "# Rules\n").decode("utf-8")
    assert "mcp__my-project-code-intel__<tool>" in text
    assert "mcp__my-project-knowledge__<tool>" in text
    assert "@SLUG@" not in text
    again = _patch(inst, monkeypatch, root, text).decode("utf-8")
    assert again == text


def test_claude_md_written_by_hand_and_line_ends_are_respected(inst, monkeypatch, tmp_path) -> None:
    root = tmp_path / "Shop"
    own = "Use mcp__shop-code-intel__explore first.\n"
    assert _patch(inst, monkeypatch, root, own) == own.encode("utf-8")
    assert b"\r" not in _patch(inst, monkeypatch, root, "# Rules\n")
    assert _patch(inst, monkeypatch, root, "# Rules\r\n").startswith(b"# Rules\r\n")


def test_memory_folder_of_a_similarly_named_project_is_not_offered(inst, home) -> None:
    (home / ".claude" / "projects" / "c--www-AiTutor").mkdir(parents=True)
    assert inst._find_existing_memory_dir(Path("/srv/Tutor")) is None
    found = inst._find_existing_memory_dir(Path("/elsewhere/AiTutor"))
    assert found == home / ".claude" / "projects" / "c--www-AiTutor" / "memory"


def test_memory_slug_keeps_the_leading_dash(inst) -> None:
    from pathlib import PurePosixPath

    assert inst._claude_memory_slug(PurePosixPath("/home/me/some proj")) == "-home-me-some-proj"
