"""Pull the latest memory-compiler from the remote and reinstall.

The order is chosen so that a failure never costs local work, and never leaves
an upgrade that looks finished but is not:

    1. ``git fetch`` first. Offline, or no such branch → nothing was touched.
    2. Stop when this install holds work of its own: another branch, commits
       the remote does not have, or uncommitted changes. Upgrades also start by
       themselves (``auto_upgrade``), and an unattended one must not take a
       local fix out of service. ``--replace-local`` goes ahead: uncommitted
       changes go to a stash, commits get a ``backup/pre-upgrade-…`` branch.
    3. Note the version we came from in ``.cache/upgrading-from``. It stays
       there until every later step is done, so a run that fails half-way is
       picked up by the next one with the migrations it still owes.
    4. ``git reset --hard`` to the remote tip.
    5. ``uv sync`` for new Python deps.
    6. Migration scripts from ``scripts/migrations/`` for the versions passed.
    7. Write ``~/.memory-compiler/just-upgraded-from`` (old version, then this
       install's folder). The next session-start probe reports ``JUST_UPGRADED``
       from it so the agent renders the "what's new" block.

All output goes to stdout in human-readable form. The exit code reflects
success (0) or failure (non-zero); the caller (the skill) reads the exit code
to decide whether to render "what's new" or to fail loudly. Whatever happens,
the last lines say how to get stashed changes and backed-up commits back.

Usage:
    uv run python scripts/upgrade.py
    uv run python scripts/upgrade.py --replace-local  # also over local work
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Windows consoles default to cp1252, which can't encode the glyphs used in
# progress output ("→", "…") and would raise UnicodeEncodeError on the final
# success line — corrupting the exit code even though the upgrade succeeded.
# Prefer UTF-8 where the stream supports it; fall back to error replacement so
# a non-reconfigurable stream still never crashes on an un-encodable glyph.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (str(_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from check_update import _state_dir  # reuse the same path resolution


VERSION_FILE = _ROOT / "VERSION"
MIGRATIONS_DIR = _ROOT / "scripts" / "migrations"


def _read_version(file: Path) -> str:
    try:
        return file.read_text(encoding="utf-8").strip()
    except OSError:
        return "unknown"


def _pending_file() -> Path:
    """Where an unfinished upgrade remembers the version it started from.

    Inside the install (``.cache/`` is gitignored, so neither the stash nor the
    reset touches it): the state dir in the user's home is shared by every
    project on the machine.
    """
    return _ROOT / ".cache" / "upgrading-from"


def _find_uv() -> str | None:
    """``uv`` sets ``$UV`` for its children; else PATH, else the installer's search."""
    found = os.environ.get("UV") or shutil.which("uv")
    if found:
        return found
    try:
        from install import _find_uv as search_known_folders

        return search_known_folders()
    except Exception:  # noqa: BLE001 — a missing helper must not stop an upgrade
        return None


def _venv_python() -> str:
    """The install's own interpreter, which has the deps a migration imports."""
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
        if (_ROOT / rel).is_file():
            return str(_ROOT / rel)
    return sys.executable


def _child_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)  # let uv pick its own venv
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run(cmd: list[str], *, cwd: Path | None = None, check: bool = True) -> tuple[int, str, str]:
    """Run a subprocess, returning (rc, stdout, stderr)."""
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}"
        )
    return proc.returncode, proc.stdout, proc.stderr


def _local_work(target: str, branch: str) -> list[str]:
    """What the reset to ``target`` would take out of use, one line each."""
    found = []
    current = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=_ROOT)[1].strip()
    if current != branch:
        found.append(f"it is on '{current}' and not on '{branch}'")
    commits = _run(["git", "log", "--format=%h %s", f"{target}..HEAD"], cwd=_ROOT)[1].splitlines()
    if commits:
        found.append(f"{len(commits)} commit(s) that {target} does not have:")
        found += [f"    {line}" for line in commits[:10]]
    files = _run(["git", "status", "--porcelain"], cwd=_ROOT)[1].splitlines()
    if files:
        found.append(f"{len(files)} uncommitted file(s):")
        found += [f"    {line}" for line in files[:10]]
    return found


def _ensure_clean_or_stash() -> str | None:
    """Stash uncommitted changes so the upgrade can reset --hard cleanly.

    Returns the stash commit's id, or None when there was nothing to stash. The
    id, not ``stash@{0}``: linked worktrees share one stash list, so another
    session can push on top of ours before the user reads the hint.
    """
    _, out, _ = _run(["git", "status", "--porcelain"], cwd=_ROOT)
    if not out.strip():
        return None
    before = _run(["git", "rev-parse", "-q", "--verify", "refs/stash"], cwd=_ROOT, check=False)[1]
    message = "memory-compiler-upgrade: pre-upgrade stash"
    _run(["git", "stash", "push", "-u", "-m", message], cwd=_ROOT)
    after = _run(["git", "rev-parse", "-q", "--verify", "refs/stash"], cwd=_ROOT, check=False)[1]
    return after.strip() if after.strip() != before.strip() else None


def _backup_local_commits(target: str) -> str | None:
    """Put a branch on commits ``target`` lacks; the reset would orphan them."""
    _, out, _ = _run(["git", "rev-list", "--count", f"{target}..HEAD"], cwd=_ROOT)
    if not int(out.strip() or 0):
        return None
    name = f"backup/pre-upgrade-{datetime.now():%Y%m%d-%H%M%S}"
    _run(["git", "branch", name, "HEAD"], cwd=_ROOT)
    return name


def _print_restore_hints(stash: str | None, backup: str | None) -> None:
    if stash:
        print("  Your uncommitted changes are in a stash. To get them back:")
        print(f'    git -C "{_ROOT}" stash apply {stash}')
    if backup:
        print("  Commits that were not on the remote are kept on a branch:")
        print(f'    git -C "{_ROOT}" log {backup}')


def _versions_between(old: str, new: str) -> list[Path]:
    """Return migration scripts whose version is in (old, new].

    Filenames are ``v<X>.<Y>.<Z>.sh`` or ``v<X>.<Y>.<Z>.py``. Sorted by
    natural version order (split-on-dot, integer compare).
    """
    if not MIGRATIONS_DIR.exists():
        return []

    def _parse(name: str) -> tuple[int, ...] | None:
        if not name.startswith("v"):
            return None
        body = name[1:].rsplit(".", 1)[0]
        parts = body.split(".")
        try:
            return tuple(int(p) for p in parts)
        except ValueError:
            return None

    old_t = _parse(f"v{old}.x") or ()
    new_t = _parse(f"v{new}.x") or ()
    out: list[tuple[tuple[int, ...], Path]] = []
    for entry in MIGRATIONS_DIR.iterdir():
        if not entry.is_file():
            continue
        if entry.suffix not in (".sh", ".py"):
            continue
        v = _parse(entry.name)
        if v is None:
            continue
        # Pad to common length for comparison
        n = max(len(v), len(old_t), len(new_t))
        vp = v + (0,) * (n - len(v))
        op = old_t + (0,) * (n - len(old_t))
        np = new_t + (0,) * (n - len(new_t))
        if op < vp <= np:
            out.append((vp, entry))
    out.sort(key=lambda kv: kv[0])
    return [p for _, p in out]


def _run_migrations(old: str, new: str) -> None:
    """Run what is owed, with its output going straight to the user.

    Migrations report what they rebuilt, skipped or could not do; captured
    output hid exactly the lines a failed one leaves behind.
    """
    scripts = _versions_between(old, new)
    if not scripts:
        return
    print(f"Running {len(scripts)} migration(s) for {old} → {new}…")
    for script in scripts:
        print(f"  • {script.name}", flush=True)
        interpreter = "bash" if script.suffix == ".sh" else _venv_python()
        rc = subprocess.run(
            [interpreter, str(script)], cwd=str(_ROOT), env=_child_env(),
        ).returncode
        if rc != 0:
            raise RuntimeError(f"migration {script.name} exited {rc}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upgrade the memory compiler to the latest origin/main.",
    )
    parser.add_argument(
        "--no-deps",
        action="store_true",
        help="Skip the post-fetch `uv sync` step. Use only if you already ran it.",
    )
    parser.add_argument(
        "--remote",
        default="origin",
        help="Git remote to pull from (default: origin).",
    )
    parser.add_argument(
        "--branch",
        default="main",
        help="Branch to reset to (default: main).",
    )
    parser.add_argument(
        "--replace-local",
        action="store_true",
        help="Upgrade even when this install has local commits or changes. They are "
             "kept on a backup branch and in a stash, but no longer in use.",
    )
    args = parser.parse_args()

    if not (_ROOT / ".git").exists():
        sys.stderr.write(
            "Error: memory-compiler is not a git checkout — `git clone` install required for self-upgrade.\n"
        )
        return 2

    uv = None if args.no_deps else _find_uv()
    if uv is None and not args.no_deps:
        sys.stderr.write(
            "Error: `uv` was not found, so new dependencies could not be installed. "
            "Nothing was changed.\n"
        )
        return 3

    target = f"{args.remote}/{args.branch}"
    print(f"Memory-compiler upgrade starting (current version: {_read_version(VERSION_FILE)})")
    print(f"  Fetching {target}…", flush=True)
    _run(["git", "fetch", args.remote, args.branch], cwd=_ROOT)

    if not args.replace_local:
        local = _local_work(target, args.branch)
        if local:
            sys.stderr.write(
                f"Not upgraded: {_ROOT} has work of its own. Nothing was changed.\n"
                + "".join(f"  {line}\n" for line in local)
                + "Publish or merge that work first. Or run this again with --replace-local: "
                "it goes to a backup branch and a stash, and the release takes its place.\n"
            )
            return 5

    stash = backup = None
    try:
        stash = _ensure_clean_or_stash()
        backup = _backup_local_commits(target)
        return _install(target, uv)
    finally:
        # On every way out, failures included — that is when it matters.
        _print_restore_hints(stash, backup)


def _install(target: str, uv: str | None) -> int:
    """Move to ``target`` and finish the setup it needs. Returns the exit code."""
    pending = _pending_file()
    old_version = _read_version(pending)
    if old_version in ("", "unknown"):
        old_version = _read_version(VERSION_FILE)
        pending.parent.mkdir(parents=True, exist_ok=True)
        pending.write_text(old_version, encoding="utf-8")
    else:
        print(f"  An earlier upgrade from {old_version} did not finish; completing it.")

    print(f"  Resetting working tree to {target}…")
    _run(["git", "reset", "--hard", target], cwd=_ROOT)
    new_version = _read_version(VERSION_FILE)
    print(f"  Pulled version: {new_version}", flush=True)

    if uv is not None:
        # --frozen: install what the release locked, without uv rewriting
        # uv.lock (a dirty tree, hence a stash, on every later upgrade).
        # --inexact: leave packages we no longer need in place. Removing one
        # fails on Windows while a running MCP server has it loaded.
        proc = subprocess.run(
            [uv, "sync", "--frozen", "--inexact"],
            cwd=str(_ROOT),
            env=_child_env(),
            text=True,
        )
        if proc.returncode != 0:
            sys.stderr.write(
                "uv sync exited non-zero — upgrade is incomplete. If it says a file "
                "is in use, close the Claude Code sessions of this project. Then run "
                "this upgrade again; it continues where it stopped.\n"
            )
            return 3

    try:
        _run_migrations(old_version, new_version)
    except (RuntimeError, OSError) as exc:
        sys.stderr.write(
            f"Migration failed — upgrade is incomplete: {exc}\n"
            "Run this upgrade again after fixing the cause; it repeats the migrations.\n"
        )
        return 4

    if new_version != old_version:
        state = _state_dir()
        state.mkdir(parents=True, exist_ok=True)
        # Every project on this machine reads this folder: the second line says
        # whose upgrade it was.
        (state / "just-upgraded-from").write_text(
            f"{old_version}\n{_ROOT.as_posix()}\n", encoding="utf-8"
        )
    pending.unlink(missing_ok=True)

    print(f"\nUpgrade complete: {old_version} → {new_version}")
    print("  Restart Claude Code so the MCP servers pick up the new code.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
