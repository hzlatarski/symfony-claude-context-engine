"""Lightweight update-check probe for the memory compiler.

Fetches ``https://raw.githubusercontent.com/hzlatarski/symfony-claude-context-engine/main/VERSION``,
compares against the local ``VERSION`` file, and prints one of:

    JUST_UPGRADED <old> <new>     — marker found from a recent upgrade
    UPGRADE_AVAILABLE <old> <new> — remote VERSION newer than local, or an
                                    upgrade between these two did not finish
    (no output)                   — up to date / snoozed / disabled / cached / offline

Designed to be parsed by the SessionStart hook. Single-line output keeps
the parser trivial; silence on any failure mode means the hook can call
this on every session start without ever blocking the agent.

State directory: ``~/.memory-compiler/``, shared by every project on the machine
    last-update-check    — `<epoch> <remote version>` of the last fetch, 6h TTL
    just-upgraded-from   — written by upgrade.py: previous version, install folder
    update-snoozed       — `<version> <level> <epoch>` for escalating backoff
    config.json          — `{auto_upgrade, update_check}` flags

Env overrides (testing + advanced):
    MEMORY_COMPILER_REMOTE_VERSION_URL  — alternate raw VERSION URL
    MEMORY_COMPILER_STATE_DIR           — alternate state dir
    MEMORY_COMPILER_UPDATE_CHECK        — '0' to disable
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Bootstrap path resolution — same trick as the MCP servers.
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (str(_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Default cache TTL — 6h. Long enough that we don't spam GitHub on every
# session start, short enough that a freshly-published release is picked
# up the same day. ``--force`` busts the cache.
CACHE_TTL_SECONDS = 6 * 3600

# Default request timeout — keep tight so a slow GitHub doesn't stall the
# SessionStart hook, which waits for this at most once per TTL.
REQUEST_TIMEOUT_SECONDS = 3.0

DEFAULT_REMOTE_URL = (
    "https://raw.githubusercontent.com/hzlatarski/"
    "symfony-claude-context-engine/main/VERSION"
)


def _state_dir() -> Path:
    override = os.environ.get("MEMORY_COMPILER_STATE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".memory-compiler"


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _read_config() -> dict:
    cfg_file = _state_dir() / "config.json"
    if not cfg_file.exists():
        return {}
    try:
        return json.loads(cfg_file.read_text(encoding="utf-8")) or {}
    except (OSError, json.JSONDecodeError):
        return {}


def _update_check_enabled() -> bool:
    """Two layers: env var (highest priority) then config.json."""
    env = os.environ.get("MEMORY_COMPILER_UPDATE_CHECK", "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "yes", "on"):
        return True
    cfg = _read_config()
    val = cfg.get("update_check")
    if val is False:
        return False
    return True


def _parse_version(value: str) -> tuple[int, ...] | None:
    """Parse a dotted-int version into a comparable tuple. None on failure."""
    if not value:
        return None
    parts = value.strip().split(".")
    out: list[int] = []
    for part in parts:
        if not part.isdigit():
            return None
        out.append(int(part))
    return tuple(out) if out else None


def _is_newer(remote: str, local: str) -> bool:
    rv = _parse_version(remote)
    lv = _parse_version(local)
    if rv is None or lv is None:
        # Fall back to string inequality if either side isn't dotted-int —
        # still surfaces an upgrade prompt rather than swallowing it.
        return remote != local
    # Pad shorter tuple with zeros so 0.1 and 0.1.0 compare equal.
    n = max(len(rv), len(lv))
    rv = rv + (0,) * (n - len(rv))
    lv = lv + (0,) * (n - len(lv))
    return rv > lv


def _check_snooze(remote_version: str, snooze_file: Path) -> bool:
    """Return True if currently snoozed for this remote version.

    File format: ``<version> <level> <epoch>``. Level durations:
    1=24h, 2=48h, 3+=7d. A new remote version resets the snooze
    automatically (caller writes the new version on ``Not now``).
    """
    if not snooze_file.exists():
        return False
    try:
        raw = snooze_file.read_text(encoding="utf-8").strip().split()
    except OSError:
        return False
    if len(raw) < 3:
        return False
    snoozed_ver, level_s, epoch_s = raw[0], raw[1], raw[2]
    if snoozed_ver != remote_version:
        return False
    try:
        level = int(level_s)
        epoch = int(epoch_s)
    except ValueError:
        return False
    durations = {1: 24 * 3600, 2: 48 * 3600}
    duration = durations.get(level, 7 * 24 * 3600)
    return (time.time() - epoch) < duration


def _read_cache(cache_file: Path) -> tuple[float, str | None]:
    """``(epoch of the last fetch, version it returned)``; ``(0, None)`` if none.

    An empty file is what releases up to 0.16 left behind (they only touched
    it). It says that *a* project asked, not what the answer was, so it counts
    as no answer at all.
    """
    parts = (_read_text(cache_file) or "").split()
    try:
        return float(parts[0]), (parts[1] if len(parts) > 1 else None)
    except (IndexError, ValueError):
        return 0.0, None


def _write_cache(cache_file: Path, version: str | None) -> None:
    try:
        # Rounded down: a time in the future would not count as fresh.
        cache_file.write_text(f"{int(time.time())} {version or ''}".strip(), encoding="utf-8")
    except OSError:
        pass


def _remote_version(cache_file: Path, *, force: bool) -> str | None:
    """The latest release, from the cache while it is fresh.

    The *answer* is cached, not just the fact that somebody asked: with ten
    projects sharing one state folder, a bare timestamp let the first session
    of the day see the update and kept it from the nine others.
    """
    checked_at, cached = _read_cache(cache_file)
    if not force and 0 <= time.time() - checked_at < CACHE_TTL_SECONDS:
        return cached
    # Written before the fetch too: a request that hangs until the hook gives
    # up on it must not be repeated by every following session.
    _write_cache(cache_file, cached)
    url = os.environ.get("MEMORY_COMPILER_REMOTE_VERSION_URL", DEFAULT_REMOTE_URL)
    fetched = _fetch_remote_version(url)
    if fetched is None:
        return cached
    _write_cache(cache_file, fetched)
    return fetched


def _just_upgraded_from(marker_file: Path, local_version: str) -> str | None:
    """The version this install was upgraded from, or None.

    A marker that names another install is that project's to report and to
    clear. One without a folder comes from an upgrade run by 0.16 or older.
    """
    lines = (_read_text(marker_file) or "").splitlines()
    if not lines:
        return None
    if len(lines) > 1 and os.path.normcase(os.path.normpath(lines[1])) != os.path.normcase(str(_ROOT)):
        return None
    if lines[0] != local_version:
        return lines[0]
    marker_file.unlink(missing_ok=True)  # stale: same version
    return None


def _fetch_remote_version(url: str) -> str | None:
    """Fetch the remote VERSION file. Returns None on any failure (offline,
    404, malformed) — silence is the right default at session start.

    ``file://`` URLs are supported as a convenience for offline mirrors,
    air-gapped environments, and the smoke-test suite. Everything else
    is delegated to httpx.
    """
    if url.startswith("file://"):
        try:
            from urllib.parse import urlparse
            from urllib.request import url2pathname

            path = url2pathname(urlparse(url).path)
            text = Path(path).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            return None
        return text if (text and len(text) <= 64) else None

    try:
        import httpx
    except ImportError:
        return None
    try:
        resp = httpx.get(url, timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=True)
    except Exception:
        return None
    if resp.status_code != 200:
        return None
    text = resp.text.strip()
    # Sanity-cap: a real VERSION file is <30 chars. Anything larger is
    # almost certainly an error page slipping through.
    if not text or len(text) > 64:
        return None
    return text


def probe(*, force: bool = False) -> str | None:
    """One status line for the hook, or None when there is nothing to say."""
    local_version = _read_text(_ROOT / "VERSION")
    if not local_version or not _update_check_enabled():
        return None

    state = _state_dir()
    state.mkdir(parents=True, exist_ok=True)

    # JUST_UPGRADED takes priority over a fresh check — the agent should
    # surface "what's new" before considering further upgrades. The skill
    # deletes the marker after rendering.
    previous = _just_upgraded_from(state / "just-upgraded-from", local_version)
    if previous:
        return f"JUST_UPGRADED {previous} {local_version}"

    # VERSION is already the new one while the dependencies or migrations that
    # belong to it are still missing, so comparing versions would say nothing.
    unfinished = _read_text(_ROOT / ".cache" / "upgrading-from")
    if unfinished:
        return f"UPGRADE_AVAILABLE {unfinished} {local_version}"

    snooze_file = state / "update-snoozed"
    if force:
        snooze_file.unlink(missing_ok=True)

    remote_version = _remote_version(state / "last-update-check", force=force)
    if remote_version is None or not _is_newer(remote_version, local_version):
        return None
    if _check_snooze(remote_version, snooze_file):
        return None
    return f"UPGRADE_AVAILABLE {local_version} {remote_version}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Probe the remote VERSION and emit one update-status line.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass the 6h cache and any active snooze.",
    )
    parser.add_argument(
        "--print-current",
        action="store_true",
        help="Print the local VERSION instead of running a check.",
    )
    args = parser.parse_args()

    if args.print_current:
        print(_read_text(_ROOT / "VERSION") or "unknown")
        return 0
    try:
        line = probe(force=args.force)
    except OSError:  # state folder not writable — never the caller's problem
        return 0
    if line:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
