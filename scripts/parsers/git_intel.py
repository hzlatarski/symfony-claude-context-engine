"""Git intelligence: hotspots, co-change, ownership.

Parses ``git log``, computes temporal-decay-weighted hotspot scores and
detects co-change partners. Cached to knowledge/git-intel.json and invalidated
on HEAD change; the raw log is kept too, so a new commit costs one short
``git log old..new`` instead of six months of history.

Inspired by Repowise's algorithms but adapted for any git repo — no
language-specific AST required.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Analysis window — how far back we look
WINDOW_DAYS = 180

# Temporal decay half-life in days
DECAY_TAU = 180.0

# Only count a file as co-change partner if they appeared together >= this many times
MIN_COCHANGE_COUNT = 2

# First line of the kept raw log. Bump the version when the log format changes.
_LOG_HEADER = "git-log v1 "


def _git(project_root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=str(project_root),
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _git_log(project_root: Path, revisions: str) -> str:
    """``git log --numstat`` of the analysis window.

    Without rename detection a moved file counts under its old and its new
    name. With it, git prints ``src/{Old => New}/X.php``, which is no file.
    """
    return _git(
        project_root, "log", "--numstat", "--no-renames", "--no-merges",
        f"--since={WINDOW_DAYS}.days.ago", "--format=__COMMIT__%H|%ae|%aI|%ct|%s", revisions, "--",
    )


def _read_log(project_root: Path, head: str, log_file: Path | None) -> str:
    """The raw log up to ``head``, extended from ``log_file`` when that is possible."""
    old_head, old_log = "", ""
    if log_file is not None:
        try:
            first, _, old_log = log_file.read_text(encoding="utf-8").partition("\n")
        except (OSError, UnicodeDecodeError):
            first = ""
        if first.startswith(_LOG_HEADER):
            old_head = first[len(_LOG_HEADER):]
    if old_head == head:
        return old_log
    log = None
    if old_head:
        try:
            # Fails when old_head is not part of the new history (rebase,
            # other branch, pruned commit): then only a full read is right.
            _git(project_root, "merge-base", "--is-ancestor", old_head, head)
            log = _git_log(project_root, f"{old_head}..{head}") + old_log
        except subprocess.CalledProcessError:
            log = None
    if log is None:
        log = _git_log(project_root, head)
    if log_file is not None:
        _write(log_file, f"{_LOG_HEADER}{head}\n{log}")
    return log


def _write(path: Path, text: str) -> None:
    """Replace ``path`` in one step. A cache that cannot be written is no error."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)


def _git_head(project_root: Path) -> str:
    return _git(project_root, "rev-parse", "HEAD").strip()


def _parse_git_log(raw: str) -> tuple[dict, list]:
    """Parse --numstat output.

    Returns:
        per_file: {file_path: {'commits': [(sha, date, age_days, msg, author), ...]}}
        commits:  [(sha, date, age_days, msg, author, [file1, file2, ...])]
    """
    now = datetime.now(timezone.utc)
    # The kept part of the log can hold commits that left the window since.
    oldest = (now - timedelta(days=WINDOW_DAYS)).timestamp()
    per_file: dict[str, dict] = defaultdict(lambda: {"commits": []})
    commits: list = []

    current_sha = None
    current_author = None
    current_date = None
    current_age = 0.0
    current_msg = ""
    current_files: list[str] = []

    def flush_commit():
        if current_sha and current_files:
            commits.append((current_sha, current_date, current_age, current_msg, current_author, list(current_files)))

    for line in raw.splitlines():
        if line.startswith("__COMMIT__"):
            flush_commit()
            header = line[len("__COMMIT__"):]
            parts = header.split("|", 4)
            current_files = []
            if len(parts) != 5 or not parts[3].isdigit() or int(parts[3]) < oldest:
                current_sha = None
                continue
            current_sha, current_author, date_str, _committed, current_msg = parts
            try:
                current_date = datetime.fromisoformat(date_str)
                current_age = (now - current_date).total_seconds() / 86400.0
            except ValueError:
                current_date = now
                current_age = 0.0
        elif line.strip() and current_sha:
            # numstat line: added\tdeleted\tpath
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                added = int(parts[0]) if parts[0] != "-" else 0
                deleted = int(parts[1]) if parts[1] != "-" else 0
            except ValueError:
                added = deleted = 0
            path = parts[2]
            current_files.append(path)
            per_file[path]["commits"].append(
                (current_sha, current_date, current_age, current_msg, current_author, added, deleted)
            )

    flush_commit()
    return dict(per_file), commits


def parse(project_root: Path, log_file: Path | None = None) -> dict:
    """Run the git intelligence pass.

    Seconds for the whole window; well under one when ``log_file`` holds the
    log of an earlier run.
    """
    head = _git_head(project_root)
    per_file, commits = _parse_git_log(_read_log(project_root, head, log_file))

    # Compute hotspot score per file: sum of exp(-age/tau) across commits
    hotspot_list: list[dict] = []
    for path, data in per_file.items():
        commits_total = len(data["commits"])
        score = 0.0
        added_90d = 0
        deleted_90d = 0
        commits_30d = 0
        commits_90d = 0
        authors: dict[str, int] = defaultdict(int)

        for sha, date, age, msg, author, added, deleted in data["commits"]:
            score += math.exp(-age / DECAY_TAU)
            if age <= 30:
                commits_30d += 1
            if age <= 90:
                commits_90d += 1
                added_90d += added
                deleted_90d += deleted
            authors[author] += 1

        primary_owner = max(authors.items(), key=lambda kv: kv[1])[0] if authors else ""
        # Derive a display name from email local part
        primary_owner_name = primary_owner.split("@")[0] if "@" in primary_owner else primary_owner

        hotspot_list.append({
            "file": path,
            "score": round(score, 4),
            "commits_total": commits_total,
            "commits_30d": commits_30d,
            "commits_90d": commits_90d,
            "lines_added_90d": added_90d,
            "lines_deleted_90d": deleted_90d,
            "primary_owner": primary_owner_name,
            "bus_factor": len(authors),
            "co_change_partners": [],  # filled below
        })

    hotspot_list.sort(key=lambda h: h["score"], reverse=True)

    # Co-change detection: for each commit, every pair of files is a co-change
    pair_counts: dict[tuple[str, str], float] = defaultdict(float)
    for sha, date, age, msg, author, files in commits:
        # Skip commits that touch too many files (likely cleanups / refactors)
        if len(files) > 15:
            continue
        weight = math.exp(-age / DECAY_TAU)
        for i, a in enumerate(files):
            for b in files[i + 1:]:
                key = (a, b) if a < b else (b, a)
                pair_counts[key] += weight

    # Attach co-change partners to each file's hotspot entry (top 5)
    file_to_partners: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (a, b), weight in pair_counts.items():
        if weight < MIN_COCHANGE_COUNT:
            continue
        file_to_partners[a].append((b, weight))
        file_to_partners[b].append((a, weight))

    file_to_hotspot = {h["file"]: h for h in hotspot_list}
    for path, partners in file_to_partners.items():
        if path not in file_to_hotspot:
            continue
        partners.sort(key=lambda kv: kv[1], reverse=True)
        file_to_hotspot[path]["co_change_partners"] = [
            {"file": p, "score": round(s, 2)} for p, s in partners[:5]
        ]

    # Stats
    stats = {
        "total_files_tracked": len(per_file),
        "hotspot_count": len(hotspot_list),
        "analysis_window_days": WINDOW_DAYS,
    }

    return {
        "head": head[:12],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hotspots": hotspot_list,
        "stats": stats,
    }


_loaded: tuple[Path, dict] | None = None


def load_or_parse(
    project_root: Path, cache_file: Path | None = None, log_file: Path | None = None,
) -> dict:
    """Return cached intel if HEAD matches, else rebuild and write cache."""
    global _loaded
    if cache_file is None:
        cache_file = project_root / "knowledge" / "git-intel.json"

    head = _git_head(project_root)[:12]
    if _loaded is not None and _loaded[0] == cache_file and _loaded[1].get("head") == head:
        return _loaded[1]
    result = _load(cache_file, head)
    if result is None:
        result = parse(project_root, log_file)
        _write(cache_file, json.dumps(result))
    _loaded = (cache_file, result)
    return result


def _load(cache_file: Path, head: str) -> dict | None:
    """The cached intel, or None when it is missing, damaged or for another HEAD."""
    try:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cached if isinstance(cached, dict) and cached.get("head") == head else None


def summary(project_root: Path) -> str:
    """Fast summary — read the cache file if it exists, don't rebuild."""
    cache_file = project_root / "knowledge" / "git-intel.json"
    if not cache_file.exists():
        return "git intel not yet built — run get_hotspots() to generate"
    try:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return "git intel cache unreadable"

    top_hotspots = cached.get("hotspots", [])[:3]
    if not top_hotspots:
        return "no hotspots"

    parts = []
    for h in top_hotspots:
        short = h["file"].split("/")[-1]
        parts.append(f"{short} ({h['commits_total']}c)")
    return "Hotspots: " + ", ".join(parts)
