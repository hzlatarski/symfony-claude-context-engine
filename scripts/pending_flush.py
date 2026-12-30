"""Durable work records for detached session flushes."""

from __future__ import annotations

import json
import hashlib
import os
import sys
import threading
import time
import uuid
from pathlib import Path

from filelock import FileLock

# A job that keeps failing must stop being retried. Without a ceiling one
# permanently-broken job costs an LLM call on every capture hook forever.
#
# Two workers never run the same job: ``flush.py`` holds a machine-wide worker
# lock while it works through this queue, so the records need no lease.
MAX_FLUSH_ATTEMPTS = 5

_MARKER_SUFFIX = ".pending.json"
_PENDING_GLOB = f"*.md{_MARKER_SUFFIX}"
_EXHAUSTED_SUFFIX = "exhausted"


def pending_job_path(context_file: Path) -> Path:
    return context_file.with_name(f"{context_file.name}{_MARKER_SUFFIX}")


def _context_path(marker: Path) -> Path:
    """The context file that belongs to ``marker``, waiting or set aside.

    From the marker's own name and never from the path inside the record: a
    record that was copied from another install, or damaged, would otherwise
    make the worker overwrite or delete a file that is not ours.
    """
    return marker.with_name(marker.name.split(_MARKER_SUFFIX, 1)[0])


def _usable_record(payload: object) -> bool:
    """True when every field has the type the worker relies on."""
    return (
        isinstance(payload, dict)
        and isinstance(payload.get("session_id"), str)
        and isinstance(payload.get("new_cursor"), int)
        and isinstance(payload.get("transcript_archive"), str)
        and isinstance(payload.get("context", ""), str)
        and isinstance(payload.get("start_cursor"), (int, type(None)))
        and isinstance(payload.get("created_at", 0.0), (int, float))
    )


def create_pending_flush(
    state_dir: Path,
    prefix: str,
    context: str,
    session_id: str,
    new_cursor: int,
    transcript_archive: Path,
    start_cursor: int | None = None,
) -> Path:
    """Publish a self-contained job, then materialize its context payload.

    ``start_cursor`` is the turn that ``context`` starts at.
    """
    state_dir.mkdir(parents=True, exist_ok=True)
    session_digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:20]
    job_id = uuid.uuid4().hex
    context_file = state_dir / f"{prefix}-{session_digest}-{job_id}.md"
    queue_pending_flush(
        context_file,
        session_id,
        new_cursor,
        transcript_archive,
        context=context,
        start_cursor=start_cursor,
    )
    _write_context_atomic(context_file, context)
    return context_file


def _write_context_atomic(context_file: Path, context: str) -> None:
    tmp = context_file.with_name(
        f".{context_file.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(context)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, context_file)
    finally:
        tmp.unlink(missing_ok=True)


def _queue_lock(state_dir: Path) -> FileLock:
    """Serialize queue mutations so two hooks cannot race on the same marker."""
    return FileLock(str(state_dir / ".pending-queue.lock"))


def _write_payload_atomic(marker: Path, payload: dict) -> None:
    tmp = marker.with_name(
        f".{marker.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, marker)
    finally:
        tmp.unlink(missing_ok=True)


def queue_pending_flush(
    context_file: Path,
    session_id: str,
    new_cursor: int,
    transcript_archive: Path,
    *,
    context: str | None = None,
    start_cursor: int | None = None,
    attempts: int = 0,
    created_at: float | None = None,
) -> Path:
    """Persist all arguments needed to retry a detached flush."""
    marker = pending_job_path(context_file)
    payload = {
        "context_file": str(context_file),
        "session_id": session_id,
        "new_cursor": new_cursor,
        "transcript_archive": str(transcript_archive),
        "attempts": attempts,
        # Filenames carry a session digest and a random UUID (so untrusted
        # session IDs cannot redirect the write), which makes them useless for
        # ordering. The creation time has to be recorded explicitly.
        "created_at": time.time() if created_at is None else created_at,
    }
    if context is not None:
        payload["context"] = context
    if start_cursor is not None:
        payload["start_cursor"] = start_cursor
    _write_payload_atomic(marker, payload)
    return marker


def record_failed_attempt(context_file: Path) -> int:
    """Count one *confirmed* worker failure against a still-queued job.

    Attempts are counted here, by the worker that actually ran and failed —
    never at hand-out time. A job whose spawn never happened (hook died, the
    process could not be created) must keep its full budget, otherwise the
    durable queue would discard real work that was never once attempted.
    """
    marker = pending_job_path(context_file)
    with _queue_lock(marker.parent):
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        if not isinstance(payload, dict):
            return 0
        attempts = payload.get("attempts", 0)
        attempts = attempts + 1 if isinstance(attempts, int) and attempts >= 0 else 1
        payload["attempts"] = attempts
        try:
            _write_payload_atomic(marker, payload)
        except OSError:
            return 0
        return attempts


def _quarantine(marker: Path, suffix: str, reason: str) -> None:
    """Move an unusable marker aside so it cannot block the whole queue.

    Never deletes. A failed rename leaves the marker exactly where it was: the
    marker is the only record of the session, cursor, and archive path, so
    destroying it on a transient filesystem error would lose the job outright.
    """
    target = marker.with_name(f"{marker.name}.{suffix}")
    try:
        os.replace(marker, target)
    except OSError as exc:
        print(
            f"pending flush {marker.name} could not be quarantined "
            f"({reason}); left in place: {exc}",
            file=sys.stderr,
        )
        return
    print(
        f"pending flush {marker.name} quarantined ({reason}): {target.name}",
        file=sys.stderr,
    )


def load_pending_flushes(
    state_dir: Path, skip: frozenset[str] | set[str] = frozenset(),
) -> list[tuple[Path, dict]]:
    """Return runnable pending jobs, oldest-first by recorded creation time.

    ``skip`` holds marker names the caller already handled in this run.

    A record that is *structurally* unusable is moved aside rather than raised.
    Raising would mean one corrupt file stops every future capture for every
    session, which is far worse than setting one job aside.

    An I/O error is deliberately NOT treated as corruption: a marker that is
    briefly unreadable (antivirus, sharing violation, permissions) is left
    untouched for the next run. Only malformed content is quarantined.
    """
    jobs: list[tuple[Path, dict]] = []
    with _queue_lock(state_dir):
        for marker in sorted(state_dir.glob(_PENDING_GLOB)):
            if marker.name in skip:
                continue
            try:
                raw = marker.read_bytes()
            except OSError as exc:
                print(
                    f"pending flush {marker.name} unreadable, left for retry: {exc}",
                    file=sys.stderr,
                )
                continue
            try:
                payload = json.loads(raw)
            except ValueError as exc:
                _quarantine(marker, "corrupt", f"malformed record: {exc}")
                continue
            if not _usable_record(payload):
                _quarantine(marker, "corrupt", "incomplete record")
                continue

            attempts = payload.get("attempts", 0)
            if not isinstance(attempts, int) or attempts < 0:
                attempts = 0
            payload["attempts"] = attempts
            if attempts >= MAX_FLUSH_ATTEMPTS:
                _quarantine(
                    marker,
                    _EXHAUSTED_SUFFIX,
                    f"{attempts} failed attempts without success",
                )
                continue

            context_file = _context_path(marker)
            payload["context_file"] = str(context_file)
            if not context_file.exists():
                if "context" not in payload:
                    _quarantine(
                        marker, "corrupt", "context missing and unrecoverable"
                    )
                    continue
                try:
                    _write_context_atomic(context_file, payload["context"])
                except OSError as exc:
                    print(
                        f"pending flush {marker.name} context could not be "
                        f"restored, left for retry: {exc}",
                        file=sys.stderr,
                    )
                    continue

            jobs.append((marker, payload))

    jobs.sort(key=lambda item: (item[1].get("created_at") or 0.0, item[0].name))
    return jobs


def remove_pending_flush(context_file: Path) -> None:
    """Drop a finished job: its context payload and its marker."""
    context_file.unlink(missing_ok=True)
    pending_job_path(context_file).unlink(missing_ok=True)


def _read_payload(marker: Path) -> dict | None:
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def remove_covered_flushes(state_dir: Path, session_id: str, cursor: int) -> int:
    """Drop a session's leftover jobs whose turns are already summarized.

    A job's window always starts at the cursor of its time, so every turn below
    the current cursor is in the daily log. That makes older jobs — waiting or
    set aside as exhausted — pure duplicates. The transcript archive keeps the
    text itself. Returns how many jobs were dropped.
    """
    removed = 0
    with _queue_lock(state_dir):
        markers = [
            *state_dir.glob(_PENDING_GLOB),
            *state_dir.glob(f"{_PENDING_GLOB}.{_EXHAUSTED_SUFFIX}"),
        ]
        for marker in markers:
            payload = _read_payload(marker)
            if payload is None or payload.get("session_id") != session_id:
                continue
            job_cursor = payload.get("new_cursor")
            if not isinstance(job_cursor, int) or job_cursor > cursor:
                continue
            try:
                _context_path(marker).unlink(missing_ok=True)
                marker.unlink(missing_ok=True)
            except OSError as exc:
                print(f"pending flush {marker.name} not removed: {exc}", file=sys.stderr)
                continue
            removed += 1
    return removed


def requeue_exhausted_flushes(state_dir: Path) -> int:
    """Give every job that gave up a fresh attempt budget. Returns how many.

    Also one that still has its queue name: the job is set aside only when the
    next worker looks at it, and that would be right after this call.
    """
    requeued = 0
    with _queue_lock(state_dir):
        markers = [
            *state_dir.glob(_PENDING_GLOB),
            *state_dir.glob(f"{_PENDING_GLOB}.{_EXHAUSTED_SUFFIX}"),
        ]
        for marker in sorted(markers):
            payload = _read_payload(marker)
            target = marker.with_name(marker.name.removesuffix(f".{_EXHAUSTED_SUFFIX}"))
            if payload is None:
                continue
            if target == marker:
                attempts = payload.get("attempts", 0)
                if not isinstance(attempts, int) or attempts < MAX_FLUSH_ATTEMPTS:
                    continue
            elif target.exists():
                continue
            payload["attempts"] = 0
            try:
                _write_payload_atomic(target, payload)
                if target != marker:
                    marker.unlink(missing_ok=True)
            except OSError as exc:
                print(f"pending flush {marker.name} not requeued: {exc}", file=sys.stderr)
                continue
            requeued += 1
    return requeued
