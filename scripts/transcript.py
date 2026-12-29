"""Shared transcript reader for the flush hooks.

``session-end.py`` and ``pre-compact.py`` both need to turn a Claude Code JSONL
transcript into a markdown context blob for flush.py. They used to carry
byte-identical copies of this function, which is how one of them could grow a
turn cursor while the other kept re-reading from turn zero. One copy, here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from config import KNOWLEDGE_DIR
from filelock import FileLock

DEFAULT_MAX_TURNS: int | None = None
DEFAULT_MAX_CONTEXT_CHARS: int | None = None
TRANSCRIPT_CHUNK_CHARS = 6_000
TRANSCRIPT_CHUNK_OVERLAP = 256
# A URL gets a chunk of its own, so that it is found whole even when the text
# around it is split in the middle of it. Every long identifier used to get one
# too; those were 48% of all transcript chunks, and exact search finds them in
# the message text anyway.
_EXACT_REFERENCE_RE = re.compile(r"https?://[^\s<>\"']+")


#: Return values of :func:`resolve_transcript`'s status field.
TRANSCRIPT_OK = "ok"
TRANSCRIPT_SIDECHAIN = "sidechain"
TRANSCRIPT_MISSING = "missing"


def resolve_transcript(transcript_path_str: str) -> tuple[Path | None, str]:
    """Locate a session's JSONL transcript, distinguishing "absent" from "none".

    Returns ``(path, status)``. ``status`` is one of:

    * ``ok`` — the transcript exists; ``path`` points at it.
    * ``sidechain`` — no transcript exists, but the session's own directory
      does. This is a **subagent / sidechain session**: Claude Code gives it a
      session id and a directory for ``tool-results/``, but its conversation
      lives inside the parent session's transcript, so no standalone JSONL is
      ever written. There is nothing to capture and nothing is wrong.
    * ``missing`` — neither exists. A genuine anomaly worth an error.

    That distinction is the whole point. Both hooks previously treated every
    absent transcript as an error, and because hooks fire for subagent
    sessions too, a healthy machine logged a steady stream of
    ``ERROR transcript missing``. On 2026-08-08 this repo's own project
    directory held 1,115 such session directories against 100 real
    transcripts — so the errors outnumbered the successes 23:1 in a single
    day while capture was in fact working perfectly. Noise at that ratio is
    worse than no logging: it hides the real failures and, on inspection,
    reads exactly like a broken pipeline.

    Windows drive-letter case is normalized here as well; Claude Code
    sometimes emits ``C:\\...`` where the filesystem path is ``c:\\...``.
    """
    if not transcript_path_str or not isinstance(transcript_path_str, str):
        return None, TRANSCRIPT_MISSING

    candidates = [Path(transcript_path_str)]
    if sys.platform == "win32" and len(transcript_path_str) >= 2 and transcript_path_str[1] == ":":
        candidates.append(
            Path(transcript_path_str[0].swapcase() + transcript_path_str[1:])
        )

    for candidate in candidates:
        if candidate.exists():
            return candidate, TRANSCRIPT_OK

    # No transcript. A sibling directory named for the session means Claude
    # Code did create the session — it simply has no transcript of its own.
    for candidate in candidates:
        if candidate.with_suffix("").is_dir():
            return None, TRANSCRIPT_SIDECHAIN

    return None, TRANSCRIPT_MISSING


def _conversation_turns(transcript_path: Path) -> list[str]:
    """Return user/assistant text turns used by the summary pipeline."""
    turns: list[str] = []

    with transcript_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            msg = entry.get("message", {})
            if isinstance(msg, dict):
                role = msg.get("role", "")
                content = msg.get("content", "")
            else:
                role = entry.get("role", "")
                content = entry.get("content", "")

            if role not in ("user", "assistant"):
                continue

            if isinstance(content, list):
                text_parts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
                    elif isinstance(block, str):
                        text_parts.append(block)
                content = "\n".join(text_parts)

            if isinstance(content, str) and content.strip():
                label = "User" if role == "user" else "Assistant"
                turns.append(f"**{label}:** {content.strip()}\n")

    return turns


def extract_conversation_context(
    transcript_path: Path,
    start_turn: int = 0,
    max_turns: int | None = DEFAULT_MAX_TURNS,
    max_context_chars: int | None = DEFAULT_MAX_CONTEXT_CHARS,
) -> tuple[str, int, int]:
    """Extract unflushed turns without marking omitted content as consumed.

    The default has no turn or character limit: the complete fresh transcript
    reaches the summary model. Optional bounds are still available to callers
    that deliberately batch work, but batches are oldest-first and the returned
    cursor advances only through the complete turns present in ``context``.

    Returns ``(context, next_cursor, window_turns)``.
    """
    turns = _conversation_turns(transcript_path)
    total_turns = len(turns)

    start = max(0, min(start_turn, total_turns))
    fresh = turns[start:]
    selected = fresh if max_turns is None else fresh[:max(0, max_turns)]

    if max_context_chars is not None and selected:
        # The ceiling is checked before a turn is admitted, including the first
        # one. Admitting an oversized first turn would return more than the
        # caller asked for AND advance the cursor past it, which is the same
        # class of silent over-consumption this module exists to prevent.
        bounded: list[str] = []
        used = 0
        for turn in selected:
            separator_chars = 1 if bounded else 0
            if used + separator_chars + len(turn) > max_context_chars:
                break
            bounded.append(turn)
            used += separator_chars + len(turn)
        selected = bounded

    context = "\n".join(selected)
    next_cursor = start + len(selected)
    return context, next_cursor, len(selected)


def _fsync_dir(directory: Path) -> None:
    """Best-effort fsync of a directory so a rename is durably published.

    On POSIX the file's own fsync does not guarantee the new directory entry
    survives a power loss. Windows has no directory-fsync equivalent and
    raises, so this degrades to a no-op there rather than failing the archive.
    """
    try:
        fd = os.open(directory, getattr(os, "O_DIRECTORY", os.O_RDONLY))
    except (OSError, AttributeError, ValueError):
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


_SAFE_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]+$")


def _archive_stem(session_id: str) -> str:
    """Return a collision-free archive filename stem for a session ID.

    Claude's own session IDs are UUIDs, which pass through unchanged so the
    existing archives keep their filenames. Anything else is untrusted hook
    input: blind character replacement would map two distinct IDs onto one
    archive, where the second session is then rejected as a divergent snapshot
    and can never be archived. A digest suffix keeps such IDs distinct.
    """
    if _SAFE_SESSION_ID.fullmatch(session_id):
        return session_id
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:20]
    readable = re.sub(r"[^A-Za-z0-9_-]", "_", session_id)[:40]
    return f"{readable}-{digest}"


def archive_transcript(
    transcript_path: Path,
    session_id: str,
    archive_dir: Path | None = None,
) -> Path:
    """Copy the original JSONL byte-for-byte to the searchable archive.

    The same session path is replaced atomically as a live transcript grows, so
    PreCompact and SessionEnd can both call this safely without duplicate data.
    """
    target_dir = archive_dir or KNOWLEDGE_DIR / "daily" / "transcripts"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{_archive_stem(session_id)}.jsonl"
    tmp = target.with_suffix(f".jsonl.tmp{os.getpid()}")
    lock = FileLock(str(target.with_suffix(".jsonl.lock")))
    with lock:
        source_bytes = transcript_path.read_bytes()
        if target.exists():
            archived_bytes = target.read_bytes()
            if source_bytes == archived_bytes or archived_bytes.startswith(source_bytes):
                return target
            if not source_bytes.startswith(archived_bytes):
                raise ValueError(
                    f"Transcript snapshot for {session_id!r} diverges from its archive"
                )
        try:
            # The archive is the authoritative copy the cursor is allowed to
            # advance past, so it must reach stable storage before the rename
            # publishes it — the same guarantee the daily log and the cursor
            # already had. Without the fsync a power loss can leave a cursor
            # that consumed turns the archive no longer contains.
            with tmp.open("wb") as handle:
                handle.write(source_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            tmp.replace(target)
            _fsync_dir(target_dir)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise
    return target


def _transcript_date(lines: list[str], transcript_path: Path) -> str:
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        timestamp = entry.get("timestamp") if isinstance(entry, dict) else None
        if isinstance(timestamp, str) and re.match(r"^\d{4}-\d{2}-\d{2}", timestamp):
            return timestamp[:10]
    return datetime.fromtimestamp(transcript_path.stat().st_mtime).astimezone().strftime(
        "%Y-%m-%d"
    )


def _record_date(line: str, fallback: str) -> str:
    try:
        entry = json.loads(line)
    except json.JSONDecodeError:
        return fallback
    timestamp = entry.get("timestamp") if isinstance(entry, dict) else None
    if isinstance(timestamp, str) and re.match(r"^\d{4}-\d{2}-\d{2}", timestamp):
        return timestamp[:10]
    return fallback


def _overlapping_chunks(text: str) -> list[str]:
    if len(text) <= TRANSCRIPT_CHUNK_CHARS:
        return [text]
    step = TRANSCRIPT_CHUNK_CHARS - TRANSCRIPT_CHUNK_OVERLAP
    return [
        text[start : start + TRANSCRIPT_CHUNK_CHARS]
        for start in range(0, len(text), step)
    ]


def _exact_references(text: str) -> list[str]:
    return list(dict.fromkeys(match.group(0) for match in _EXACT_REFERENCE_RE.finditer(text)))


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _tool_result_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def record_text(line: str) -> tuple[str, str] | None:
    """Plain ``(role, text)`` worth indexing from one JSONL line, or ``None``.

    Indexing the raw JSON lines made the store ~12x bigger than the words in
    it: on 2026-10-28 eintollesfest's 644 MB of transcripts were 34% JSON
    wrapping, 23% api-request logs and 15% attachments, while what the user
    and Claude wrote was ~2%. Only messages are kept — user and assistant
    text, thinking, tool calls and tool output, plus compaction summaries and
    system notes, without JSON or ANSI colour codes. Images and bookkeeping
    events (api-request, attachment, queue-operation, ...) are dropped. The archived JSONL
    stays the byte-for-byte copy; this only decides what is searchable.
    """
    try:
        entry = json.loads(line)
    except json.JSONDecodeError:
        return ("event", line)
    if not isinstance(entry, dict):
        return None
    message = entry.get("message")
    if not isinstance(message, dict):
        # Two message-less records carry real text: compaction summaries and
        # system notes (local command output, hook messages).
        if entry.get("type") == "summary" and isinstance(entry.get("summary"), str):
            text = entry["summary"].strip()
            return ("summary", text) if text else None
        if entry.get("type") == "system" and isinstance(entry.get("content"), str):
            text = _ANSI_RE.sub("", entry["content"]).strip()
            return ("system", text) if text else None
        return None
    role = message.get("role") or "event"
    content = message.get("content")
    if isinstance(content, str):
        pieces = [content]
    else:
        pieces = []
        for part in content if isinstance(content, list) else []:
            if isinstance(part, str):
                pieces.append(part)
                continue
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind == "text":
                pieces.append(part.get("text", ""))
            elif kind == "thinking":
                # Small (~0.1% of a transcript) and often holds the "why".
                pieces.append(f"[thinking] {part.get('thinking', '')}")
            elif kind == "tool_use":
                arguments = json.dumps(part.get("input", {}), ensure_ascii=False)
                pieces.append(f"[tool call {part.get('name', '?')}] {arguments}")
            elif kind == "tool_result":
                pieces.append(f"[tool output] {_tool_result_text(part.get('content'))}")
    text = _ANSI_RE.sub("", "\n".join(piece for piece in pieces if piece.strip())).strip()
    return (role, text) if text else None


def embed_transcript_file(transcript_path: Path, force: bool = False) -> int:
    """Index the messages of a JSONL transcript as plain text (see ``record_text``).

    Chunks that are already stored are not embedded again unless ``force`` is set.
    """
    from vector_store import replace_chunks_for_source

    index_lock = FileLock(str(transcript_path.with_suffix(".jsonl.index.lock")))
    with index_lock:
        rel = str(transcript_path.relative_to(KNOWLEDGE_DIR)).replace("\\", "/")
        lines = transcript_path.read_text(encoding="utf-8").splitlines()
        fallback_date = _transcript_date(lines, transcript_path)

        chunks: list[dict] = []
        seen_references: set[str] = set()
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            record = record_text(line)
            if record is None:
                continue
            role, record_body = record
            date_str = _record_date(line, fallback_date)
            for part_number, text in enumerate(_overlapping_chunks(f"{role}: {record_body}"), start=1):
                chunks.append({
                    "chunk_id": (
                        f"transcript-{transcript_path.stem}-"
                        f"{line_number:06d}-{part_number:03d}"
                    ),
                    "source_file": rel,
                    "text": text,
                    "metadata": {
                        "section": f"{role} record {line_number}",
                        "date": date_str,
                        "session_id": transcript_path.stem,
                    },
                })
            for reference_number, reference in enumerate(
                _exact_references(record_body),
                start=1,
            ):
                if reference in seen_references:
                    continue
                seen_references.add(reference)
                chunks.append({
                    "chunk_id": (
                        f"transcript-{transcript_path.stem}-"
                        f"{line_number:06d}-ref-{reference_number:03d}"
                    ),
                    "source_file": rel,
                    "text": reference,
                    "metadata": {
                        "section": f"exact reference record {line_number}",
                        "date": date_str,
                        "session_id": transcript_path.stem,
                    },
                })
        replace_chunks_for_source(rel, chunks, force=force)
        return len(chunks)
