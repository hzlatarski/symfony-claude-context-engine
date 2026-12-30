"""Session capture shared by the SessionEnd and PreCompact hooks.

Archives the raw transcript, queues the turns that are not summarized yet, and
starts one background ``flush.py`` worker. No LLM call and no model load happens
here, so a hook returns in well under a second.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
from pathlib import Path

from flush_cursor import load_cursor
from log_setup import configure as configure_logging
from pending_flush import create_pending_flush
from transcript import (
    TRANSCRIPT_SIDECHAIN,
    archive_transcript,
    extract_conversation_context,
    resolve_transcript,
)

SCRIPTS_DIR = Path(__file__).resolve().parent
STATE_DIR = SCRIPTS_DIR


def _failure(message: str, *args) -> int:
    logging.error(message, *args)
    print(message % args if args else message, file=sys.stderr)
    return 1


def _read_hook_input() -> dict:
    """Parse the hook JSON; Claude Code on Windows may send unescaped backslashes."""
    raw_input = sys.stdin.read()
    try:
        hook_input = json.loads(raw_input)
    except json.JSONDecodeError:
        hook_input = json.loads(re.sub(r'(?<!\\)\\(?!["\\])', r"\\\\", raw_input))
    if not isinstance(hook_input, dict):
        raise ValueError("hook input is not a JSON object")
    return hook_input


def capture(event: str, job_prefix: str, log_tag: str) -> int:
    """Queue one session's fresh turns and start a worker. Returns an exit code."""
    configure_logging(
        SCRIPTS_DIR / "flush.log", f"%(asctime)s %(levelname)s [{log_tag}] %(message)s"
    )
    try:
        hook_input = _read_hook_input()
    except (ValueError, EOFError) as exc:
        return _failure("Failed to parse stdin: %s", exc)

    session_id = str(hook_input.get("session_id") or "unknown")
    transcript_path_str = hook_input.get("transcript_path", "")
    logging.info("%s fired: session=%s", event, session_id)

    # transcript_path can be empty (known Claude Code bug #13668).
    if not transcript_path_str or not isinstance(transcript_path_str, str):
        return _failure("No transcript path; %s capture was not scheduled", event)

    transcript_path, status = resolve_transcript(transcript_path_str)
    if status == TRANSCRIPT_SIDECHAIN:
        # Subagent/sidechain session: its turns live in the parent's
        # transcript, so there is nothing here to capture. Not a failure.
        logging.info(
            "No standalone transcript for session=%s - subagent/sidechain, "
            "its turns are captured with the parent session", session_id
        )
        return 0
    if transcript_path is None:
        return _failure("transcript missing: %s", transcript_path_str)

    try:
        transcript_archive = archive_transcript(transcript_path, session_id)
        logging.info("Archived raw transcript: %s", transcript_archive)
    except (OSError, ValueError) as exc:
        return _failure(
            "Raw transcript archive failed; refusing to advance cursor: %s", exc
        )

    # Only the turns this session has not flushed yet: a long session compacts
    # several times, and an earlier flush already covered everything up to here.
    try:
        cursor = load_cursor(session_id)
    except OSError as exc:
        # From the first turn, then: the worker cuts off what is done already.
        logging.warning("Turn cursor not readable, queueing the whole session: %s", exc)
        cursor = 0
    try:
        context, total_turns, turn_count = extract_conversation_context(
            transcript_archive, start_turn=cursor
        )
    except Exception as exc:
        return _failure("Context extraction failed: %s", exc)
    if not context.strip():
        logging.info("No new text turns; scheduling raw transcript index only")

    try:
        context_file = create_pending_flush(
            STATE_DIR, job_prefix, context, session_id, total_turns, transcript_archive,
            start_cursor=cursor,
        )
    except OSError as exc:
        return _failure("Failed to persist pending flush: %s", exc)

    # One worker, whatever is queued: it takes this job first and then every
    # older job that is still waiting. Starting one process per job made them
    # wait for each other's vector-store lock until most of them timed out.
    command = [
        sys.executable,
        str(SCRIPTS_DIR / "flush.py"),
        str(context_file),
        session_id,
        str(total_turns),
        str(transcript_archive),
    ]
    try:
        subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            # CREATE_NO_WINDOW, not DETACHED_PROCESS: a detached worker breaks
            # the stdio of the ``claude`` process it starts.
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
    except Exception as exc:
        return _failure("Failed to spawn the flush worker: %s", exc)
    logging.info(
        "Started the flush worker; session %s has %d new turns (cursor %d -> %d, %d chars)",
        session_id, turn_count, cursor, total_turns, len(context),
    )
    return 0
