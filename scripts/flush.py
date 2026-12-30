"""
Memory flush worker - extracts important knowledge from conversation context.

Started by the session-end / pre-compact hooks (see ``capture.py``) as a
background process. One worker at a time works through the queue of pending
sessions: it asks Haiku, through the ``claude`` CLI, what is worth saving,
appends the answer to today's daily log, and indexes the raw transcript.

Usage:
    uv run python flush.py <context_file.md> <session_id> [<turn_cursor> <archive.jsonl>]
    uv run python flush.py --drain              # work through the waiting jobs
    uv run python flush.py --requeue-exhausted  # retry the jobs that gave up, too
"""

from __future__ import annotations

# Recursion prevention: set this BEFORE any imports that might trigger Claude
import os
os.environ["CLAUDE_INVOKED_BY"] = "memory_flush"

import asyncio
import json
import logging
import re
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path

from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
STATE_DIR = SCRIPTS_DIR  # where capture.py queues the pending jobs
STATE_FILE = SCRIPTS_DIR / "last-flush.json"
LOG_FILE = SCRIPTS_DIR / "flush.log"
WIP_FILE = ROOT / "wip.md"

# Daily logs live at ``knowledge/daily/`` in the outer project, NOT inside
# ``.claude/memory-compiler/daily/``. Pull DAILY_DIR from config.py so
# flush.py stays in sync with compile.py / reindex.py / embed_daily_file.
# Before 2026-04-12 flush.py computed DAILY_DIR locally as ROOT / "daily"
# which silently landed session flushes at a stale path the rest of the
# pipeline never saw.
sys.path.insert(0, str(SCRIPTS_DIR))
from config import CLAUDE_BIN, DAILY_DIR  # noqa: E402
from flush_cursor import load_cursor, save_cursor, session_flush_lock  # noqa: E402
from log_setup import configure as configure_logging  # noqa: E402
from pending_flush import (  # noqa: E402
    load_pending_flushes,
    pending_job_path,
    record_failed_attempt,
    remove_covered_flushes,
    remove_pending_flush,
    requeue_exhausted_flushes,
)
from redact import redact_secrets  # noqa: E402
from utils import (  # noqa: E402
    atomic_write_text,
    cli_failure_detail,
    daily_file_lock_path,
    hit_usage_limit,
)

# Set up file-based logging so we can verify the background process ran.
# The parent process sends stdout/stderr to DEVNULL (to avoid the inherited
# file handle bug on Windows), so this is our only observability channel.
configure_logging(LOG_FILE, "%(asctime)s %(levelname)s %(message)s")


def load_flush_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def update_flush_state(mutator) -> dict:
    """Atomically update cross-session flush metadata without lost costs."""
    lock = FileLock(str(STATE_FILE.with_suffix(".json.lock")))
    with lock:
        state = load_flush_state()
        mutator(state)
        atomic_write_text(STATE_FILE, json.dumps(state) + "\n")
        return state


# -----------------------------------------------------------------------------
# Tool drawer — structured PostToolUse events captured by hooks/post-tool-use.py
# -----------------------------------------------------------------------------
#
# The PostToolUse hook writes one JSONL line per tool call to
# ``knowledge/daily/YYYY-MM-DD.tools.jsonl``. Unlike the transcript (which
# Haiku has to re-parse from markdown), these records are already structured:
# tool name, input digest, result size, ok flag. Injecting a compact summary
# of them into the flush prompt gives the model ground-truth about what the
# session actually DID, so its summary of decisions and actions is less
# reconstruction and more reporting.
#
# Tiering: higher-priority tools are the ones that represent "real work"
# (file changes, shell commands, subagent dispatches, web fetches). Read /
# Grep / Glob are discovery noise — useful for counts but rarely for the
# "notable operations" list. TodoWrite is internal planning and never
# surfaces as a notable operation.

_TOOL_PRIORITY: dict[str, int] = {
    "Edit": 3, "Write": 3, "NotebookEdit": 3,
    "Bash": 3,
    "Task": 3, "Agent": 3,
    "WebFetch": 2, "WebSearch": 2,
    "Skill": 2,
    "Read": 1, "Grep": 1, "Glob": 1,
    "TodoWrite": 0,
}


def _describe_event(tool: str, inp: dict) -> str:
    """One-line human label for a tool event, tool-aware."""
    if not isinstance(inp, dict):
        return ""
    if tool in ("Edit", "Write", "Read", "NotebookEdit"):
        return inp.get("file_path", "") or ""
    if tool == "Bash":
        return inp.get("command", "") or ""
    if tool == "Grep":
        pattern = inp.get("pattern", "") or ""
        path = inp.get("path", "") or ""
        return f"{pattern}" + (f" in {path}" if path else "")
    if tool == "Glob":
        pattern = inp.get("pattern", "") or ""
        path = inp.get("path", "") or ""
        return f"{pattern}" + (f" in {path}" if path else "")
    if tool in ("Task", "Agent"):
        desc = inp.get("description", "") or ""
        sub = inp.get("subagent_type") or "?"
        return f"[{sub}] {desc}"
    if tool == "WebFetch":
        return inp.get("url", "") or ""
    if tool == "WebSearch":
        return inp.get("query", "") or ""
    if tool == "Skill":
        return inp.get("skill", "") or ""
    return ""


def load_tool_events(
    session_id: str,
    daily_dir: Path,
    today_iso: str | None = None,
) -> list[dict]:
    """Read today's tool drawer and return events for ``session_id``.

    Defensive against every failure mode the drawer could present: missing
    file, malformed JSONL, events from other sessions, corrupt metadata.
    A flush must NEVER crash because the drawer is weird — the transcript
    path alone still produces a usable summary.
    """
    if today_iso is None:
        today_iso = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")
    path = daily_dir / f"{today_iso}.tools.jsonl"
    if not path.exists():
        return []

    events: list[dict] = []
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        logging.warning("tool drawer read failed: %s", exc)
        return []

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("session_id") == session_id:
            events.append(event)
    return events


def format_tool_events(events: list[dict], max_notable: int = 40) -> str:
    """Render tool events into a compact plain-text block for the flush prompt.

    Two sections: a one-line counts summary, and a ranked "notable operations"
    list capped at ``max_notable``. Ranking is tool-priority first (so file
    edits and shell commands surface ahead of reads), then original order to
    preserve causality within a tier.

    Returns an empty string if ``events`` is empty — callers should skip the
    whole prompt section in that case.
    """
    if not events:
        return ""

    counts: dict[str, int] = {}
    for event in events:
        tool = event.get("tool") or "unknown"
        counts[tool] = counts.get(tool, 0) + 1

    counts_str = ", ".join(
        f"{tool}: {count}"
        for tool, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )

    ranked = sorted(
        enumerate(events),
        key=lambda iv: (
            -_TOOL_PRIORITY.get(iv[1].get("tool") or "", 0),
            iv[0],
        ),
    )

    notable_lines: list[str] = []
    for _, event in ranked:
        if len(notable_lines) >= max_notable:
            break
        tool = event.get("tool") or "?"
        if _TOOL_PRIORITY.get(tool, 0) == 0:
            continue  # skip TodoWrite and other internal-planning noise
        label = _describe_event(tool, event.get("input") or {})
        if not label:
            continue
        err_suffix = "" if event.get("ok", True) else " [ERROR]"
        notable_lines.append(f"- [{tool}] {label}{err_suffix}")

    lines = [
        f"Tool calls this session: {len(events)} ({counts_str})",
    ]
    if notable_lines:
        lines.append("")
        lines.append("Notable operations (ranked by significance):")
        lines.extend(notable_lines)
    return "\n".join(lines)


def _record_stale_daily_index(daily_name: str, exc: BaseException) -> None:
    """Record that a daily file is on disk but missing from the vector index.

    The next worker repairs these (``_repair_stale_daily_index``). Without the
    record the only evidence is a log line in a file nobody reads, so the search
    index stays quietly wrong after a transient Chroma failure.
    """
    from config import now_iso
    from utils import update_state

    def mark(current: dict) -> None:
        current.setdefault("stale_daily_index", {})[daily_name] = {
            "failed_at": now_iso(),
            "error": str(exc)[:300],
        }

    try:
        update_state(mark)
    except Exception as state_exc:  # never let bookkeeping break the flush
        logging.warning("Could not record stale daily index: %s", state_exc)


def _clear_stale_daily_index(daily_name: str) -> None:
    from utils import load_state, update_state

    def drop(current: dict) -> None:
        stale = current.get("stale_daily_index")
        if isinstance(stale, dict):
            stale.pop(daily_name, None)
            if not stale:
                current.pop("stale_daily_index", None)

    try:
        # Read before writing: the overwhelmingly common case is "nothing to
        # clear", and taking the state lock plus an fsync on every successful
        # append would add a needless write to the hot path.
        current = load_state()
        if daily_name not in (current.get("stale_daily_index") or {}):
            return
        update_state(drop)
    except Exception as state_exc:
        logging.warning("Could not clear stale daily index: %s", state_exc)


def _repair_stale_daily_index() -> None:
    """Index the daily files whose last embed failed."""
    from utils import embed_daily_file, load_state

    try:
        stale = list(load_state().get("stale_daily_index") or {})
    except (OSError, ValueError) as exc:
        logging.warning("Could not read stale daily index: %s", exc)
        return
    for daily_name in stale:
        log_path = DAILY_DIR / Path(daily_name).name
        try:
            if log_path.exists():
                with FileLock(str(daily_file_lock_path(log_path))):
                    embed_daily_file(log_path)
        except Exception as exc:
            logging.warning("Daily index repair failed for %s: %s", daily_name, exc)
            continue
        _clear_stale_daily_index(daily_name)
        logging.info("Repaired the daily index for %s", daily_name)


def append_to_daily_log(
    content: str,
    section: str = "Session",
    on_written: Callable[[], None] | None = None,
) -> None:
    """Append content to today's daily log.

    ``on_written`` runs as soon as the entry is safely on disk, before the slow
    part. After the append, re-chunk and re-embed the whole daily file into
    ChromaDB's daily_chunks collection so the verbatim drawer layer
    stays in sync with the raw text. Embedding failures are swallowed
    with a warning — flush runs as a detached background process and
    must not crash on vector store hiccups.
    """
    today = datetime.now(timezone.utc).astimezone()
    log_path = DAILY_DIR / f"{today.strftime('%Y-%m-%d')}.md"
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = daily_file_lock_path(log_path)
    with FileLock(str(lock_path)):
        if not log_path.exists():
            log_path.write_text(
                f"# Daily Log: {today.strftime('%Y-%m-%d')}\n\n"
                "## Sessions\n\n## Memory Maintenance\n\n",
                encoding="utf-8",
            )

        time_str = today.strftime("%H:%M")
        # Daily logs are committed to git; summaries can quote transcript
        # commands verbatim, so scrub credentials before they hit disk.
        entry = f"### {section} ({time_str})\n\n{redact_secrets(content)}\n\n"

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(entry)
            f.flush()
            os.fsync(f.fileno())
        if on_written is not None:
            on_written()

        # The date-wide lock keeps append and replacement indexing mutually
        # exclusive, so an older snapshot cannot win the Chroma write after a
        # newer session has appended. It does NOT make the pair atomic: the
        # Markdown can land while the embed fails. That stays non-fatal on
        # purpose — the raw transcript archive is the authoritative copy and is
        # indexed separately, and this summary is reindexable — but the failure
        # must leave a durable record, so that the next worker repairs it.
        try:
            from utils import embed_daily_file
            count = embed_daily_file(log_path)
            logging.info(
                "Embedded %d daily chunks into vector store for %s",
                count,
                log_path.name,
            )
        except Exception as exc:
            logging.warning("Vector embed skipped for %s: %s", log_path.name, exc)
            _record_stale_daily_index(log_path.name, exc)
        else:
            _clear_stale_daily_index(log_path.name)


# Matches a **Heading:** bold section at the start of a line. Used to scope
# the Work In Progress extraction so inline **bold** inside the body doesn't
# prematurely terminate the match.
_WIP_SECTION_RE = re.compile(
    r"\*\*Work In Progress:\*\*\s*(.*?)(?=\n\*\*[A-Z][\w /&-]*:\*\*|\Z)",
    re.DOTALL,
)

_WIP_EMPTY_MARKERS = {"", "(none)", "none", "n/a", "-", "—"}
_URL_RE = re.compile(r"https?://[^\s<>\"']+")


def append_exact_references(summary: str, source_text: str) -> str:
    """Append source URLs deterministically instead of trusting summarization."""
    urls: list[str] = []
    seen: set[str] = set()
    for match in _URL_RE.finditer(source_text):
        url = match.group(0).rstrip(".,;:!?)]}")
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
    if not urls:
        return summary
    references = "\n".join(f"- {url}" for url in urls)
    return f"{summary.rstrip()}\n\n**Exact References:**\n{references}"


def extract_wip_section(response: str) -> str | None:
    """Pull the **Work In Progress:** block out of the flush response.

    Returns None if the section is missing, empty, or explicitly marked as
    having nothing in flight — in which case the caller should leave the
    existing wip.md alone (last known state remains the source of truth).
    """
    match = _WIP_SECTION_RE.search(response)
    if not match:
        return None
    content = match.group(1).strip()
    if content.lower() in _WIP_EMPTY_MARKERS:
        return None
    return content


def update_wip_file(wip_content: str) -> None:
    """Rewrite wip.md (not append) with the latest resume-here snapshot."""
    today = datetime.now(timezone.utc).astimezone()
    header = (
        "# Work In Progress\n\n"
        f"_Last updated: {today.strftime('%Y-%m-%d %H:%M %Z').strip()}_\n\n"
    )
    atomic_write_text(WIP_FILE, header + wip_content + "\n")


# What run_flush returns when the subscription allowance is used up. Not a fault
# of the job, so it costs no attempt and stops the worker until the next hook.
USAGE_LIMIT_ERROR = "FLUSH_ERROR: usage limit reached"

# Haiku's window is 200k tokens; contexts above ~400k chars failed every time
# ("claude CLI exited 1"), so a long session was never summarized at all.
FLUSH_PART_MAX_CHARS = 300_000


_SECTION_RE = re.compile(r"^\*\*[A-Z][\w /&-]*:\*\*", re.MULTILINE)


def _worth_saving(response: str) -> str:
    """The log entry in an answer; "" when it says that nothing is worth saving.

    ``FLUSH_OK`` counts at the start only: sessions that work on this compiler
    mention the word all the time, and the cursor moves past an "OK" window for
    good. For the same reason an entry that follows the word is kept.
    """
    text = response.strip()
    if not text.startswith("FLUSH_OK"):
        return text
    section = _SECTION_RE.search(text)
    return text[section.start():] if section else ""


def split_flush_context(context: str, max_chars: int | None = None) -> list[str]:
    """Split a context into parts of at most ``max_chars``, preferring blank-line breaks."""
    if max_chars is None:
        max_chars = FLUSH_PART_MAX_CHARS
    parts: list[str] = []
    rest = context
    while len(rest) > max_chars:
        cut = rest.rfind("\n\n", max_chars // 2, max_chars)
        if cut == -1:
            cut = rest.rfind("\n", max_chars // 2, max_chars)
        if cut == -1:
            cut = max_chars
        parts.append(rest[:cut])
        rest = rest[cut:].lstrip("\n")
    if rest.strip() or not parts:
        parts.append(rest)
    return parts


async def run_flush(context: str, tool_events_text: str = "") -> tuple[str, float]:
    """Summarize ``context``, one LLM call per part when it is too big for one.

    Any failed part fails the whole flush, so the cursor never advances past
    turns that were not summarized.
    """
    parts = split_flush_context(context)
    if len(parts) == 1:
        response, cost = await _run_flush_part(context, tool_events_text)
        if not response.strip():
            return "FLUSH_ERROR: empty response", cost
        return response, cost

    logging.info("Context is %d chars; flushing in %d parts", len(context), len(parts))
    summaries: list[str] = []
    for number, part in enumerate(parts, start=1):
        response, _ = await _run_flush_part(
            part,
            tool_events_text if number == 1 else "",
            part_note=(
                f"This is part {number} of {len(parts)} of one long session, "
                f"in order. Summarize only this part.\n"
            ),
        )
        stripped = response.strip()
        if not stripped:
            # An empty part was never summarized; accepting it would let the
            # cursor advance past its turns.
            return f"FLUSH_ERROR: empty response (part {number} of {len(parts)})", 0.0
        if stripped == USAGE_LIMIT_ERROR:
            return stripped, 0.0
        if stripped.startswith("FLUSH_ERROR"):
            return f"{stripped} (part {number} of {len(parts)})", 0.0
        entry = _worth_saving(stripped)
        if entry:
            summaries.append((number, entry))
    if not summaries:
        return "FLUSH_OK", 0.0

    # Only the latest part knows the session's current state: an earlier
    # part's Work In Progress was finished or replaced later on. Keep the last
    # WIP section and drop the others so wip.md is not set to a stale task.
    with_wip = [i for i, (_, text) in enumerate(summaries) if _WIP_SECTION_RE.search(text)]
    if with_wip:
        keep = with_wip[-1]
        summaries = [
            (number, text if i == keep else _WIP_SECTION_RE.sub("", text).rstrip())
            for i, (number, text) in enumerate(summaries)
        ]
    # A bold "**Label:**" heading ends a WIP section (see _WIP_SECTION_RE), so
    # a kept WIP never runs into the next part's text.
    return "\n\n".join(
        f"**Part {number} of {len(parts)}:**\n\n{text}" for number, text in summaries
    ), 0.0


async def _run_flush_part(
    context: str, tool_events_text: str = "", part_note: str = ""
) -> tuple[str, float]:
    """Ask the ``claude`` CLI for the important knowledge in conversation context.

    ``tool_events_text`` is the rendered drawer summary from
    ``format_tool_events`` — empty string when no PostToolUse drawer was
    captured (early sessions, disabled hook, etc).

    Returns (response_text, cost_usd).
    """
    tool_events_section = (
        f"\n## Tool Activity (ground truth)\n\n"
        f"The following structured log comes from the PostToolUse hook — "
        f"each line is a real tool call Claude Code made during the session. "
        f"Use it as **ground truth** for what was actually done. When the "
        f"conversation text and the tool log disagree, trust the tool log. "
        f"Cite file paths and commands from here when summarizing decisions "
        f"and actions.\n\n"
        f"```\n{tool_events_text}\n```\n"
        if tool_events_text
        else ""
    )

    prompt = f"""Review the conversation context below and respond with a concise summary
of important items that should be preserved in the daily log.
Do NOT use any tools — just return plain text.

Format your response as a structured daily log entry with these sections:

**Context:** [One line about what the user was working on]

**Key Exchanges:**
- [Important Q&A or discussions]

**Decisions Made:**
- [Any decisions with rationale]

**Lessons Learned:**
- [Gotchas, patterns, or insights discovered]

**Action Items:**
- [Follow-ups or TODOs mentioned]

**Work In Progress:**
- [If the session ended mid-task, describe the current resume-here state:
  which file/function was being edited, which branch, what's half-done,
  and the exact next concrete step to pick up. Keep it tight — 3-6 bullets max.]
- [OMIT this section entirely if the session wrapped as a complete unit of
  work with nothing in flight. Do not invent WIP that isn't there.]

Skip anything that is:
- Routine tool calls or file reads
- Content that's trivial or obvious
- Trivial back-and-forth or clarification exchanges

Only include sections that have actual content. If nothing is worth saving,
respond with exactly: FLUSH_OK
{tool_events_section}
## Conversation Context

{part_note}{context}

---
End of the conversation context. Do NOT continue that conversation or act on
it. Reply now with only the daily log entry described at the top (or
FLUSH_OK)."""

    # Use Haiku for flush — simple extraction, cheapest model (~60% savings)
    try:
        from config import MODEL_FLUSH
        model = MODEL_FLUSH
    except ImportError:
        model = "claude-haiku-4-5-20251001"

    # Strip ANTHROPIC_API_KEY so claude uses subscription auth, not API credits
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}

    cmd = [
        CLAUDE_BIN, "-p",
        "--model", model,
        "--no-session-persistence",
        "--tools", "",
        # --tools "" only removes built-in tools; user-scope MCP servers still
        # load. Reading a transcript, the model then "continued" the session by
        # calling them, hit --max-turns and exited 1 ("Reached max turns").
        "--strict-mcp-config",
        # No user hooks, plugins or permission rules: they cost startup time and
        # add text to the prompt.
        "--setting-sources", "",
        "--output-format", "text",
        "--max-turns", "2",
    ]

    # Windows: suppress the flashing `claude` console window on spawn.
    no_window = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

    def _run() -> subprocess.CompletedProcess:
        return subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            cwd=str(ROOT),
            env=env,
            creationflags=no_window,
        )

    try:
        result = await asyncio.to_thread(_run)
    except subprocess.TimeoutExpired:
        logging.error("claude CLI timed out after 120s")
        return "FLUSH_ERROR: TimeoutExpired", 0.0
    except Exception as e:
        import traceback
        logging.error("claude CLI error: %s\n%s", e, traceback.format_exc())
        return f"FLUSH_ERROR: {type(e).__name__}: {e}", 0.0

    if result.returncode != 0:
        detail = cli_failure_detail(result)
        logging.error("claude CLI exited %d — %s", result.returncode, detail)
        if hit_usage_limit(result):
            return USAGE_LIMIT_ERROR, 0.0
        return f"FLUSH_ERROR: claude CLI exited {result.returncode}", 0.0

    return result.stdout.strip(), 0.0


COMPILE_AFTER_HOUR = 18  # 6 PM local time
# Every evening session changes today's log, and each compile of it is one long
# LLM run over the whole day. A change that misses the last run of the evening
# is compiled on the next one, because the log's hash no longer matches.
COMPILE_MIN_INTERVAL = timedelta(hours=3)


def _compiled_recently(entry: dict, now: datetime) -> bool:
    try:
        compiled_at = datetime.fromisoformat(entry["compiled_at"])
    except (KeyError, TypeError, ValueError):
        return False
    if compiled_at.tzinfo is None:
        compiled_at = compiled_at.astimezone()
    return timedelta(0) <= now - compiled_at < COMPILE_MIN_INTERVAL


def maybe_trigger_compilation() -> None:
    """Past the compile hour, compile today's log when it has news."""
    import subprocess as _sp

    now = datetime.now(timezone.utc).astimezone()
    if now.hour < COMPILE_AFTER_HOUR:
        return

    # Check if today's log has already been compiled
    today_log = f"{now.strftime('%Y-%m-%d')}.md"
    compile_state_file = SCRIPTS_DIR / "state.json"
    if compile_state_file.exists():
        try:
            compile_state = json.loads(compile_state_file.read_text(encoding="utf-8"))
            ingested = (
                compile_state.get("ingested_daily")
                or compile_state.get("ingested")
                or {}
            )
            if today_log in ingested:
                if _compiled_recently(ingested[today_log], now):
                    return
                # Already compiled today - check if the log has changed since
                from hashlib import sha256
                log_path = DAILY_DIR / today_log
                if log_path.exists():
                    current_hash = sha256(log_path.read_bytes()).hexdigest()[:16]
                    if ingested[today_log].get("hash") == current_hash:
                        return  # log unchanged since last compile
        except (json.JSONDecodeError, OSError):
            pass

    compile_script = SCRIPTS_DIR / "compile.py"
    if not compile_script.exists():
        return

    logging.info("End-of-day compilation triggered (after %d:00)", COMPILE_AFTER_HOUR)

    cmd = [sys.executable, str(compile_script)]

    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = _sp.CREATE_NEW_PROCESS_GROUP | _sp.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True

    try:
        with open(SCRIPTS_DIR / "compile.log", "a", encoding="utf-8") as log_handle:
            _sp.Popen(cmd, stdout=log_handle, stderr=_sp.STDOUT, cwd=str(ROOT), **kwargs)
    except Exception as e:
        logging.error("Failed to spawn compile.py: %s", e)


def _set_windows_priority(priority_class: int) -> None:
    """Best effort: a refused priority change must never stop a flush."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), priority_class):
            logging.warning("Could not change the flush process priority")
    except Exception as exc:
        logging.warning("Could not change the flush process priority: %s", exc)


@contextmanager
def _background_priority():
    """Let the user's own programs go first while transcripts are embedded.

    Only around the embedding: child processes inherit the priority, and the
    ``claude`` summary call has a deadline.
    """
    _set_windows_priority(0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
    try:
        yield
    finally:
        _set_windows_priority(0x00000020)  # NORMAL_PRIORITY_CLASS


class Outcome(Enum):
    """How one job, or one half of it, ended."""

    DONE = "done"
    FAILED = "failed"  # costs an attempt
    BUSY = "busy"  # another process held a lock: retry later, for free
    LIMIT = "limit"  # usage limit: retry later, and stop this worker


def _unflushed_window(
    context: str,
    archive: Path | None,
    new_cursor: int | None,
    already: int,
    start_cursor: int | None = None,
) -> tuple[str, int | None]:
    """The turns past the cursor, read again from the archive when possible.

    The stored context was cut when the hook fired, at ``start_cursor``. If
    another job of the same session finished in between, its first part is
    already summarized, and without the archive it cannot be cut off: then this
    raises, and the job is tried again later.
    """
    if archive is None or new_cursor is None or already <= 0:
        return context, new_cursor
    try:
        from transcript import extract_conversation_context

        fresh, total_turns, _ = extract_conversation_context(archive, start_turn=already)
    except Exception as exc:
        if start_cursor is not None and start_cursor < already:
            raise
        logging.warning("Using the stored context; archive not readable: %s", exc)
        return context, new_cursor
    if total_turns < new_cursor:
        return context, new_cursor
    return fresh.strip(), total_turns


def _index_transcript(archive: Path, session_id: str) -> Outcome:
    """Make the raw transcript searchable."""
    try:
        from transcript import embed_transcript_file

        with _background_priority():
            raw_count = embed_transcript_file(archive)
    except TimeoutError as exc:
        logging.warning("Raw transcript embed postponed for %s: %s", session_id, exc)
        return Outcome.BUSY
    except Exception as exc:
        logging.error("Raw transcript embed failed for %s: %s", session_id, exc)
        return Outcome.FAILED
    logging.info("Embedded %d raw transcript chunks for session %s", raw_count, session_id)
    return Outcome.DONE


def _tool_events_text(session_id: str) -> str:
    """Structured tool events of today's PostToolUse drawer, if any.

    They tell Haiku what the session actually did, so it does not have to
    reconstruct that from the conversation text.
    """
    try:
        tool_events = load_tool_events(session_id, DAILY_DIR)
        text = format_tool_events(tool_events)
    except Exception as exc:
        logging.warning("Tool drawer load failed: %s", exc)
        return ""
    if text:
        logging.info(
            "Loaded %d tool events for session %s (%d chars summary)",
            len(tool_events), session_id, len(text),
        )
    return text


def _summarize(session_id: str, context: str, mark_done: Callable[[], None]) -> Outcome:
    """Write the summary of ``context`` to the daily log.

    ``mark_done`` records that these turns are summarized. It runs right after
    the entry is on disk: a worker that dies during the indexing or bookkeeping
    that follows must not summarize the same turns again.
    """
    logging.info("Flushing session %s: %d chars", session_id, len(context))
    tool_events_text = _tool_events_text(session_id)
    response, flush_cost = asyncio.run(run_flush(context, tool_events_text))

    # Sentinels are matched as a PREFIX of the stripped response, not as a
    # substring of it: a real summary may well *mention* one of them. Neither
    # reaches the daily log: it is the source that compile.py reads, and
    # "nothing happened" is not knowledge.
    stripped = response.strip()
    entry = _worth_saving(stripped)
    if stripped.startswith("FLUSH_ERROR"):
        result = "error"
        logging.error("Result: %s", stripped)
    elif not entry:
        result = "FLUSH_OK"
        mark_done()
        logging.info("Result: FLUSH_OK")
    else:
        result = "saved"
        response = append_exact_references(entry, context + "\n" + tool_events_text)
        append_to_daily_log(response, "Session", on_written=mark_done)
        logging.info("Result: saved to daily log (%d chars)", len(response))

        # Update wip.md only when the flush surfaced real in-flight work.
        # Clean-wrapped sessions leave the previous wip.md intact so the
        # resume-here file always reflects the last known WIP, never gets
        # clobbered to empty just because the latest session had nothing pending.
        wip = extract_wip_section(response)
        if wip:
            try:
                update_wip_file(wip)
                logging.info("Updated wip.md (%d chars)", len(wip))
            except OSError as exc:
                logging.error("Failed to write wip.md: %s", exc)

    recorded_at = time.time()

    def record_flush(state: dict) -> None:
        state["session_id"] = session_id
        state["timestamp"] = recorded_at
        state.setdefault("flush_costs", []).append({
            "session_id": session_id,
            "timestamp": recorded_at,
            "cost_usd": flush_cost,
            "result": result,
        })

    try:
        update_flush_state(record_flush)
    except (OSError, ValueError) as exc:  # statistics only; the turns are done
        logging.warning("Could not record the flush in %s: %s", STATE_FILE.name, exc)
    if result != "error":
        return Outcome.DONE
    return Outcome.LIMIT if stripped == USAGE_LIMIT_ERROR else Outcome.FAILED


def flush_job(
    context_file: Path,
    session_id: str,
    new_cursor: int | None = None,
    archive: Path | None = None,
    start_cursor: int | None = None,
) -> Outcome:
    """Summarize one session's fresh turns and index its transcript.

    The two halves do not depend on each other. The cursor is saved right after
    the summary, so a job whose indexing failed comes back for the indexing
    only, and a job whose summary failed is searchable in the meantime.
    """
    with session_flush_lock(session_id):
        logging.info("Flush started for session %s, context: %s", session_id, context_file)
        if not context_file.exists():
            if not pending_job_path(context_file).exists():
                logging.info("Job already handled by another worker: %s", context_file)
                return Outcome.DONE
            logging.error("Context file not found: %s", context_file)
            return Outcome.FAILED

        summary = Outcome.DONE
        already = 0 if new_cursor is None else load_cursor(session_id)
        if new_cursor is not None and new_cursor <= already:
            logging.info(
                "No new turns to summarize for session %s (cursor %d, window ends at %d)",
                session_id, already, new_cursor,
            )
        else:
            context, end = _unflushed_window(
                context_file.read_text(encoding="utf-8").strip(),
                archive, new_cursor, already, start_cursor,
            )
            new_cursor = end

            def mark_done() -> None:
                if end is not None:
                    save_cursor(session_id, end)
                    logging.info("Advanced turn cursor for %s to %d", session_id, end)

            # Not called on failure: those turns were never summarized, so they
            # must stay eligible for the next attempt.
            if context:
                summary = _summarize(session_id, context, mark_done)
            else:
                mark_done()

        indexed = Outcome.DONE if archive is None else _index_transcript(archive, session_id)
        for outcome in (summary, indexed):
            if outcome is not Outcome.DONE:
                logging.warning(
                    "Flush %s for %s; job kept for retry", outcome.value, session_id
                )
                return outcome

        remove_pending_flush(context_file)
        if new_cursor is not None:
            covered = remove_covered_flushes(context_file.parent, session_id, new_cursor)
            if covered:
                logging.info("Dropped %d covered job(s) of session %s", covered, session_id)
        logging.info("Flush complete for session %s", session_id)
        return Outcome.DONE


def _run_job(job: dict) -> Outcome:
    """Run one queued job; a crash is a failure of that job, not of the worker."""
    context_file = Path(job["context_file"])
    archive = job.get("transcript_archive")
    try:
        outcome = flush_job(
            context_file, job["session_id"], job.get("new_cursor"),
            Path(archive) if archive else None, job.get("start_cursor"),
        )
    except TimeoutError as exc:
        logging.warning("Flush postponed, a lock is busy: %s", exc)
        return Outcome.BUSY
    except Exception:
        # Without counting this, a job that always crashes would be retried by
        # every capture hook forever.
        logging.exception("Flush failed with an unhandled exception")
        outcome = Outcome.FAILED
    return outcome


def _count_failed_attempt(context_file: Path) -> None:
    try:
        attempts = record_failed_attempt(context_file)
        if attempts:
            logging.warning("Recorded failed flush attempt %d for %s", attempts, context_file)
    except Exception as exc:  # bookkeeping must not mask the real failure
        logging.warning("Could not record failed flush attempt: %s", exc)


def drain(first: dict | None = None) -> bool:
    """Work through the queue, ``first`` ahead of the rest. True when all went well.

    Of one session's jobs only the newest runs: its window contains the windows
    of the older ones, so finishing it covers them. When it fails, the older
    ones wait too, but only the job that ran is charged with the attempt.
    """
    tried: set[str] = set()
    all_done = True
    while True:
        queue = [job for _, job in load_pending_flushes(STATE_DIR, skip=tried)]
        if first is None and not queue:
            return all_done
        session_id = (first or queue[0])["session_id"]
        siblings = [item for item in queue if item["session_id"] == session_id]
        if first and Path(first["context_file"]).name not in {
            Path(item["context_file"]).name for item in siblings
        }:
            # Not queued: started by hand, or finished by another worker.
            siblings = [first]
        first = None
        job = max(siblings, key=lambda item: item["new_cursor"] or 0)

        outcome = _run_job(job)
        tried.update(pending_job_path(Path(item["context_file"])).name for item in siblings)
        if outcome is Outcome.FAILED:
            _count_failed_attempt(Path(job["context_file"]))
        if outcome is not Outcome.DONE:
            all_done = False
        if outcome is Outcome.LIMIT:
            logging.warning("Usage limit reached; the other jobs wait for the next session")
            return False


# How long a new worker waits for the running one. The running worker looks at
# the queue once more before it leaves, so a job queued before that look is
# taken, and a job queued after it finds the lock free within this time.
WORKER_HANDOVER_SECONDS = 10


def _parse_job(argv: list[str]) -> dict | None:
    """The job named on the command line; ``None`` when there is none."""
    if not argv or argv[0].startswith("--"):
        return None
    job: dict = {"context_file": argv[0], "session_id": argv[1], "new_cursor": None}
    if len(argv) > 2:
        try:
            job["new_cursor"] = int(argv[2])
        except ValueError:
            logging.warning("Ignoring non-integer turn cursor: %r", argv[2])
    if len(argv) > 3:
        job["transcript_archive"] = argv[3]
    return job


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or (not argv[0].startswith("--") and len(argv) < 2):
        logging.error("Usage: flush.py <context_file.md> <session_id> | --drain")
        return 1
    if argv[0] == "--requeue-exhausted":
        print(f"Requeued {requeue_exhausted_flushes(STATE_DIR)} job(s) that had given up.")
    elif argv[0].startswith("--") and argv[0] != "--drain":
        print(f"Unknown option: {argv[0]}", file=sys.stderr)
        return 2

    worker_lock = FileLock(str(STATE_DIR / ".flush-worker.lock"))
    try:
        worker_lock.acquire(timeout=WORKER_HANDOVER_SECONDS)
    except Timeout:
        logging.info("Another flush worker is running; it takes the queued jobs")
        return 0
    try:
        all_done = drain(_parse_job(argv))
    finally:
        worker_lock.release()

    _repair_stale_daily_index()
    # End-of-day auto-compilation, once per worker and not once per job.
    maybe_trigger_compilation()
    return 0 if all_done else 1


if __name__ == "__main__":
    raise SystemExit(main())
