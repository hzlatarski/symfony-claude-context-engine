"""What ``compile.py`` and ``ingest.py`` share: one LLM run that writes articles.

Both hand a source text to a confined ``claude -p`` agent and then have to prove
that the agent really wrote knowledge, because recording a source's hash makes
that source invisible to every later run.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

from filelock import FileLock, Timeout

from config import (
    CLAUDE_BIN,
    NO_WINDOW_CREATIONFLAGS,
    compiler_agent_cwd,
    compiler_agent_permission_args,
)
from utils import cli_failure_detail, is_usage_limit

AGENT_TIMEOUT_SECONDS = 600
WRITER_LOCK_FILE = Path(__file__).resolve().parent / "compile.lock"


class UsageLimitReached(RuntimeError):
    """The subscription allowance is used up; every further run would fail too."""


@contextmanager
def knowledge_writer_lock() -> Iterator[None]:
    """Allow one compile or ingest at a time.

    Two agents editing ``index.md`` and the same articles overwrite each other,
    and each would take the other's changes for its own proof of work.
    """
    lock = FileLock(str(WRITER_LOCK_FILE))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        print("Another compile or ingest is running; waiting for it to finish...", flush=True)
        lock.acquire()
    try:
        yield
    finally:
        lock.release()


# ── Prompt parts ──────────────────────────────────────────────────────

# From this heading on AGENTS.md documents hooks, scripts and state files for
# people. The agent has file tools only, so that half was dead weight.
_SCHEMA_END = "\n## Full Project Structure"


def article_schema(agents_md: str) -> str:
    """The part of AGENTS.md that says how to write articles."""
    return agents_md.split(_SCHEMA_END, 1)[0].rstrip()


def article_catalog(knowledge_dir: Path) -> str:
    """Every article slug on disk, grouped by folder, for the agent's prompt.

    The agent needs the *names*: as wikilink targets and to see that an article
    exists. Built from the files and not from ``index.md``, because the agent
    itself maintains that table and it drifts: on a 1,628-article base it missed
    192 articles, repeated 63, and was twice as long.
    """
    sections = []
    for folder in ("concepts", "connections", "qa"):
        names = sorted(path.stem for path in (knowledge_dir / folder).glob("*.md"))
        if names:
            sections.append(
                f"### {folder}/ — link as `[[{folder}/<name>]]`\n\n" + "\n".join(names)
            )
    return "\n\n".join(sections) or "(no articles yet)"


# ── The run ───────────────────────────────────────────────────────────

def run_agent(prompt: str, model: str, knowledge_dir: Path) -> bool:
    """Run the article-writing agent on ``prompt``. True when it exited with 0.

    A non-zero exit is a failure even when the CLI explains itself on stdout:
    accepting "Prompt is too long" as an answer once marked every source as
    ingested without writing a single article.
    """
    # Strip ANTHROPIC_API_KEY so claude uses subscription auth, not API credits
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    command = [
        CLAUDE_BIN, "-p",
        "--model", model,
        "--no-session-persistence",
        "--output-format", "text",
        "--max-turns", "30",
        # Least privilege: read and write only under knowledge/ (the cwd).
        *compiler_agent_permission_args(),
    ]
    try:
        result = subprocess.run(
            command,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=AGENT_TIMEOUT_SECONDS,
            cwd=compiler_agent_cwd(knowledge_dir),
            env=env,
            creationflags=NO_WINDOW_CREATIONFLAGS,
        )
    except subprocess.TimeoutExpired:
        print(f"  Error: claude CLI timed out after {AGENT_TIMEOUT_SECONDS}s", file=sys.stderr)
        return False
    except Exception as exc:
        print(f"  Error: {exc}", file=sys.stderr)
        return False
    if result.returncode == 0:
        return True

    detail = cli_failure_detail(result)
    print(f"  Error: claude CLI exited {result.returncode} — {detail}", file=sys.stderr)
    if is_usage_limit(detail):
        raise UsageLimitReached(detail)
    return False


# ── Proof of work ─────────────────────────────────────────────────────

def _article_bytes(directories: Iterable[Path]) -> Iterator[tuple[str, bytes]]:
    for directory in directories:
        for path in directory.rglob("*.md"):
            try:
                yield str(path), path.read_bytes()
            except OSError:
                continue


def articles_snapshot(directories: Iterable[Path]) -> dict[str, str]:
    """Hash of every article, keyed by path.

    Content hashes rather than mtimes: an mtime comparison accepts a bare
    ``touch`` as proof that knowledge was produced, and misses a real same-tick
    rewrite on a coarse-resolution filesystem.
    """
    return {
        path: hashlib.sha256(data).hexdigest() for path, data in _article_bytes(directories)
    }


def articles_written_for(
    before: dict[str, str], directories: Iterable[Path], rel_source: str,
) -> bool:
    """True if an article changed *and* credits ``rel_source``.

    "Some article changed" is not enough: the user may edit one meanwhile. The
    changed article must carry this source's ``[src:...]`` anchor, which the
    prompt demands on every extracted claim.

    Hashes the raw bytes, exactly like the snapshot. Hashing decoded text made
    every CRLF article look changed, so any failed run passed as a success.
    """
    anchor = f"[src:{rel_source}]".encode("utf-8")
    return any(
        anchor in data and before.get(path) != hashlib.sha256(data).hexdigest()
        for path, data in _article_bytes(directories)
    )


def read_build_log(knowledge_dir: Path) -> str:
    """knowledge/log.md, which every run is told to append to."""
    try:
        return (knowledge_dir / "log.md").read_text(encoding="utf-8")
    except OSError:
        return ""


def build_log_credits(before: str, after: str, verb: str, source_name: str) -> bool:
    """Whether log.md gained a ``<verb> | <source>`` entry during the run.

    The second accepted proof: a source that existing articles already cover can
    legitimately change none of them, and rejecting that forever would repeat
    the same LLM run on every pass.

    Only a strict append counts. In a rewritten or truncated file an entry of an
    earlier run would satisfy the check. The instructed heading is required; a
    lone ``- Source:`` line also appears in other kinds of entry. A folder
    prefix is tolerated because both spellings occur.
    """
    if after == before or not after.startswith(before):
        return False
    heading = re.compile(rf"{verb}\s*\|\s*(?:[^\s|]+/)?{re.escape(source_name)}(?=\s|$)")
    return heading.search(after[len(before):]) is not None
