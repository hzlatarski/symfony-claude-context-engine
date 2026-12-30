"""
Compile daily conversation logs into structured knowledge articles.

This is the "LLM compiler" - it reads daily logs (source code) and produces
organized knowledge articles (the executable).

Usage:
    uv run python compile.py                    # compile new/changed logs only
    uv run python compile.py --all              # force recompile everything
    uv run python compile.py --file daily/2026-04-01.md  # compile a specific log
    uv run python compile.py --dry-run          # show what would be compiled
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

from config import AGENTS_FILE, CONCEPTS_DIR, CONNECTIONS_DIR, DAILY_DIR, KNOWLEDGE_DIR, MODEL_COMPILE, COMPILER_AGENT_CWD_NOTE, agent_path, now_iso
from kb_writer import (
    UsageLimitReached,
    article_catalog,
    article_schema,
    articles_snapshot,
    articles_written_for,
    build_log_credits,
    knowledge_writer_lock,
    read_build_log,
    run_agent,
)
from utils import (
    content_hash,
    file_hash,
    list_raw_files,
    list_wiki_articles,
    migrate_state_mutator,
    update_state,
)
from compile_truth import compile_truth as regenerate_truth
import dedup


# ── Paths for the LLM to use ──────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent

# How many times an unchanged daily log may fail before it is set aside.
MAX_COMPILE_ATTEMPTS = 3


# Older versions of flush.py wrote "nothing worth saving" and error notices into
# the daily log. They are not knowledge, and a day that holds nothing else is
# not worth an LLM run.
_FLUSH_NOTICE_RE = re.compile(
    r"^### Memory Flush \(\d\d:\d\d\)\n+FLUSH_(?:OK|ERROR)[^\n]*\n*", re.MULTILINE
)
_LOG_TEMPLATE_RE = re.compile(r"# Daily Log: .*|## Sessions|## Memory Maintenance")


def _strip_flush_notices(log_content: str) -> str:
    return _FLUSH_NOTICE_RE.sub("", log_content)


def _has_entries(log_content: str) -> bool:
    """Whether a daily log holds more than its empty template."""
    return any(
        line.strip() and not _LOG_TEMPLATE_RE.fullmatch(line.strip())
        for line in log_content.splitlines()
    )


async def compile_daily_log(log_path: Path, state: dict) -> bool:
    """Compile a single daily log into knowledge articles.

    Returns whether the external compile completed and produced credited output.
    Raises ``UsageLimitReached`` when no compile can succeed right now.
    """
    # The hash of the bytes that are compiled. Sessions keep appending to
    # today's log during the run; hashing the file afterwards would mark those
    # new entries as compiled although the agent never saw them.
    raw = log_path.read_bytes()
    digest = content_hash(raw)
    log_content = _strip_flush_notices(raw.decode("utf-8").replace("\r\n", "\n"))
    if not _has_entries(log_content):
        print(f"  {log_path.name} holds no session entries; nothing to compile")
        _record_compiled(log_path.name, digest, state)
        return True

    schema = article_schema(AGENTS_FILE.read_text(encoding="utf-8"))
    catalog = article_catalog(KNOWLEDGE_DIR)

    # Duplicate prevention. Telling the model to "check the list for
    # near-duplicates" against 678 names does not work — the KB has
    # byte-identical articles under two slugs to prove it. Naming the specific
    # articles this source is semantically closest to gives it something it can
    # actually act on. Zero cost: local embeddings, no LLM, no network.
    preflight = ""
    try:
        preflight = dedup.format_preflight_block(
            dedup.similar_to_text(log_content, limit=8)
        )
    except Exception as exc:  # never let dedup block a compile
        print(f"  Duplicate pre-flight failed (continuing): {exc}", file=sys.stderr)

    timestamp = now_iso()
    before = _articles_snapshot()
    before_log = read_build_log(KNOWLEDGE_DIR)

    # Paths as the agent must use them: relative to its cwd (the knowledge dir).
    concepts_rel = agent_path(CONCEPTS_DIR, KNOWLEDGE_DIR, is_dir=True)
    connections_rel = agent_path(CONNECTIONS_DIR, KNOWLEDGE_DIR, is_dir=True)
    index_rel = agent_path(KNOWLEDGE_DIR / "index.md", KNOWLEDGE_DIR)
    log_rel = agent_path(KNOWLEDGE_DIR / "log.md", KNOWLEDGE_DIR)

    prompt = f"""You are a knowledge compiler. Your job is to read a daily conversation log
and extract knowledge into structured wiki articles.

{COMPILER_AGENT_CWD_NOTE}

## Schema (AGENTS.md)

{schema}

## Existing Articles

{catalog}

{preflight}

## Daily Log to Compile

**File:** {log_path.name}

{log_content}

## Your Task

Read the daily log above and compile it into wiki articles following the schema exactly.

### Rules:

1. **Extract key concepts** - Identify 3-7 distinct concepts worth their own article
2. **Create concept articles** in `{concepts_rel}` - One .md file per concept
   - Use the Truth + Timeline format from AGENTS.md:
     * `## Truth` section with TWO subsections:
       - `### Observed` — facts extracted DIRECTLY from the source. Every bullet
         MUST end with at least one `[src:daily/YYYY-MM-DD.md]` anchor pointing
         to the daily log the fact came from. The anchor is mandatory, not
         optional — without it the claim cannot be re-verified by lint.
       - `### Synthesized` — compiler inferences drawn from combining multiple
         Observed facts. Use sparingly and only when the inference is
         non-obvious. Also anchor where possible.
     * `### Related Concepts` subsection (under Truth): [[wikilinks]] with
       one-line descriptions
     * `---` horizontal rule separator
     * `## Timeline` section: per-source entries documenting what was learned and when
   - Include `sources:` in frontmatter pointing to the daily log file
   - Include `confidence:` in frontmatter (0.0-1.0) based on how validated the info is:
     * 0.8-1.0: Firm decisions, verified facts, implemented and tested
     * 0.6-0.8: Patterns observed multiple times, strong consensus
     * 0.4-0.6: Single observation, reasonable but unverified
     * 0.2-0.4: Speculation, tentative plans, may change
   - Include `type:` in frontmatter — exactly one of the eight canonical values:
     * `fact` — static knowledge not bound to a moment ("Stimulus uses kebab-case")
     * `event` — something that happened on a date ("launched onboarding v2")
     * `discovery` — finding from debugging/investigation ("root cause: missing index on sessions.user_id")
     * `preference` — user preference or stylistic rule ("don't mock the database in tests")
     * `advice` — actionable guidance for future sessions ("run Tailwind rebuild after editing app.css")
     * `decision` — locked-in architectural choice ("using framework X, not framework Y")
     * `tension` — known unresolved architectural conflict actively being worked through
       (e.g. "should we keep both Stripe and PayPal or consolidate?"). Distinct from
       contradictions, which are accidentally inconsistent claims auto-detected by lint.
     * `hypothesis` — unvalidated theory awaiting corroboration ("we suspect the slow
       query comes from missing index on user_id"). Promote to `discovery` or `fact`
       in a later compile when corroborated.
     Pick the MOST specific type that fits. When genuinely uncertain, default to `fact`.
     An unknown value here fails lint — use exactly one of the eight above.
   - Write Truth in encyclopedia style — dense, factual, no "we discovered"
3. **Create connection articles** in `{connections_rel}` if this log reveals non-obvious
   relationships between 2+ existing concepts
4. **Update existing articles — with skeptical verification** if this log adds
   new information to concepts already in the wiki:
   - Read the existing article with the Read tool
   - Compare the new info against the article's current Truth section
   - **If the new info CORROBORATES existing Truth:** merge it, bump confidence
     by 0.1 (capped at 1.0), add the daily log to frontmatter sources
   - **If the new info CONTRADICTS existing Truth:** do NOT silently overwrite.
     Instead:
       (a) Keep the existing Truth unchanged
       (b) Append a `### Conflict <YYYY-MM-DD>` subsection to Timeline documenting
           both the old and new claim with evidence from each source
       (c) Emit a line in your final response starting with `CONTRADICTION: `
           followed by `[concepts/<slug>]` or `[connections/<slug>]` or `[qa/<slug>]`
           and a one-line description, using the exact bracket format so that
           lint.py can parse it
       (d) LOWER confidence by 0.1 (floor 0.1) to reflect the unresolved conflict
   - **If the new info EXTENDS existing Truth** (adds non-conflicting detail):
     merge it into Key Points without changing confidence
   - Never overwrite a factual claim in Truth without running the above check
5. **Update {index_rel}** - Add new entries to the table
   - Each entry: `| [[path/slug]] | One-line summary | source-file | {timestamp[:10]} |`
6. **Append to {log_rel}** - Add a timestamped entry:
   ```
   ## [{timestamp}] compile | {log_path.name}
   - Source: daily/{log_path.name}
   - Articles created: [[concepts/x]], [[concepts/y]]
   - Articles updated: [[concepts/z]] (if any)
   ```
7. **Use tools to check existing articles** — "Existing Articles" above names every
   article. Before creating a new article, check that list for duplicates or
   near-duplicates. To update an existing article, use the Read tool to fetch it
   first, then Edit to modify it. Use Grep to search for related concepts when
   adding [[wikilinks]]. `{index_rel}` is long: Grep it for the row you need instead
   of reading it whole.

### File paths:
- Write concept articles to: {concepts_rel}
- Write connection articles to: {connections_rel}
- Update index at: {index_rel}
- Append log at: {log_rel}

### Quality standards:
- Every article must have complete YAML frontmatter
- Every article must link to at least 2 other articles via [[wikilinks]]
- Key Points section should have 3-5 bullet points
- Details section should have 2+ paragraphs
- Related Concepts section should have 2+ entries
- Sources section should cite the daily log with specific claims extracted
"""

    if not run_agent(prompt, MODEL_COMPILE, KNOWLEDGE_DIR):
        _record_compile_failure(log_path.name, digest)
        return False

    rel_source = f"daily/{log_path.name}"
    if not (
        _articles_written_for(before, rel_source)
        or build_log_credits(
            before_log, read_build_log(KNOWLEDGE_DIR), "compile", log_path.name
        )
    ):
        print(
            f"  Error: claude CLI exited 0 but recorded no knowledge credited "
            f"to {rel_source}",
            file=sys.stderr,
        )
        _record_compile_failure(log_path.name, digest)
        return False

    _record_compiled(log_path.name, digest, state)
    return True


def _articles_snapshot() -> dict[str, str | None]:
    return articles_snapshot((CONCEPTS_DIR, CONNECTIONS_DIR))


def _articles_written_for(before: dict[str, str | None], rel_source: str) -> bool:
    return articles_written_for(before, (CONCEPTS_DIR, CONNECTIONS_DIR), rel_source)


def _record_compiled(name: str, digest: str, state: dict) -> None:
    """Record a finished daily log (cost 0.0: subscription, not API credits)."""
    entry = {"hash": digest, "compiled_at": now_iso(), "cost_usd": 0.0}
    state.setdefault("ingested_daily", {})[name] = entry

    def apply(current: dict) -> None:
        current.setdefault("ingested_daily", {})[name] = entry
        current.get("failed_daily", {}).pop(name, None)

    update_state(apply)


def _record_compile_failure(name: str, digest: str) -> None:
    """Count a failed attempt so a broken source stops retrying forever.

    Deliberately separate from ``ingested_daily``: recording a success hash is
    what makes a source invisible, so a failure must never be written there.
    The counter is keyed to the file's current hash, so editing the daily log
    is an implicit request to retry. Mirrors ``ingest.record_failure``.
    """
    def apply_failure(current: dict) -> None:
        failures = current.setdefault("failed_daily", {})
        previous = failures.get(name, {})
        attempts = (
            previous.get("attempts", 0) + 1
            if previous.get("hash") == digest
            else 1
        )
        failures[name] = {
            "hash": digest,
            "attempts": attempts,
            "last_failed_at": now_iso(),
        }

    update_state(apply_failure)


def partition_logs(
    all_logs: list[Path], state: dict
) -> tuple[list[Path], list[Path]]:
    """Split sources into (worth compiling now, set aside after repeated failure)."""
    ingested = state.get("ingested_daily", {})
    failures = state.get("failed_daily", {})
    selected: list[Path] = []
    exhausted: list[Path] = []
    for log_path in all_logs:
        name = log_path.name
        digest = file_hash(log_path)
        if ingested.get(name, {}).get("hash") == digest:
            continue
        failure = failures.get(name, {})
        if (
            failure.get("hash") == digest
            and failure.get("attempts", 0) >= MAX_COMPILE_ATTEMPTS
        ):
            exhausted.append(log_path)
            continue
        selected.append(log_path)
    return selected, exhausted


def select_logs_to_compile(all_logs: list[Path], state: dict) -> list[Path]:
    """Filter to sources that are new, changed, or still worth retrying."""
    return partition_logs(all_logs, state)[0]


async def compile_logs(logs: list[Path], state: dict) -> list[bool]:
    """Compile logs oldest-first with exactly one knowledge writer."""
    results: list[bool] = []
    for log in sorted(logs, key=lambda path: path.name):
        try:
            results.append(await compile_daily_log(log, state))
        except UsageLimitReached:
            # Not the log's fault, so no failed attempt is recorded, and the
            # remaining logs would only fail the same way.
            print(f"  Usage limit reached; stopped at {log.name}.", file=sys.stderr)
            results.append(False)
            break
    return results


def _main_unlocked(args: argparse.Namespace) -> int:
    state = update_state(migrate_state_mutator)

    # Determine which files to compile
    if args.file:
        target = Path(args.file)
        if not target.is_absolute():
            target = DAILY_DIR / target.name
        if not target.exists():
            # Try resolving relative to project root
            target = ROOT_DIR / args.file
        if not target.exists():
            print(f"Error: {args.file} not found")
            return 2
        to_compile = [target]
        exhausted: list[Path] = []
    else:
        all_logs = list_raw_files()
        if args.all:
            to_compile, exhausted = all_logs, []
        else:
            to_compile, exhausted = partition_logs(all_logs, state)

    if exhausted:
        # Never call these "up to date". They were never compiled; they were
        # set aside after repeated failure, and saying otherwise would hide a
        # real gap in the knowledge base behind a success message.
        print(
            f"{len(exhausted)} daily log(s) set aside after "
            f"{MAX_COMPILE_ATTEMPTS} failed attempts — not compiled. "
            f"Fix the cause or rerun with --all to retry:",
            file=sys.stderr,
        )
        for log_path in exhausted:
            print(f"  - {log_path.name}", file=sys.stderr)

    if not to_compile:
        if exhausted:
            return 1
        print("Nothing to compile - all daily logs are up to date.")
        return 0

    print(f"{'[DRY RUN] ' if args.dry_run else ''}Files to compile ({len(to_compile)}):")
    for f in to_compile:
        print(f"  - {f.name}")

    if args.dry_run:
        return 0

    print(f"\nCompiling {len(to_compile)} logs oldest-first...")
    results = asyncio.run(compile_logs(to_compile, state))
    failed_count = results.count(False)
    succeeded_count = results.count(True)
    print(f"  Completed {succeeded_count}/{len(to_compile)} daily logs.")

    articles = list_wiki_articles()

    # Incremental vector re-embed of anything the LLM just touched.
    # Hash-based — skips articles whose content didn't change.
    # Failure here is non-fatal: it logs and moves on so a transient
    # Chroma hiccup doesn't mask a successful compile.
    try:
        from reindex import reindex_articles
        embedded, skipped = reindex_articles(force=False)
        if embedded:
            print(f"Vector index: embedded {embedded} changed articles (skipped {skipped})")
    except Exception as exc:
        print(f"  Vector embed skipped: {exc}", file=sys.stderr)

    regenerate_truth()
    print("\nCompilation pass complete. Total cost: $0.00")
    print(f"Knowledge base: {len(articles)} articles")
    if failed_count:
        print(
            f"{failed_count} daily log(s) failed and remain eligible for retry.",
            file=sys.stderr,
        )
        return 1
    return 1 if exhausted else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile daily logs into knowledge articles")
    parser.add_argument("--all", action="store_true", help="Force recompile all logs")
    parser.add_argument("--file", type=str, help="Compile a specific daily log file")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be compiled")
    args = parser.parse_args()

    with knowledge_writer_lock():
        return _main_unlocked(args)

if __name__ == "__main__":
    raise SystemExit(main())
