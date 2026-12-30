"""
Ingest static source files into the knowledge base.

Reads sources.yaml, resolves file globs, dispatches to type-specific handlers,
and feeds each source file to the Claude Agent SDK for extraction into
knowledge/concepts/ and knowledge/connections/ articles.

Usage:
    uv run python ingest.py                     # incremental (new/changed only)
    uv run python ingest.py --all               # force re-ingest everything
    uv run python ingest.py --source design-specs  # only one source group
    uv run python ingest.py --dry-run           # show what would happen
    uv run python ingest.py --verbose           # print per-file decisions
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import ingest_state
from config import AGENTS_FILE, CONCEPTS_DIR, CONNECTIONS_DIR, KNOWLEDGE_DIR, MODEL_INGEST, COMPILER_AGENT_CWD_NOTE, agent_path, now_iso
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
from source_handlers import get_handler
from utils import (
    SourceGroup,
    file_hash,
    list_wiki_articles,
    load_sources_config,
    migrate_state_mutator,
    resolve_source_files,
    update_state,
)
from compile_truth import (
    compile_truth as regenerate_truth,
    extract_fallback_truth,
    extract_truth_section,
    extract_zones,
)
import dedup

ROOT_DIR = Path(__file__).resolve().parent.parent


# A file that can never succeed (permanently oversize, unsupported, corrupt)
# would otherwise be retried on every run — and each attempt costs a full CLI
# invocation, up to the 600s timeout. Give up after this many consecutive
# failures; --all still forces a retry.
MAX_INGEST_ATTEMPTS = 3


def source_state_key(group: SourceGroup, file_path: Path) -> str:
    """Build the state.json key for a source file: '{source_id}/{filename}'."""
    return f"{group.id}/{file_path.name}"


def record_failure(state: dict, key: str, current_hash: str) -> None:
    """Count a failed attempt against ``key``.

    Tracked separately from ``ingested_sources`` on purpose: recording a
    success hash is what makes a file invisible, so failures must never be
    written there. The attempt counter resets whenever the source file itself
    changes — editing a document that failed is an implicit request to retry.
    """
    def apply_failure(current: dict) -> None:
        failures = current.setdefault("failed_sources", {})
        prev = failures.get(key, {})
        attempts = (
            prev.get("attempts", 0) + 1
            if prev.get("hash") == current_hash
            else 1
        )
        failures[key] = {
            "hash": current_hash,
            "attempts": attempts,
            "last_failed_at": now_iso(),
        }

    apply_failure(state)
    update_state(apply_failure)


def should_skip_after_failures(state: dict, key: str, current_hash: str) -> bool:
    """True once ``key`` has failed MAX_INGEST_ATTEMPTS times unchanged."""
    entry = state.get("failed_sources", {}).get(key, {})
    return (
        entry.get("hash") == current_hash
        and entry.get("attempts", 0) >= MAX_INGEST_ATTEMPTS
    )


def collect_files_to_ingest(
    groups: list[SourceGroup],
    state: dict,
    force_all: bool = False,
    only_source: str | None = None,
    verbose: bool = False,
    only_files: list[str] | None = None,
) -> tuple[list[tuple[SourceGroup, Path]], list[str]]:
    """Resolve all source files, filter to new/changed ones.

    Returns them with the keys of the files that were set aside after repeated
    failure: those are in no way "up to date". ``only_files`` limits both to
    these exact file names; no other file is even opened.
    """
    ingested_sources = state.get("ingested_sources", {})
    to_ingest: list[tuple[SourceGroup, Path]] = []
    exhausted: list[str] = []

    for group in groups:
        if only_source and group.id != only_source:
            continue

        files = resolve_source_files(group)
        if verbose:
            print(f"  {group.id}: {len(files)} files resolved")

        for fpath in files:
            if only_files is not None and fpath.name not in only_files:
                continue
            key = source_state_key(group, fpath)
            current_hash = file_hash(fpath)

            if not force_all:
                prev = ingested_sources.get(key, {})
                if prev.get("hash") == current_hash:
                    if verbose:
                        print(f"    SKIP (unchanged): {fpath.name}")
                    continue
                if should_skip_after_failures(state, key, current_hash):
                    print(f"    SKIP ({MAX_INGEST_ATTEMPTS} failed attempts, "
                          f"unchanged since): {fpath.name} — use --all to retry")
                    exhausted.append(key)
                    continue

            to_ingest.append((group, fpath))
            if verbose:
                print(f"    QUEUE: {fpath.name}")

    return to_ingest, exhausted


def _articles_snapshot() -> dict[str, str | None]:
    return articles_snapshot((CONCEPTS_DIR, CONNECTIONS_DIR))


def _articles_written_for(before: dict[str, str | None], rel_source: str) -> bool:
    return articles_written_for(before, (CONCEPTS_DIR, CONNECTIONS_DIR), rel_source)


def _claims_written_for(before: dict[str, str | None], rel_source: str) -> bool:
    """True if an article changed *and* an Observed claim in it credits ``rel_source``.

    The proof for a group with ``strict_proof``. A citation in the metadata, the
    Timeline or a Synthesized claim does not count, and neither does an article
    in a subfolder, which the search index does not read. An article in the old
    format, without a Truth section, counts as compiled truth reads it. One that
    was unreadable before the run proves nothing.
    """
    anchor = f"[src:{rel_source}]"
    for path, digest in _articles_snapshot().items():
        if digest is None or before.get(path, "") in (None, digest):
            continue
        if Path(path).parent not in (CONCEPTS_DIR, CONNECTIONS_DIR):
            continue
        try:
            content = Path(path).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        observed = (extract_zones(content).observed if extract_truth_section(content) is not None
                    else extract_fallback_truth(content))
        # A "## Notes" after the claims is no longer part of them
        if anchor in re.split(r"^## ", observed, maxsplit=1, flags=re.M)[0]:
            return True
    return False


def recordit_call(group, path):
    """Recognize only RecordIt's own meeting exports, never attachments."""
    if group.id != "calls" or not re.fullmatch(r"[a-f0-9]{12}\.md", path.name):
        return None
    text = path.read_text(encoding="utf-8")
    if not text.startswith("> This file is a recorded call exported by RecordIt.") or (
            f"\n- Meeting id: {path.stem}\n" not in text):
        return None
    header, sep, body = text.partition("\n## Transcript\n")
    title = re.search(r"^# (.+)$", header, re.M)
    date = re.search(r"^- Date: ([\d-]+ [\d:]+)\n- Duration: ([\d:]+)$", header, re.M)
    if not (sep and title and date):
        return None
    transcript, _, questions = body.partition("\n## Questions asked\n")
    lines = [line.partition("] ")[2] for line in transcript.splitlines() if line.strip()]
    sparse = (len(lines) <= 2 and len(" ".join(lines).split()) <= 24 and not questions
              and "\n## Action items\n\n(none)\n\n## Comments\n\n(none)\n" in header)
    summary = header.partition("\n## Summary\n")[2].partition("\n## Action items")[0].strip()
    return title[1], date[1], date[2], lines, sparse, summary


def write_call_record(path, call):
    """Preserve direct evidence without elevating model inferences into observations."""
    title, date, duration, lines, sparse, summary = call
    source = f"sources/calls/{path.name}"
    slug = f"concepts/recordit-call-{path.stem}"
    target = KNOWLEDGE_DIR / (slug + ".md")
    stamp = now_iso()
    def plain(value):
        return re.sub(r"[\[\]<>|]", " ", " ".join(value.split()))

    label = plain(title)[:150]
    facts = [f'RecordIt recorded "{label}" on {date} (duration {duration}).']
    if sparse:
        facts.append(f"The saved transcript contains {len(lines)} segment(s).")
        facts.extend(f'Transcript excerpt — {plain(line)}' for line in lines)
    elif summary and summary != "(no summary)":
        facts.append(f"RecordIt’s saved summary reports: {plain(summary)}")
    else:
        facts.extend(f'Transcript excerpt — {plain(line)}' for line in lines[:3])
    article = (
        f"---\ntitle: {json.dumps(label + ' (' + date + ')', ensure_ascii=False)}\n"
        f'aliases: []\ntags: [recordit, recording]\nsources:\n  - "{source}"\n'
        f"source_type: markdown\nsource_category: calls\nconfidence: 1.0\n"
        f"type: fact\ncreated: {stamp[:10]}\nupdated: {stamp[:10]}\n---\n\n"
        "## Truth\n\n### Observed\n\n"
        + "".join(f"- {fact} [src:{source}]\n" for fact in facts)
        + f"\n## Timeline\n\n### {stamp[:10]} | {source}\n- Imported recording at {stamp}\n"
    )
    if target.exists() and target.read_text(encoding="utf-8") != article:
        raise ValueError(f"Existing article {slug} must be cleaned before replacing it")
    if not target.exists():
        with target.open("x", encoding="utf-8") as f:
            f.write(article)
    index = KNOWLEDGE_DIR / "index.md"
    if not index.exists() or f"[[{slug}]]" not in index.read_text(encoding="utf-8"):
        with index.open("a", encoding="utf-8") as f:
            f.write(f"\n| [[{slug}]] | {label} ({date}) | {source} | {stamp[:10]} |\n")
    with (KNOWLEDGE_DIR / "log.md").open("a", encoding="utf-8") as f:
        f.write(f"\n## [{stamp}] ingest | {path.name}\n- Source: {source}\n"
                f"- Articles created: [[{slug}]] (local recording evidence)\n")


def _repair_request(before: dict[str, str | None], rel_source: str) -> str:
    """What a second run is told when the first one left out the citation."""
    changed = [agent_path(Path(path), KNOWLEDGE_DIR)
               for path, article_hash in _articles_snapshot().items()
               if before.get(path) != article_hash]
    return f"""

## Automatic citation-repair request

The previous invocation exited successfully but validation found no changed article
crediting this exact source: [src:{rel_source}]. Changed articles: {', '.join(changed) or '(none)'}.
Read those articles and the original source document above. If this is a duplicate
source, append [src:{rel_source}] to existing Observed claims that this source
actually supports, keeping all previous anchors and facts. Do not create duplicate
claims. YAML source lists, Timeline mentions, touching files or unrelated edits are
not sufficient. Do not invent facts or add citations to unsupported claims. Use
the same restricted tools and article paths to complete the original task.
"""


async def ingest_source_file(
    group: SourceGroup,
    file_path: Path,
    state: dict,
    *, local_call: bool = False,
) -> tuple[float, bool]:
    """Ingest a single source file into the knowledge base.

    Returns ``(api_cost, succeeded)``. ``succeeded`` is False whenever no
    article was produced, so the caller can report the failure instead of
    printing "Done." over the top of an error. Raises ``UsageLimitReached``
    when no ingest can succeed right now.
    """
    before_snapshot = _articles_snapshot()
    before_log = read_build_log(KNOWLEDGE_DIR)

    # Taken before the file is read: a source edited during the run must be
    # picked up again by the next one.
    digest = file_hash(file_path)
    rel_source = f"sources/{group.id}/{file_path.name}"

    # Only for a group that asked for it: any other goes through the model.
    call = recordit_call(group, file_path) if group.strict_proof or local_call else None
    if local_call and not call:
        raise ValueError("Expected a RecordIt call export")
    if call and (call[4] or local_call):
        write_call_record(file_path, call)
        if not _claims_written_for(before_snapshot, rel_source):
            return 0.0, False
        return save_success(group, file_path, state, digest)

    handler = get_handler(group.type)
    doc = handler(file_path)

    schema = article_schema(AGENTS_FILE.read_text(encoding="utf-8"))
    catalog = article_catalog(KNOWLEDGE_DIR)

    # Duplicate prevention — name the existing articles this source is closest
    # to, so "prefer UPDATE over CREATE" has concrete targets instead of being
    # an instruction to search 678 names. See dedup.py.
    preflight = ""
    try:
        preflight = dedup.format_preflight_block(
            dedup.similar_to_text(doc.content, limit=8)
        )
    except Exception as exc:  # never let dedup block an ingest
        print(f"  Duplicate pre-flight failed (continuing): {exc}", file=sys.stderr)

    timestamp = now_iso()

    # Paths as the agent must use them: relative to its cwd (the knowledge dir).
    concepts_rel = agent_path(CONCEPTS_DIR, KNOWLEDGE_DIR, is_dir=True)
    connections_rel = agent_path(CONNECTIONS_DIR, KNOWLEDGE_DIR, is_dir=True)
    index_rel = agent_path(KNOWLEDGE_DIR / "index.md", KNOWLEDGE_DIR)
    log_rel = agent_path(KNOWLEDGE_DIR / "log.md", KNOWLEDGE_DIR)

    strict_rule = f"""\
- A duplicate import with a different source ID still needs inline provenance.
  If this source corroborates facts already in an article, append
  `[src:{rel_source}]` to the existing supported Observed bullets, retaining their
  earlier anchors. Do not duplicate the facts. Adding this source only to YAML
  `sources` or Timeline does not complete ingestion. Never cite an unsupported claim.
""" if group.strict_proof else ""

    prompt = f"""You are a knowledge compiler. Your job is to read a source document and
extract knowledge into structured wiki articles.

{COMPILER_AGENT_CWD_NOTE}

## Schema (AGENTS.md)

{schema}

## Existing Articles

{catalog}

{preflight}

## Source Document to Ingest

**File:** {file_path.name}
**Source ID:** {group.id}
**Category:** {group.category}
**Type:** {group.type}

{doc.content}

## Your Task

Read the source document above and compile it into wiki articles following the schema.

This is a **{group.category}** source ({group.description}). Unlike daily conversation
logs, this is a structured document — extract its key concepts, decisions, and
architectural patterns.

### Rules:

1. **Extract key concepts** — Identify 2-5 distinct concepts worth their own article.
   A large design spec may warrant more; a small governance doc may warrant 1-2.
2. **Create concept articles** in `{concepts_rel}` — One .md file per concept
   - Use the Truth + Timeline format from AGENTS.md:
     * `## Truth` section with TWO subsections:
       - `### Observed` — facts extracted DIRECTLY from the source. Every bullet
         MUST end with at least one `[src:{rel_source}]` anchor pointing to this
         source file. The anchor is mandatory, not optional — without it the
         claim cannot be re-verified by lint.
       - `### Synthesized` — compiler inferences drawn from combining multiple
         Observed facts. Use sparingly and only when the inference is
         non-obvious. Also anchor where possible.
     * `### Related Concepts` subsection (under Truth): [[wikilinks]] with
       one-line descriptions
     * `---` horizontal rule separator
     * `## Timeline` section: per-source entries documenting what was learned and when
   - Include `sources:` in frontmatter pointing to `{rel_source}`
   - Add `source_type: {group.type}` and `source_category: {group.category}` to frontmatter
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
     * `hypothesis` — unvalidated theory awaiting corroboration. Promote to `discovery`
       or `fact` in a later compile when corroborated by additional sources.
     Pick the MOST specific type that fits. When genuinely uncertain, default to `fact`.
     An unknown value here fails lint — use exactly one of the eight above.
   - Write Truth in encyclopedia style — dense, factual, no "we discovered"
3. **Create connection articles** in `{connections_rel}` if this source reveals
   non-obvious relationships between 2+ existing concepts in the wiki
4. **Update existing articles — with skeptical verification** if this source adds
   new information to concepts already in the wiki:
   - Read the existing article with the Read tool
   - Compare the new info against the article's current Truth section
   - **If the new info CORROBORATES existing Truth:** merge it, bump confidence
     by 0.1 (capped at 1.0), add this source to frontmatter sources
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
5. **Update {index_rel}** — Add new entries to the table
   - Each entry: `| [[path/slug]] | One-line summary | {rel_source} | {timestamp[:10]} |`
6. **Append to {log_rel}** — Add a timestamped entry:
   ```
   ## [{timestamp}] ingest | {file_path.name}
   - Source: {rel_source}
   - Category: {group.category}
   - Articles created: [[concepts/x]], [[concepts/y]]
   - Articles updated: [[concepts/z]] (if any)
   ```
7. **Use tools to check existing articles** — "Existing Articles" above names every
   article. Before creating a new article, check that list for duplicates or
   near-duplicates. To update an existing article, use the Read tool to fetch it
   first, then Edit to modify it. Use Grep to search for related concepts when
   adding [[wikilinks]]. `{index_rel}` is long: Grep it for the row you need instead
   of reading it whole. Prefer UPDATING an existing article over creating a
   near-duplicate.

### Quality standards:
{strict_rule}- Every article must have complete YAML frontmatter (title, aliases, tags, sources,
  source_type, source_category, confidence, created, updated)
- Every article must link to at least 2 other articles via [[wikilinks]]
- Key Points section should have 3-5 bullet points
- Details section should have 2+ paragraphs
- Prefer UPDATING an existing article over creating a near-duplicate
- When multiple source files cover the same topic, the resulting article should
  SYNTHESIZE all of them, not just reflect the latest one

### File paths (use these EXACT paths):
- Write concept articles to: {concepts_rel}
- Write connection articles to: {connections_rel}
- Update index at: {index_rel}
- Append log at: {log_rel}
"""

    if not run_agent(prompt, MODEL_INGEST, KNOWLEDGE_DIR):
        return 0.0, False

    # Exit 0 still isn't proof of work. Verify that the source left a trace in
    # the knowledge base before recording the hash — recording it is what makes
    # the file invisible to future runs.
    if group.strict_proof:
        proved = _claims_written_for(before_snapshot, rel_source)
        if not proved:
            print(f"  Retrying once to repair missing inline citation for {rel_source}")
            prompt += _repair_request(before_snapshot, rel_source)
            if not run_agent(prompt, MODEL_INGEST, KNOWLEDGE_DIR):
                return 0.0, False
            proved = _claims_written_for(before_snapshot, rel_source)
        if not proved and call:
            write_call_record(file_path, call)
            proved = _claims_written_for(before_snapshot, rel_source)
    else:
        proved = _articles_written_for(before_snapshot, rel_source) or build_log_credits(
            before_log, read_build_log(KNOWLEDGE_DIR), "ingest", file_path.name
        )
    if not proved:
        print(f"  Error: claude CLI exited 0 but nothing credits "
              f"{rel_source} — not marking {file_path.name} as ingested",
              file=sys.stderr)
        return 0.0, False

    return save_success(group, file_path, state, digest)


def save_success(
    group: SourceGroup, file_path: Path, state: dict, digest: str,
) -> tuple[float, bool]:
    """Record the hash the file had before it was read, for the CLI and the caller."""
    key = source_state_key(group, file_path)
    entry = {
        "hash": digest,
        "ingested_at": now_iso(),
        "cost_usd": 0.0,
        "source_id": group.id,
    }
    state["ingested_sources"][key] = entry
    update_state(
        lambda current: current.setdefault("ingested_sources", {}).__setitem__(
            key, entry
        )
    )

    return 0.0, True


def ingest_one_safely(group, file_path: Path, state: dict, **options) -> tuple[float, bool]:
    """Run one file's ingest, converting any exception into a normal failure.

    One unreadable file must not abort the batch. Source handlers are
    allowed — expected — to raise: the PDF handler raises on a scanned,
    encrypted or corrupt document, and on "no extractor installed at all".
    With markdown that essentially never happened, so the call site was
    unguarded, and a single bad file would kill the whole run *before* the
    caller's ``record_failure`` bookkeeping — losing the run's other results
    and leaving nothing to explain why. Treated here as this file failing,
    exactly like an empty extraction, so the loop continues and the failure
    is recorded and retried next run.

    Returns ``(cost, succeeded)``. A used-up usage limit is not this file's
    failure and passes through, so that the caller can stop the batch.
    """
    try:
        return asyncio.run(ingest_source_file(group, file_path, state, **options))
    except UsageLimitReached:
        raise
    except Exception as exc:
        print(f"  ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 0.0, False


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest source files into knowledge base")
    parser.add_argument("--all", action="store_true", help="Force re-ingest all sources")
    parser.add_argument("--source", type=str, help="Only ingest a specific source group by id")
    parser.add_argument("--file", action="append", help="Limit to these exact source filenames")
    parser.add_argument("--local-call", action="store_true",
                        help="Use the exported meeting record without remote synthesis")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be ingested")
    parser.add_argument("--verbose", action="store_true", help="Print per-file decisions")
    args = parser.parse_args()
    if args.local_call and (args.source != "calls" or not args.file):
        parser.error("--local-call requires --source calls and --file")
    if args.file and not args.source:
        parser.error("--file requires --source")

    if args.dry_run:
        _run(args)
        return
    with knowledge_writer_lock():
        _run(args)


def _run(args: argparse.Namespace) -> None:
    state = update_state(migrate_state_mutator)

    groups = load_sources_config()
    if not groups:
        print("No sources.yaml found or no source groups defined.")
        print("Copy sources.yaml.example to sources.yaml and customize it.")
        return

    if args.source:
        valid_ids = [g.id for g in groups]
        if args.source not in valid_ids:
            print(f"Error: source group '{args.source}' not found.")
            print(f"Available: {', '.join(valid_ids)}")
            sys.exit(1)

    to_ingest, exhausted = collect_files_to_ingest(
        groups, state,
        force_all=args.all,
        only_source=args.source,
        verbose=args.verbose,
        only_files=args.file,
    )

    if not to_ingest:
        if exhausted:
            print(f"Nothing to ingest, but {len(exhausted)} file(s) were set aside after "
                  f"{MAX_INGEST_ATTEMPTS} failed attempts and are NOT in the knowledge base.",
                  file=sys.stderr)
            sys.exit(1)
        print("Nothing to ingest — all source files are up to date.")
        return

    print(f"{'[DRY RUN] ' if args.dry_run else ''}Files to ingest ({len(to_ingest)}):")
    for group, fpath in to_ingest:
        print(f"  [{group.id}] {fpath.name}")

    if args.dry_run:
        return

    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    CONCEPTS_DIR.mkdir(parents=True, exist_ok=True)
    CONNECTIONS_DIR.mkdir(parents=True, exist_ok=True)

    # Clear any prior stop signal — a fresh run shouldn't honor a stale flag.
    ingest_state.clear_stop()
    started = time.time()
    total = len(to_ingest)
    ingest_state.write_status(
        phase="starting", processed=0, total=total, started_at=started,
    )

    total_cost = 0.0
    stopped = False
    limit_reached = False
    failed: list[str] = []
    for i, (group, fpath) in enumerate(to_ingest, 1):
        if ingest_state.should_stop():
            print(f"\nStop requested — halting after {i - 1}/{total} files.")
            ingest_state.clear_stop()
            stopped = True
            break

        print(f"\n[{i}/{total}] Ingesting [{group.id}] {fpath.name}...")
        ingest_state.write_status(
            phase="running",
            current_file=f"{group.id}/{fpath.name}",
            processed=i - 1,
            total=total,
            total_cost=total_cost,
            started_at=started,
        )
        try:
            options = {"local_call": True} if args.local_call else {}
            cost, ok = ingest_one_safely(group, fpath, state, **options)
        except UsageLimitReached:
            # Every further file would fail the same way, and three failed
            # attempts would set each of them aside for good.
            print(f"\nUsage limit reached — halting after {i - 1}/{total} files. "
                  "Run ingest again when the limit resets.", file=sys.stderr)
            stopped = limit_reached = True
            break
        total_cost += cost
        key = source_state_key(group, fpath)
        if ok:
            state.get("failed_sources", {}).pop(key, None)
            update_state(
                lambda current: current.setdefault(
                    "failed_sources", {}
                ).pop(key, None)
            )
        else:
            failed.append(key)
            record_failure(state, key, file_hash(fpath))
        ingest_state.write_status(
            phase="running",
            current_file=f"{group.id}/{fpath.name}",
            processed=i,
            total=total,
            total_cost=total_cost,
            started_at=started,
        )
        # Never print "Done." over the top of an error — that is what made the
        # 2026-07-26 failures look like successes in the run output.
        print("  Done." if ok else "  NOT ingested — will retry on the next run.")

    final_phase = "stopped" if stopped else "finished"
    # When stopped at iteration i, files 1..i-1 actually completed; iteration
    # i was aborted before its Sonnet call. When finished cleanly, all
    # `total` files completed.
    processed_count = (i - 1) if stopped else total
    ingest_state.write_status(
        phase=final_phase,
        processed=processed_count,
        total=total,
        total_cost=total_cost,
        started_at=started,
    )

    articles = list_wiki_articles()

    # Incremental vector re-embed of anything the LLM just touched.
    # Hash-based — skips articles whose content didn't change.
    # Failure here is non-fatal: it logs and moves on so a transient
    # Chroma hiccup doesn't mask a successful ingest.
    try:
        from reindex import reindex_articles
        embedded, skipped = reindex_articles(force=False)
        if embedded:
            print(f"Vector index: embedded {embedded} changed articles (skipped {skipped})")
    except Exception as exc:
        print(f"  Vector embed skipped: {exc}", file=sys.stderr)

    regenerate_truth()
    print(f"\nIngestion complete. Total cost: ${total_cost:.2f}")
    if failed:
        # Loud and last: an ingest that produced nothing used to be
        # indistinguishable from a clean run in this summary.
        print(f"\n{len(failed)} file(s) FAILED and were not ingested:")
        for name in failed:
            print(f"  - {name}")
        print("Their hashes were not recorded, so the next run retries them "
              f"(up to {MAX_INGEST_ATTEMPTS} attempts, then --all to force).")
    if failed or limit_reached or exhausted:
        sys.exit(1)
    print(f"Knowledge base: {len(articles)} articles")


if __name__ == "__main__":
    main()
