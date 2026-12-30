"""
Lint the knowledge base for structural and semantic health.

Runs the structural checks listed in ``main`` (free) and the contradiction
check (LLM).

Usage:
    uv run python lint.py                    # all checks
    uv run python lint.py --structural-only  # skip LLM checks (faster, cheaper)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
from functools import lru_cache
from pathlib import Path

from config import KNOWLEDGE_DIR, REPORTS_DIR, now_iso, today_iso
from utils import (
    extract_typed_wikilinks,
    extract_wikilinks,
    file_hash,
    get_article_word_count,
    list_raw_files,
    known_source_keys,
    list_wiki_articles,
    load_contradictions,
    load_state,
    resolve_article_path,
    save_contradictions,
    update_state,
    wiki_article_exists,
)

ROOT_DIR = Path(__file__).resolve().parent.parent

# Valid slug prefixes for the contradiction quarantine. Any slug extracted
# from the LLM's output that doesn't start with one of these is dropped —
# this is what prevents the LLM hallucinating "compiled-truth" or "daily/foo"
# from corrupting the quarantine set.
VALID_SLUG_PREFIXES = ("concepts/", "connections/", "qa/")

# Wikilink prefixes that point at wiki articles on disk (and therefore
# are subject to broken-link / backlink linting). Anything else inside
# ``[[...]]`` is treated as an external citation — for example, the
# ``[[sources/...]]`` references the compile prompt produces to anchor
# articles to their original source files. Those targets live OUTSIDE
# the wiki tree, so trying to resolve them under ``knowledge/`` would
# always fail and get flagged as broken when they're actually fine.
_WIKI_LINK_PREFIXES = ("concepts/", "connections/", "qa/")


@lru_cache(maxsize=None)
def _text_version(path: Path, _mtime_ns: int, _size: int) -> str:
    return path.read_text(encoding="utf-8")


def _read(path: Path) -> str:
    """Article text; ten checks read every article, the disk only once."""
    stat = path.stat()
    return _text_version(path, stat.st_mtime_ns, stat.st_size)


def _is_wiki_link(link: str) -> bool:
    """True if ``link`` targets a wiki article (vs. an external citation)."""
    return any(link.startswith(p) for p in _WIKI_LINK_PREFIXES)


def check_broken_links() -> list[dict]:
    """Check for [[wikilinks]] that point to non-existent wiki articles.

    Only ``concepts/``, ``connections/``, and ``qa/`` prefixes are
    validated — see ``_is_wiki_link``. ``[[sources/...]]`` and
    ``[[daily/...]]`` references point outside the wiki tree (to
    external source files and raw daily logs respectively) and would
    always falsely fail an existence check under ``knowledge/``.
    """
    issues = []
    for article in list_wiki_articles():
        content = _read(article)
        rel = article.relative_to(KNOWLEDGE_DIR)
        for link in extract_wikilinks(content):
            if not _is_wiki_link(link):
                continue
            if not wiki_article_exists(link):
                issues.append({
                    "severity": "error",
                    "check": "broken_link",
                    "file": str(rel),
                    "detail": f"Broken link: [[{link}]] - target does not exist",
                    "auto_fixable": True,
                    "broken_target": link,
                })
    return issues


def check_orphan_pages() -> list[dict]:
    """Check for articles that no other article links to."""
    issues = []
    linked: set[str] = set()
    for article in list_wiki_articles():
        own_slug = article.relative_to(KNOWLEDGE_DIR).as_posix().removesuffix(".md")
        linked.update(link for link in extract_wikilinks(_read(article)) if link != own_slug)
    for article in list_wiki_articles():
        rel = article.relative_to(KNOWLEDGE_DIR)
        link_target = rel.as_posix().removesuffix(".md")
        if link_target not in linked:
            issues.append({
                "severity": "warning",
                "check": "orphan_page",
                "file": str(rel),
                "detail": f"Orphan page: no other articles link to [[{link_target}]]",
            })
    return issues


def check_orphan_sources() -> list[dict]:
    """Check for daily logs that haven't been compiled yet."""
    state = load_state()
    ingested = state.get("ingested_daily", state.get("ingested", {}))
    issues = []
    for log_path in list_raw_files():
        if log_path.name not in ingested:
            issues.append({
                "severity": "warning",
                "check": "orphan_source",
                "file": f"daily/{log_path.name}",
                "detail": f"Uncompiled daily log: {log_path.name} has not been ingested",
            })
    return issues


def check_stale_articles() -> list[dict]:
    """Check if source daily logs have changed since compilation."""
    state = load_state()
    ingested = state.get("ingested_daily", state.get("ingested", {}))
    issues = []
    for log_path in list_raw_files():
        rel = log_path.name
        if rel in ingested:
            stored_hash = ingested[rel].get("hash", "")
            current_hash = file_hash(log_path)
            if stored_hash != current_hash:
                issues.append({
                    "severity": "warning",
                    "check": "stale_article",
                    "file": f"daily/{rel}",
                    "detail": f"Stale: {rel} has changed since last compilation",
                    "auto_fixable": True,
                    "daily_name": rel,
                })
    return issues


def check_missing_backlinks() -> list[dict]:
    """Check for asymmetric links: A links to B but B doesn't link to A."""
    issues = []
    for article in list_wiki_articles():
        content = _read(article)
        rel = article.relative_to(KNOWLEDGE_DIR)
        source_link = str(rel).replace(".md", "").replace("\\", "/")

        for link in extract_wikilinks(content):
            if not _is_wiki_link(link):
                continue
            if wiki_article_exists(link):
                target_content = _read(KNOWLEDGE_DIR / f"{link}.md")
                if f"[[{source_link}]]" not in target_content:
                    issues.append({
                        "severity": "suggestion",
                        "check": "missing_backlink",
                        "file": str(rel),
                        "detail": f"[[{source_link}]] links to [[{link}]] but not vice versa",
                        "auto_fixable": True,
                        "source_slug": source_link,
                        "target_slug": link,
                    })
    return issues


def check_sparse_articles() -> list[dict]:
    """Check for articles with fewer than 200 words."""
    issues = []
    for article in list_wiki_articles():
        word_count = get_article_word_count(article)
        if word_count < 200:
            rel = article.relative_to(KNOWLEDGE_DIR)
            issues.append({
                "severity": "suggestion",
                "check": "sparse_article",
                "file": str(rel),
                "detail": f"Sparse article: {word_count} words (minimum recommended: 200)",
            })
    return issues


def check_source_anchors() -> list[dict]:
    """Verify that [src:...] anchors in articles point to existing files.

    Articles without any anchors get a "suggestion" (non-blocking) so that
    legacy articles continue to work until they migrate organically. Broken
    anchors (file doesn't exist) get an "error" because they are falsifiable
    claims about source existence.
    """
    from utils import extract_source_anchors, verify_source_anchor

    source_keys = known_source_keys()
    is_valid = lru_cache(maxsize=None)(
        lambda anchor: verify_source_anchor(anchor, source_keys)
    )
    issues = []
    for article in list_wiki_articles():
        content = _read(article)
        rel = article.relative_to(KNOWLEDGE_DIR)
        anchors = extract_source_anchors(content)

        if not anchors:
            issues.append({
                "severity": "suggestion",
                "check": "missing_source_anchor",
                "file": str(rel),
                "detail": "No [src:...] anchors found - Truth bullets cannot be re-verified",
            })
            continue

        for anchor in anchors:
            if not is_valid(anchor):
                issues.append({
                    "severity": "error",
                    "check": "broken_source_anchor",
                    "file": str(rel),
                    "detail": f"Broken anchor: [src:{anchor}] - file does not exist",
                    "auto_fixable": True,
                    "broken_anchor": anchor,
                })

    return issues


def check_wikilink_relations() -> list[dict]:
    """Validate trailing ``{relation}`` annotations on typed wikilinks.

    Untyped ``[[target]]`` links are unaffected. Typed ``[[target]]{relation}``
    links must use a relation listed in ``config.WIKILINK_RELATIONS``.
    Unknown relations are an error because they break the graph-querying
    contract — a typo silently demotes the link to "no relation" in any
    consumer that filters on relation type.
    """
    from config import WIKILINK_RELATIONS

    issues = []
    for article in list_wiki_articles():
        content = _read(article)
        rel = article.relative_to(KNOWLEDGE_DIR)
        for target, relation in extract_typed_wikilinks(content):
            if relation is None:
                continue
            if relation not in WIKILINK_RELATIONS:
                issues.append({
                    "severity": "error",
                    "check": "invalid_wikilink_relation",
                    "file": str(rel),
                    "detail": (
                        f"[[{target}]]{{{relation}}} uses unknown relation "
                        f"{relation!r}. Allowed: {sorted(WIKILINK_RELATIONS)}"
                    ),
                })
    return issues


def check_memory_types() -> list[dict]:
    """Validate that every article's ``type:`` frontmatter is in MEMORY_TYPES.

    The type taxonomy (fact / event / discovery / preference / advice /
    decision) is a first-class filter in the knowledge MCP server's
    ``search_knowledge`` tool. Unknown values break that filter and are
    treated as an error. Missing values get a "suggestion" so legacy
    articles keep working while Task 8's compile prompt update and a
    gradual migration backfill the field.
    """
    from compile_truth import parse_frontmatter
    from config import MEMORY_TYPES

    issues = []
    for article in list_wiki_articles():
        content = _read(article)
        rel = article.relative_to(KNOWLEDGE_DIR)
        fm = parse_frontmatter(content)
        t = fm.get("type")

        if t is None:
            issues.append({
                "severity": "suggestion",
                "check": "missing_memory_type",
                "file": str(rel),
                "detail": (
                    f"No type: field. Add one of {sorted(MEMORY_TYPES)} so "
                    f"search_knowledge type_filter queries can find this article."
                ),
            })
            continue

        if t not in MEMORY_TYPES:
            issues.append({
                "severity": "error",
                "check": "invalid_memory_type",
                "file": str(rel),
                "detail": f"type: {t!r} is not one of {sorted(MEMORY_TYPES)}",
            })

    return issues


def check_near_duplicates() -> list[dict]:
    """Flag article pairs whose Observed text is near-identical.

    Zero-cost (local embeddings already in Chroma, pure numpy sweep). The
    compiler prompt has always *asked* the LLM not to create near-duplicates;
    this is the first check that verifies it actually didn't. Never auto-fixes:
    merging two articles decides which facts survive, and getting that wrong
    destroys knowledge silently.
    """
    try:
        import dedup
    except ImportError as exc:  # numpy missing, etc. — a lint check must not crash
        return [{
            "check": "near_duplicate",
            "file": "-",
            "severity": "warning",
            "detail": f"near-duplicate check unavailable: {exc}",
        }]

    try:
        pairs = dedup.find_near_duplicates()
    except Exception as exc:
        return [{
            "check": "near_duplicate",
            "file": "-",
            "severity": "warning",
            "detail": f"near-duplicate scan failed: {exc}",
        }]

    return [
        {
            "check": "near_duplicate",
            "file": f"{p.slug_a}.md",
            # Effectively-identical text is a defect, not a style nit: two slugs
            # hold the same fact and they will drift apart on the next edit.
            "severity": "error" if p.identical else "warning",
            "detail": (
                f"{'identical to' if p.identical else 'near-duplicate of'} "
                f"{p.slug_b} (cosine {p.similarity:.3f}) — merge them, or "
                "differentiate the two articles"
            ),
        }
        for p in pairs
    ]


def check_stale_vectors() -> list[dict]:
    """Flag vectors whose article file no longer exists.

    Deleting or renaming an article leaves its embedding behind. search_knowledge
    then returns a slug that get_article cannot open — a guaranteed dead end for
    whoever retrieves it.
    """
    try:
        import dedup
        stale = dedup.find_stale_vectors()
    except Exception as exc:
        return [{
            "check": "stale_vector",
            "file": "-",
            "severity": "warning",
            "detail": f"stale-vector scan failed: {exc}",
        }]

    return [
        {
            "check": "stale_vector",
            "file": f"{slug}.md",
            "severity": "warning",
            "detail": (
                "indexed in Chroma but no file on disk — search can return it and "
                "get_article will fail. Fix: scripts/dedup.py --prune-stale"
            ),
        }
        for slug in stale
    ]


def check_low_priority_articles() -> list[dict]:
    """Check for articles that score below the inclusion threshold.

    These are articles that won't make it into compiled-truth.md under the
    default budget. Flags articles that are both old (>90 days) and never
    accessed, as candidates for consolidation or archiving.
    """
    from compile_truth import (
        build_inbound_link_map,
        parse_frontmatter,
        score_recency,
        score_linkedness,
        score_access,
        compute_score,
    )
    from datetime import date

    today = date.today()
    state = load_state()
    access_counts = state.get("access_counts", {})
    inbound_map = build_inbound_link_map()

    issues = []
    for article in list_wiki_articles():
        content = _read(article)
        rel = article.relative_to(KNOWLEDGE_DIR)
        slug = str(rel).replace(".md", "").replace("\\", "/")

        fm = parse_frontmatter(content)
        if fm.get("pinned"):
            continue  # pinned articles are always included

        updated = fm.get("updated") or fm.get("created")
        acc_count = access_counts.get(slug, 0)

        # Check age
        days_old = 0
        if updated:
            try:
                days_old = (today - date.fromisoformat(updated)).days
            except ValueError:
                pass

        if days_old > 90 and acc_count == 0:
            inbound = inbound_map.get(slug, 0)
            score = compute_score(
                score_recency(updated, today),
                score_linkedness(inbound),
                score_access(acc_count),
            )
            issues.append({
                "severity": "suggestion",
                "check": "low_priority_article",
                "file": str(rel),
                "detail": (
                    f"Low priority: {days_old} days old, never accessed, "
                    f"{inbound} inbound links, score={score:.3f} — "
                    f"candidate for consolidation or archiving"
                ),
            })

    return issues


def check_orphan_source_files() -> list[dict]:
    """Check for source files declared in sources.yaml that haven't been ingested."""
    from utils import load_sources_config, resolve_source_files

    state = load_state()
    ingested_sources = state.get("ingested_sources", {})
    issues = []

    for group in load_sources_config():
        for fpath in resolve_source_files(group):
            key = f"{group.id}/{fpath.name}"
            if key not in ingested_sources:
                issues.append({
                    "severity": "warning",
                    "check": "orphan_source_file",
                    "file": f"sources/{key}",
                    "detail": f"Uningested source: {fpath.name} (group: {group.id})",
                })

    return issues


# Room for the articles under quarantine in the contradiction prompt.
QUARANTINE_REVIEW_CHARS = 150_000


def _article_path(slug: str) -> Path | None:
    """Path of ``slug`` inside the wiki, or None when it is not an article slug."""
    try:
        return resolve_article_path(slug, KNOWLEDGE_DIR)
    except ValueError:
        return None


def _quarantined_for_review(quarantined: set[str]) -> tuple[str, set[str]]:
    """The text of the quarantined articles, and the slugs it covers.

    compiled-truth.md leaves these articles out. Without their text the model
    cannot flag them again, so every second run would release a contradiction
    that nobody has resolved.
    """
    parts: list[str] = []
    shown: set[str] = set()
    room = QUARANTINE_REVIEW_CHARS
    for slug in sorted(quarantined):
        path = _article_path(slug)
        # Deleted articles and malformed slugs count as covered: their flag goes.
        text = _read(path) if path is not None and path.exists() else ""
        if len(text) > room:
            continue
        shown.add(slug)
        if text:
            parts.append(f"## {slug}\n\n{text}")
            room -= len(text)
    if not parts:
        return "", shown
    return (
        "\n\n## Articles flagged by an earlier review\n\n"
        "Report these again only if the conflict is still there.\n\n"
        + "\n\n---\n\n".join(parts)
    ), shown


async def check_contradictions() -> list[dict]:
    """Use LLM to detect contradictions across articles."""
    from claude_agent_sdk import (
        AssistantMessage,
        ClaudeAgentOptions,
        TextBlock,
        query,
    )

    from compile_truth import COMPILED_TRUTH_FILE

    if COMPILED_TRUTH_FILE.exists():
        wiki_content = COMPILED_TRUTH_FILE.read_text(encoding="utf-8")
    else:
        wiki_content = "(No compiled truth found. Please run compile_truth.py first)"
    quarantined = load_contradictions()
    flagged_text, reviewed = _quarantined_for_review(quarantined)
    wiki_content += flagged_text

    prompt = f"""Review this knowledge base for contradictions, inconsistencies, or
conflicting claims across articles.

## Knowledge Base

{wiki_content}

## Instructions

Look for:
- Direct contradictions (article A says X, article B says not-X)
- Inconsistent recommendations (different articles recommend conflicting approaches)
- Outdated information that conflicts with newer entries

For each issue found, output EXACTLY one line in this format, using the
article's full path including folder prefix (concepts/, connections/, or qa/),
without the .md extension. Examples of valid slugs: [concepts/auth-middleware],
[qa/pricing-faq], [connections/auth-and-webhooks].

CONTRADICTION: [slug1] vs [slug2] - description of the conflict
INCONSISTENCY: [slug] - description of the inconsistency

If no issues found, output exactly: NO_ISSUES

Do NOT output anything else - no preamble, no explanation, just the formatted lines.
Always include the folder prefix in slugs. Bare filenames without a prefix will be ignored."""

    response = ""
    os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        async for message in query(
            prompt=prompt,
            options=ClaudeAgentOptions(
                cwd=str(ROOT_DIR),
                allowed_tools=[],
                max_turns=2,
            ),
        ):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        response += block.text
    except Exception as e:
        return [{"severity": "error", "check": "contradiction", "file": "(system)", "detail": f"LLM check failed: {e}"}]
    if not response.strip():
        # No verdict is not a clean verdict: keep the quarantine as it is.
        return [{"severity": "error", "check": "contradiction", "file": "(system)", "detail": "LLM check returned no answer"}]

    issues = []
    flagged_slugs: set[str] = set()
    unplaced = False  # a finding that names no article we know
    for line in response.strip().split("\n"):
        line = line.strip()
        if line.startswith("CONTRADICTION:") or line.startswith("INCONSISTENCY:"):
            issues.append({
                "severity": "warning",
                "check": "contradiction",
                "file": "(cross-article)",
                "detail": line,
            })
            # Extract [file1] and [file2] slugs from the line so we can quarantine them
            named = {
                slug
                for match in re.findall(r"\[([^\]]+)\]", line)
                for slug in (match.replace(".md", "").lstrip("/"),)
                if slug.startswith(VALID_SLUG_PREFIXES) and _article_path(slug) is not None
            }
            flagged_slugs |= named
            unplaced = unplaced or not named
    if not issues and response.strip().splitlines()[0].strip(" `*.") != "NO_ISSUES":
        # A refusal or an answer in another format says nothing about the articles.
        return [{"severity": "error", "check": "contradiction", "file": "(system)",
                 "detail": f"LLM check gave no usable verdict: {response.strip()[:200]}"}]

    # This run's verdict replaces the flags of every article it could read, so a
    # flag clears by itself once the contradiction is fixed. An article that did
    # not fit into the prompt keeps its flag, and so do all of them when a
    # finding cannot be matched to an article: it may be about any one of them.
    save_contradictions(flagged_slugs | (quarantined if unplaced else quarantined - reviewed))

    return issues


def generate_report(all_issues: list[dict]) -> str:
    """Generate a markdown lint report."""
    errors = [i for i in all_issues if i["severity"] == "error"]
    warnings = [i for i in all_issues if i["severity"] == "warning"]
    suggestions = [i for i in all_issues if i["severity"] == "suggestion"]

    lines = [
        f"# Lint Report - {today_iso()}",
        "",
        f"**Total issues:** {len(all_issues)}",
        f"- Errors: {len(errors)}",
        f"- Warnings: {len(warnings)}",
        f"- Suggestions: {len(suggestions)}",
        "",
    ]

    for severity, issues, marker in [
        ("Errors", errors, "x"),
        ("Warnings", warnings, "!"),
        ("Suggestions", suggestions, "?"),
    ]:
        if issues:
            lines.append(f"## {severity}")
            lines.append("")
            for issue in issues:
                fixable = " (auto-fixable)" if issue.get("auto_fixable") else ""
                lines.append(f"- **[{marker}]** `{issue['file']}` - {issue['detail']}{fixable}")
            lines.append("")

    if not all_issues:
        lines.append("All checks passed. Knowledge base is healthy.")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Lint the knowledge base")
    parser.add_argument(
        "--structural-only",
        action="store_true",
        help="Skip LLM-based checks (contradictions) - faster and free",
    )
    parser.add_argument(
        "--resolve",
        action="store_true",
        help="Clear the contradiction quarantine (after human review)",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help=(
            "Run self-healing fixers for auto-fixable issues "
            "(missing_backlink, broken_link, stale_article, "
            "broken_source_anchor, missing_memory_type). "
            "Each fix is logged to knowledge/log.md."
        ),
    )
    parser.add_argument(
        "--fix-only",
        nargs="+",
        metavar="CHECK",
        help=(
            "Restrict --fix to specific check names. Useful for "
            "canarying one category at a time on large knowledge "
            "bases. Example: --fix --fix-only stale_article "
            "missing_backlink"
        ),
    )
    args = parser.parse_args()

    if args.resolve:
        save_contradictions(set())
        print("Contradiction quarantine cleared.")
        return 0

    print("Running knowledge base lint checks...")
    all_issues: list[dict] = []

    # Structural checks (free, instant)
    checks = [
        ("Broken links", check_broken_links),
        ("Orphan pages", check_orphan_pages),
        ("Orphan sources (daily)", check_orphan_sources),
        ("Orphan sources (files)", check_orphan_source_files),
        ("Stale articles", check_stale_articles),
        ("Missing backlinks", check_missing_backlinks),
        ("Sparse articles", check_sparse_articles),
        ("Low priority articles", check_low_priority_articles),
        ("Source anchors", check_source_anchors),
        ("Memory types", check_memory_types),
        ("Wikilink relations", check_wikilink_relations),
        ("Near-duplicate articles", check_near_duplicates),
        ("Stale vectors", check_stale_vectors),
    ]

    for name, check_fn in checks:
        print(f"  Checking: {name}...")
        issues = check_fn()
        all_issues.extend(issues)
        print(f"    Found {len(issues)} issue(s)")

    # LLM check (costs money)
    if not args.structural_only:
        print("  Checking: Contradictions (LLM)...")
        issues = asyncio.run(check_contradictions())
        all_issues.extend(issues)
        print(f"    Found {len(issues)} issue(s)")
    else:
        print("  Skipping: Contradictions (--structural-only)")

    # Run self-healing fixers before reporting so the report reflects
    # the post-fix state — users running ``lint --fix`` want to see
    # only the issues that still need human attention.
    if args.fix:
        from kb_writer import knowledge_writer_lock
        from lint_fixes import FIX_REGISTRY, apply_fixes

        only_checks: set[str] | None = None
        if args.fix_only:
            only_checks = set(args.fix_only)
            unknown = only_checks - set(FIX_REGISTRY.keys())
            if unknown:
                print(
                    f"Error: unknown --fix-only check(s): {sorted(unknown)}. "
                    f"Valid checks: {sorted(FIX_REGISTRY.keys())}"
                )
                return 2
            print(f"  Fix scope (--fix-only): {sorted(only_checks)}")
        elif "fix_only" in vars(args) and args.fix_only is None:
            pass  # --fix without --fix-only: run every fixer

        with knowledge_writer_lock():
            fixed, attempted = apply_fixes(all_issues, only_checks=only_checks)
        print(f"\nAuto-fix: {fixed}/{attempted} fixable issues resolved")
        if fixed:
            print("  Re-running checks to reflect post-fix state...")
            all_issues = []
            for name, check_fn in checks:
                all_issues.extend(check_fn())
    elif args.fix_only:
        print("Error: --fix-only requires --fix")
        return 2

    # Generate and save report
    report = generate_report(all_issues)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"lint-{today_iso()}.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\nReport saved to: {report_path}")

    # Update state
    update_state(lambda state: state.__setitem__("last_lint", now_iso()))

    # Summary
    errors = sum(1 for i in all_issues if i["severity"] == "error")
    warnings = sum(1 for i in all_issues if i["severity"] == "warning")
    suggestions = sum(1 for i in all_issues if i["severity"] == "suggestion")
    print(f"\nResults: {errors} errors, {warnings} warnings, {suggestions} suggestions")

    if errors > 0:
        print("\nErrors found - knowledge base needs attention!")
        return 1
    return 0


if __name__ == "__main__":
    exit(main())
