"""Unified knowledge graph: articles + call graph + src-anchor citations.

Fuses three data sources into a single ``{nodes, edges}`` dict:

* Articles in ``knowledge/concepts/``, ``knowledge/connections/``,
  ``knowledge/qa/`` become ``article:<rel-path-no-ext>`` nodes.
* Symbols and classes from ``parsers.call_graph.parse(...)`` become
  ``symbol:<FQCN>::<method>`` and ``class:<FQCN>`` nodes (the
  call_graph already uses these IDs in its ``symbols`` map).
* File-path tokens like ``src/Foo/Bar.php`` referenced via
  ``[src:src/Foo/Bar.php]`` anchors become ``file:<rel-path>`` nodes.

Edges:

* ``article -> article`` via ``[[wikilink]]`` extraction (kind=``wikilink``,
  optional ``relation`` field carrying the ``{relation}`` annotation).
* ``article -> file`` via ``[src:]`` anchor extraction (kind=``cites``).
* ``article -> symbol`` is NOT emitted directly — the path lookup goes
  through the ``file`` node (article cites file, file owns class, class
  defines symbol). Keeps the graph shape narrow.
* ``symbol -> symbol`` copied verbatim from the call graph (kind=``call``
  or ``render`` per the call_graph's existing kind tags).
* ``file -> class -> symbol`` materialized from the call graph's
  ``classes`` map so file-level traversal works.

Node ID prefixes are non-overlapping (``article:``, ``file:``, ``class:``,
``symbol:``, ``template:``, ``note:``, ``entity:``) so a single ID space is
unambiguous.

Entity nodes (``entity:<type>/<value>``) are lifted from article PROSE by
``entities.extract`` (hosts, commands, roles, env vars, URLs, paths, services)
and joined to the articles that name them via ``mentions`` edges — the same
build-time-only pattern as ``note:`` rationale nodes, so no article file is
ever written. A prose ``path``/``service`` that matches an existing
``file:``/``class:`` node folds into it instead of minting a parallel node.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple
import re

# These resolve under two import regimes depending on how the entrypoint set
# up sys.path.
try:
    from scripts import coaccess, entities
    from scripts.parsers import FileMemo, call_graph as call_graph_parser, code_root, route_map, scan_files
except ImportError:  # pragma: no cover - exercised only via CLI entrypoint
    import coaccess
    import entities
    from parsers import FileMemo, call_graph as call_graph_parser, code_root, route_map, scan_files

_TYPED_WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\](?:\{([a-z0-9_]+)\})?")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_SRC_ANCHOR_RE = re.compile(r"\[src:([^\]]+)\]")


def _resolve_entity_target(
    canonical_id: str, entity_type: str, nodes: dict, class_by_shortname: dict
) -> str | None:
    """Map a prose entity to an EXISTING code node when one is unambiguous.

    A ``path`` entity folds into the ``file:`` node of the same repo path; a
    ``service`` entity folds into a ``class:`` node when exactly one class
    carries that short name. Every other type (host/command/role/envvar/url),
    and any path/service with no match (or an ambiguous service short-name),
    returns ``None`` so the caller mints a standalone ``entity:`` node. This
    stops one real thing being split across a code node and a parallel entity.
    """
    _, _, value = canonical_id.partition("/")
    if entity_type == "path":
        file_id = f"file:{value}"
        return file_id if file_id in nodes else None
    if entity_type == "service":
        candidates = class_by_shortname.get(value, [])
        return candidates[0] if len(candidates) == 1 else None
    return None


ARTICLE_DIRS = ("concepts", "connections", "qa")


class _Article(NamedTuple):
    """What one article contributes to the graph."""

    meta: dict
    links: list[tuple[str, str | None]]
    sources: list[str]
    entities: list


def _read_article(source: bytes, _rel: str) -> _Article:
    content = source.decode("utf-8", errors="replace").replace("\r\n", "\n")
    prose = _HTML_COMMENT_RE.sub("", content)
    return _Article(
        meta=_parse_article_frontmatter(content),
        links=[(m.group(1), m.group(2)) for m in _TYPED_WIKILINK_RE.finditer(prose)],
        sources=list(dict.fromkeys(_SRC_ANCHOR_RE.findall(prose))),
        entities=entities.extract(prose),
    )


_article_memos: dict[str, FileMemo[_Article]] = {name: FileMemo() for name in ARTICLE_DIRS}


def build(call_graph: dict, knowledge_root: Path) -> dict:
    """Return ``{nodes, edges}`` for the unified graph.

    Args:
        call_graph: Output of ``parsers.call_graph.parse(project_root)``.
            Expected keys: ``symbols`` (dict), ``edges`` (list),
            ``classes`` (dict).
        knowledge_root: Directory containing ``concepts/``, ``connections/``,
            and ``qa/`` subdirectories of article markdown files.
            Missing subdirs are treated as empty.

    Returns:
        ``{"nodes": {id: {label, kind, ...}}, "edges": [{from, to, kind, ...}]}``
    """
    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    articles: dict[str, _Article] = {}

    def _emit_rationale(owner_id: str, file_path: str, notes: list[dict]) -> None:
        """Materialize ``note:`` leaf nodes for one symbol/class's rationale.

        Each note is a degree-1 leaf keyed by ``note:<file>:<line>:<tag>`` so
        it clusters into its owner's Leiden community without adding hub
        noise. The ``annotates`` edge points owner → note. Notes with no owning
        file are skipped (no ``note::N`` orphans), and a repeated id (two
        identically-tagged comments on one line) is emitted once — no dangling
        duplicate edge.
        """
        if not file_path:
            return
        for n in notes or []:
            line = n.get("line", 0)
            tag = n.get("tag", "NOTE")
            note_id = f"note:{file_path}:{line}:{tag}"
            if note_id in nodes:
                continue
            text = (n.get("text") or "").strip()
            label = f"[{tag}] {text[:60]}" if text else f"[{tag}]"
            nodes[note_id] = {
                "kind": "rationale",
                "label": label,
                "tag": tag,
                "text": text,
                "line": line,
                "file": file_path,
            }
            edges.append({"from": owner_id, "to": note_id, "kind": "annotates"})

    # Pass 0: materialize call-graph nodes + structural edges.
    for class_fqcn, class_info in call_graph.get("classes", {}).items():
        class_id = f"class:{class_fqcn}"
        file_path = class_info.get("file", "")
        nodes[class_id] = {"kind": "class", "label": class_fqcn.rsplit("\\", 1)[-1]}
        if file_path:
            file_id = f"file:{file_path}"
            if file_id not in nodes:
                nodes[file_id] = {"kind": "file", "label": file_path}
            edges.append({"from": file_id, "to": class_id, "kind": "contains"})
        _emit_rationale(class_id, file_path, class_info.get("rationale", []))

    for symbol_id_raw, sym_info in call_graph.get("symbols", {}).items():
        symbol_id = f"symbol:{symbol_id_raw}"
        nodes[symbol_id] = {
            "kind": "symbol",
            "label": symbol_id_raw.rsplit("::", 1)[-1] if "::" in symbol_id_raw else symbol_id_raw,
        }
        class_id = f"class:{symbol_id_raw.rpartition('::')[0]}"
        if class_id in nodes:
            edges.append({"from": class_id, "to": symbol_id, "kind": "defines"})
        _emit_rationale(symbol_id, sym_info.get("file", ""), sym_info.get("rationale", []))

    for edge in call_graph.get("edges", []):
        dst = edge["to"]
        # Unresolved JS fetch() placeholders ("fetch:POST /api/x") point at an
        # endpoint with no matching route. resolve_fetch_edges() rewrites the
        # resolvable ones to real PHP symbols upstream; whatever still carries
        # the fetch: prefix here is dead — skip it rather than mint a malformed
        # "symbol:fetch:POST /api/x" node.
        if dst.startswith("fetch:"):
            continue
        src = f"symbol:{edge['from']}"
        if dst.startswith("template:"):
            dst_id = dst  # already prefixed
            if dst_id not in nodes:
                nodes[dst_id] = {"kind": "template", "label": dst.split(":", 1)[1]}
        else:
            dst_id = f"symbol:{dst}"
            if dst_id not in nodes:
                # Vendor / unresolved — emit a stub so the edge has a target.
                nodes[dst_id] = {"kind": "symbol", "label": dst.rsplit("::", 1)[-1], "missing": True}
        new_edge = {"from": src, "to": dst_id, "kind": edge.get("kind", "call")}
        if "confidence" in edge:
            new_edge["confidence"] = edge["confidence"]
        if "evidence" in edge:
            new_edge["evidence"] = edge["evidence"]
        edges.append(new_edge)

    for subdir, memo in _article_memos.items():
        root = knowledge_root / subdir
        for name, article in memo.read(root, scan_files(root, ".md", recursive=False), _read_article):
            stem = name.removesuffix(".md")
            node_id = f"article:{subdir}/{stem}"
            nodes[node_id] = {
                "kind": "article",
                "label": article.meta.get("title") or stem,
                "type": article.meta.get("type", "unknown"),
                "confidence": article.meta.get("confidence"),
            }
            articles[node_id] = article

    # Short-name → class node id(s), for folding ``service`` entities into
    # existing code nodes. Built once, after Pass 0 has minted class nodes.
    class_by_shortname: dict[str, list[str]] = {}
    for nid, ndata in nodes.items():
        if ndata.get("kind") == "class":
            class_by_shortname.setdefault(ndata["label"], []).append(nid)

    # Pass 2: emit edges that reference other nodes.
    for src_id, article in articles.items():
        for target, relation in article.links:
            target_id = f"article:{target}"
            if target_id not in nodes:
                continue
            edge: dict = {"from": src_id, "to": target_id, "kind": "wikilink"}
            if relation is not None:
                edge["relation"] = relation
            edges.append(edge)

        cited_files: set[str] = set()
        for anchor in article.sources:
            file_id = f"file:{anchor}"
            if file_id not in nodes:
                nodes[file_id] = {"kind": "file", "label": anchor}
            edges.append({"from": src_id, "to": file_id, "kind": "cites"})
            cited_files.add(file_id)

        # Entity mentions (Slice 2): recurring named things in prose. Fold into
        # an existing code node when unambiguous, else mint an ``entity:`` node.
        for ent in article.entities:
            target_id = _resolve_entity_target(
                ent.canonical_id, ent.type, nodes, class_by_shortname
            )
            if target_id is None:
                target_id = ent.canonical_id
                if target_id not in nodes:
                    nodes[target_id] = {
                        "kind": "entity",
                        "entity_type": ent.type,
                        "label": ent.surface,
                    }
            elif target_id in cited_files:
                # A prose path the article already cites via [src:] — the cites
                # edge already represents it; skip the redundant mention.
                continue
            edges.append({"from": src_id, "to": target_id, "kind": "mentions"})

    # Pass 3: usage-based co-access edges (coaccess.py). A pair's weight rises
    # each time the two articles are retrieved together in a useful answer and
    # decays with age; only pairs still above the weight floor are emitted, and
    # only when BOTH endpoints are live article nodes (a pair referencing a
    # deleted article is silently dropped). The store path is derived from
    # ``knowledge_root`` — not the global default — so a test with a tmp
    # knowledge tree sees an empty store and this stays deterministic. An
    # absent/empty store yields no edges, so Pass 3 is a no-op until retrievals
    # begin recording co-access.
    for ce in coaccess.load_edges(path=knowledge_root / "coaccess.json"):
        from_id = f"article:{ce['from']}"
        to_id = f"article:{ce['to']}"
        if from_id in nodes and to_id in nodes:
            edges.append({
                "from": from_id,
                "to": to_id,
                "kind": "co_access",
                "weight": ce["weight"],
            })

    return {"nodes": nodes, "edges": edges}


def build_for_project(project_root: Path, knowledge_root: Path) -> dict:
    """Parse the call graph + route map, resolve JS ``fetch()`` edges, then fuse.

    Single source of truth for callers that lack a warm ``ParseCache`` —
    ``compile_truth`` and ``kb_health``. Without this, each consumer would
    call ``call_graph.parse()`` independently and *skip* fetch resolution,
    so their graphs would silently disagree with the MCP server's (which
    resolves fetch edges via ``ParseCache.get_call_graph``).
    """
    root = code_root(project_root)
    cg = call_graph_parser.parse(root)
    call_graph_parser.resolve_fetch_edges(cg, route_map.parse(root))
    return build(call_graph=cg, knowledge_root=knowledge_root)


def _parse_article_frontmatter(content: str) -> dict:
    """Minimal YAML frontmatter parser — reuses compile_truth's conventions."""
    if not content.startswith("---"):
        return {}
    end = content.find("---", 3)
    if end == -1:
        return {}
    result: dict = {}
    for line in content[3:end].split("\n"):
        line = line.strip()
        if ":" not in line or line.startswith("-") or line.startswith("#"):
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key == "title":
            result["title"] = value
        elif key == "type":
            result["type"] = value
        elif key == "confidence":
            try:
                result["confidence"] = float(value)
            except ValueError:
                pass
    return result
