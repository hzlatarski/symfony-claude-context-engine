"""Leiden community detection over the unified knowledge graph.

Runs `leidenalg.find_partition` with `ModularityVertexPartition` on the
undirected projection of the unified graph (edge directions are
informational — communities are about connectivity, not flow).
Communities below `min_size` are dropped. Each surviving community gets
a deterministic label assembled from its highest-degree node labels.

Public surface:

    detect(graph, *, seed=42, min_size=2) -> list[dict]
    label_for(node_labels) -> str
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

# Bump whenever ``detect`` changes what it treats as "the graph" or how it
# partitions it. Mixed into the cache signature — see signature().
# 2: parallel edges are deduplicated (v1 fed Leiden the raw multigraph).
# 3: labels name the best-connected members (v2 took the shortest names).
PARTITION_VERSION = 3


def detect(graph: dict, *, seed: int = 42, min_size: int = 2) -> list[dict]:
    """Return one record per community in the unified graph.

    Each record:
        ``{community_id: int, members: list[str], hub_node: str,
           size: int, label: str}``

    Communities are sorted by size (descending), then by ``hub_node`` id
    for ties — making the output deterministic across runs given the
    same seed.

    Args:
        graph: ``{nodes, edges}`` from ``unified_graph.build``.
        seed: Leiden's RNG seed. Same seed + same graph = same partition.
        min_size: Drop communities smaller than this. ``2`` is the
            default because singletons are noise.
    """
    import igraph as ig
    import leidenalg as la

    node_ids = list(graph["nodes"].keys())
    if not node_ids:
        return []

    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    # Deduplicate parallel edges as well as self-loops. This is the
    # "undirected projection" the docstring promises, and it matters twice
    # over. Modularity counts every parallel copy, so an article that happens
    # to name the same target in three sections would pull those two clusters
    # together three times as hard as one that names it once — an artefact of
    # prose, not a stronger semantic tie. And ``salience`` measures degree and
    # betweenness on the simplified graph: leaving duplicates in here made the
    # two disagree about what the graph *is*, so a duplicated wikilink could
    # silently merge two communities and delete a genuine bridge from the
    # report while every degree in that report stayed the same.
    seen: set[tuple[int, int]] = set()
    for e in graph["edges"]:
        src = id_to_idx.get(e["from"])
        dst = id_to_idx.get(e["to"])
        if src is None or dst is None or src == dst:
            continue
        seen.add((src, dst) if src < dst else (dst, src))
    ig_edges = sorted(seen)

    g = ig.Graph(n=len(node_ids), edges=ig_edges, directed=False)
    partition = la.find_partition(
        g,
        la.ModularityVertexPartition,
        seed=seed,
    )

    degrees = g.degree()
    results: list[dict] = []
    for member_indices in partition:
        if len(member_indices) < min_size:
            continue
        members = [node_ids[i] for i in member_indices]
        central = sorted(member_indices, key=lambda i: (-degrees[i], node_ids[i]))
        hub_node = node_ids[central[0]]
        member_labels = [graph["nodes"][node_ids[i]].get("label", node_ids[i]) for i in central]
        results.append({
            "members": members,
            "hub_node": hub_node,
            "size": len(members),
            "label": label_for(member_labels),
        })

    # community_id is assigned post-sort so it reflects rank (largest = 0).
    results.sort(key=lambda c: (-c["size"], c["hub_node"]))
    for idx, c in enumerate(results):
        c["community_id"] = idx
    return results


def label_for(node_labels: list[str]) -> str:
    """Name a community after its first three distinct labels, best-connected first.

    Never returns empty — falls back to ``"unlabeled"`` if all labels are empty.
    """
    distinct = list(dict.fromkeys(label for label in node_labels if label))
    return " / ".join(distinct[:3]) or "unlabeled"


def signature(graph: dict, *, seed: int) -> str:
    """Stable hash over the graph's node IDs and edge endpoints.

    Edge kinds/relations/confidences don't affect Leiden output so we
    exclude them from the signature — the cache survives metadata-only
    edits, e.g. a wikilink relation tweak.

    Public because ``salience`` caches against the same graph shape and
    must not fork a second, drifting definition of "same graph".

    ``PARTITION_VERSION`` is mixed in so that a change to what ``detect``
    considers "the graph" invalidates caches written by the old rule. The
    graph hash alone cannot do that: dropping parallel edges changed the
    partition without changing a single node or edge endpoint, so every
    existing cache file would have kept serving the old assignment forever.
    """
    h = hashlib.sha1()
    h.update(f"partition={PARTITION_VERSION}\n".encode())
    h.update(f"seed={seed}\n".encode())
    for nid in sorted(graph["nodes"]):
        h.update(f"n:{nid}\n".encode())
    edge_keys = sorted(
        (e["from"], e["to"]) for e in graph["edges"]
    )
    for a, b in edge_keys:
        h.update(f"e:{a}->{b}\n".encode())
    return h.hexdigest()


def load_or_compute(graph: dict, *, cache_path: Path, seed: int = 42, min_size: int = 2) -> list[dict]:
    """Return the communities of ``graph`` with at least ``min_size`` members.

    ``cache_path`` holds the full partition (size 2 and up), so callers with
    different sizes share one file. A missing, damaged or outdated cache is
    recomputed.

    Cache file shape:
        ``{"signature": "<sha1>", "seed": 42, "communities": [<records>]}``
    """
    if min_size < 2:
        return detect(graph, seed=seed, min_size=min_size)
    cache_path = Path(cache_path)
    sig = signature(graph, seed=seed)
    communities = _load(cache_path, sig)
    if communities is None:
        communities = detect(graph, seed=seed)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"signature": sig, "seed": seed, "communities": communities}),
            encoding="utf-8",
        )
    return [c for c in communities if c["size"] >= min_size]


def _load(cache_path: Path, sig: str) -> list[dict] | None:
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        # Files of older versions hold one min_size only.
        if data["signature"] != sig or "min_size" in data:
            return None
        return [c for c in data["communities"] if c["size"] >= 2]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
