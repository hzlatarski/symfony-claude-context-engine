"""ChromaDB wrapper for the source-code index collection.

Collection: codebase
  Indexed: src/**/*.php, assets/controllers/**/*.js,
           templates/**/*.twig, config/**/*.yaml
  Chunked: 150-line windows, 30-line overlap
  Metadata: rel_path, file_type, start_line, end_line,
            symbols (comma-joined PHP class/method names)
  chunk_id: "{rel_path}::{chunk_index}"

Shares vector_store's process-wide client (chroma_client). Writes go through
chroma_client.write_session, which reloads the index from disk under the
write lock so no process saves a stale copy over another's vectors.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import chroma_client
import embedder
from config import CHROMA_COLLECTION_CODEBASE

_lock = chroma_client.lock
CHROMA_UPSERT_BATCH_SIZE = 256
# On the path of a new chunk until all chunks of its file are written.
_PENDING_SUFFIX = "::pending-replacement"


def _get_client():
    return chroma_client.get_client()


def _codebase_collection():
    return _get_client().get_or_create_collection(
        name=CHROMA_COLLECTION_CODEBASE,
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedder.SharedMiniLM(),
    )


def upsert_chunk(
    chunk_id: str,
    rel_path: str,
    text: str,
    metadata: dict[str, Any],
) -> None:
    """Insert or update one code chunk. Skips empty text silently."""
    if not text.strip():
        return
    flat: dict[str, Any] = {
        k: v for k, v in metadata.items()
        if isinstance(v, (str, int, float, bool)) or v is None
    }
    flat["rel_path"] = rel_path
    with chroma_client.write_session(CHROMA_COLLECTION_CODEBASE):
        _codebase_collection().upsert(ids=[chunk_id], documents=[text], metadatas=[flat])


def delete_chunks_for_file(rel_path: str) -> None:
    """Remove all chunks for a file before re-chunking it."""
    with chroma_client.write_session(CHROMA_COLLECTION_CODEBASE):
        _codebase_collection().delete(where={"rel_path": {"$eq": rel_path}})


def _upsert_prepared_chunks(
    prepared: list[tuple[str, str, dict[str, Any]]],
    vectors: dict[str, Any],
) -> None:
    """Write chunks. A text with a vector in ``vectors`` is not embedded again."""
    collection = _codebase_collection()
    moved = [item for item in prepared if item[1] in vectors]
    new = [item for item in prepared if item[1] not in vectors]
    for items, embedded in ((moved, True), (new, False)):
        for start in range(0, len(items), CHROMA_UPSERT_BATCH_SIZE):
            batch = items[start : start + CHROMA_UPSERT_BATCH_SIZE]
            collection.upsert(
                ids=[item[0] for item in batch],
                documents=[item[1] for item in batch],
                metadatas=[item[2] for item in batch],
                embeddings=[vectors[item[1]] for item in batch] if embedded else None,
            )


def replace_chunks_for_file(
    rel_path: str,
    chunks: list[dict[str, Any]],
) -> None:
    """Replace one file only after its complete new generation is staged.

    A chunk that did not change is not touched, and one that only moved (new
    line numbers) keeps its vector.
    """
    pending_path = f"{rel_path}{_PENDING_SUFFIX}"
    prepared: list[tuple[str, str, dict[str, Any]]] = []
    for chunk in chunks:
        text = chunk["text"]
        if not text.strip():
            continue
        metadata = {
            key: value
            for key, value in chunk["metadata"].items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
        digest_input = (
            chunk["chunk_id"]
            + "\0"
            + text
            + "\0"
            + json.dumps(metadata, sort_keys=True, separators=(",", ":"))
        )
        digest = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:16]
        metadata["rel_path"] = pending_path
        prepared.append(
            (f"{chunk['chunk_id']}::v{digest}", text, metadata)
        )

    with chroma_client.write_session(CHROMA_COLLECTION_CODEBASE):
        collection = _codebase_collection()
        # With what a run that died between the two writes below left behind.
        old = collection.get(
            where={"rel_path": {"$in": [rel_path, pending_path]}},
            include=["documents", "embeddings", "metadatas"],
        )
        live_ids = {
            id_ for id_, meta in zip(old["ids"], old["metadatas"]) if meta["rel_path"] == rel_path
        }
        fresh = [item for item in prepared if item[0] not in live_ids]
        fresh_ids = [item[0] for item in fresh]
        stale_ids = list(set(old["ids"]) - {item[0] for item in prepared})
        try:
            if fresh:
                _upsert_prepared_chunks(fresh, dict(zip(old["documents"], old["embeddings"])))
                collection.update(
                    ids=fresh_ids,
                    metadatas=[{**metadata, "rel_path": rel_path} for _, _, metadata in fresh],
                )
            if stale_ids:
                collection.delete(ids=stale_ids)
        except Exception:
            if fresh:
                collection.delete(ids=fresh_ids)
            raise


def search_codebase(
    query: str,
    limit: int = 5,
    file_type: str | None = None,
) -> list[dict[str, Any]]:
    """Semantic search over indexed source code chunks."""
    where = {"file_type": {"$eq": file_type}} if file_type is not None else None
    with _lock:
        result = _codebase_collection().query(
            query_texts=[query],
            n_results=limit,
            where=where,
        )
    # A chunk that is not in place yet: its file still has the old ones, or the
    # run that wrote it died and the next index run cleans up.
    return [
        hit for hit in _flatten_results(result) if not hit["rel_path"].endswith(_PENDING_SUFFIX)
    ]


def _flatten_results(result: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    ids = (result.get("ids") or [[]])[0]
    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]
    for id_, doc, meta, dist in zip(ids, docs, metas, dists):
        out.append({
            "id": id_,
            "rel_path": (meta or {}).get("rel_path", ""),
            "text": doc,
            "metadata": meta or {},
            "distance": dist,
        })
    return out


def stats() -> dict[str, int]:
    with _lock:
        return {"codebase_chunks": _codebase_collection().count()}


def type_stats() -> dict[str, int]:
    """Return chunk count per file_type (php/js/twig/yaml) for the browse view."""
    counts: dict[str, int] = {}
    for ft in ("php", "js", "twig", "yaml"):
        try:
            with _lock:
                result = _codebase_collection().get(
                    where={"file_type": {"$eq": ft}},
                    include=[],
                )
            counts[ft] = len(result["ids"])
        except Exception:
            counts[ft] = 0
    return counts
