"""BM25 keyword index over curated articles.

Complements the ChromaDB vector store with a literal-token index so
identifier-shaped queries (class names, function names, file paths, error
strings) return the right article instead of a fuzzy concept match.

Design notes
------------
- Mirrors vector_store's (slug, zone) granularity so zone_filter keeps
  working across both retrieval paths. Each article contributes up to two
  corpus entries, one per non-empty Truth zone.
- The index is an inverted index with precomputed Okapi weights, saved to
  ``.cache/`` as one ``.npz`` file. The prompt hook is a new process on every
  prompt; building the index from 1,600 articles cost it 1.4 s each time,
  loading the saved one costs well under 0.1 s.
- Freshness: every search compares a signature of the article files (name,
  mtime, size) and the quarantine file. It replaces the old ``state.json``
  mtime check, which rebuilt after every unrelated state write and missed
  articles edited by hand.
- Tokenizer splits camelCase, snake_case, kebab-case, and punctuation so
  ``HybridEmailValidationService`` matches both the full identifier and
  its component words. BM25's IDF already down-weights common tokens, so
  no stopword list is maintained — the corpus decides.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

# Imported eagerly, NOT on first search: FastMCP dispatches sync tools on a
# worker thread, and a first import from there can deadlock on Python's import
# lock against the main thread (seen as a >99s hang on the first search).
import numpy as np

_log = logging.getLogger(__name__)

# Okapi parameters; the values rank_bm25 used, so scores did not change when
# this module stopped depending on it.
_K1 = 1.5
_B = 0.75
_EPSILON = 0.25

# Bump when the saved layout, the tokenizer or the zone extraction changes.
_CACHE_VERSION = 1
_ARTICLE_DIRS = ("concepts", "connections", "qa")

_lock = threading.RLock()
_index: "TokenIndex | None" = None
_docs: list[dict[str, Any]] = []               # parallel to the corpus
_signature: str | None = None

# Split any camelCase / PascalCase boundary so "HybridEmailValidationService"
# becomes "Hybrid Email Validation Service" before the lowercasing pass.
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def tokenize(text: str) -> list[str]:
    """Normalize text into BM25 tokens.

    Splits camelCase boundaries, lowercases, and breaks on any non-
    alphanumeric separator (underscores, hyphens, slashes, punctuation).
    Single-character tokens are dropped — they never carry discriminative
    weight under BM25 IDF and only slow down the index.
    """
    if not text:
        return []
    return _TOKEN_RE.findall(_CAMEL_RE.sub(r"\1 \2", text).lower())


class TokenIndex:
    """BM25 over an arbitrary text corpus, using this project's tokenizer.

    Shared with the retrieval benchmark so it scores the *same* keyword
    ranking over a foreign corpus. A reimplementation in the harness would
    measure the harness, not us.

    Layout: for term ``t`` the postings are ``_doc_ids[_offsets[t]:_offsets[t+1]]``
    with the finished Okapi weight of each posting in ``_weights``, so a query
    only adds up the postings of its own terms.
    """

    __slots__ = ("_vocab", "_offsets", "_doc_ids", "_weights", "_size")

    def __init__(self, texts: list[str] | tuple[str, ...]) -> None:
        vocab: dict[str, int] = {}
        term_ids: list[int] = []
        freqs: list[int] = []
        terms_per_doc: list[int] = []
        doc_lengths: list[int] = []
        for text in texts:
            tokens = tokenize(text)
            counts = Counter(tokens)
            for term, count in counts.items():
                term_ids.append(vocab.setdefault(term, len(vocab)))
                freqs.append(count)
            terms_per_doc.append(len(counts))
            doc_lengths.append(len(tokens))

        self._size = len(doc_lengths)
        self._vocab = vocab
        terms = np.asarray(term_ids, dtype=np.int64)
        doc_ids = np.repeat(np.arange(self._size, dtype=np.int32), terms_per_doc)
        doc_freq = np.bincount(terms, minlength=len(vocab))
        self._offsets = np.concatenate(([0], np.cumsum(doc_freq))).astype(np.int64)
        if not vocab:  # empty corpus, or nothing but punctuation
            self._doc_ids = doc_ids
            self._weights = np.zeros(0)
            return

        idf = np.log(self._size - doc_freq + 0.5) - np.log(doc_freq + 0.5)
        # A term in most documents gets a negative IDF; Okapi floors it to a
        # fraction of the average instead.
        idf[idf < 0] = _EPSILON * idf.mean()

        lengths = np.asarray(doc_lengths, dtype=np.float64)
        norm = _K1 * (1 - _B + _B * lengths / lengths.mean())
        tf = np.asarray(freqs, dtype=np.float64)
        weights = idf[terms] * (tf * (_K1 + 1) / (tf + norm[doc_ids]))

        by_term = np.argsort(terms, kind="stable")
        self._doc_ids = doc_ids[by_term]
        self._weights = weights[by_term]

    def __len__(self) -> int:
        return self._size

    def rank(self, query: str) -> list[tuple[int, float]]:
        """``(corpus_index, score)`` pairs for ``query``, highest score first.

        A document is a hit when it holds at least one query token, NOT when
        its score is positive: the floored IDF of a very common term can still
        be negative, and "score > 0" would silently drop a genuine match.
        """
        scores = np.zeros(self._size)
        matched = np.zeros(self._size, dtype=bool)
        for term, count in Counter(tokenize(query)).items():
            term_id = self._vocab.get(term)
            if term_id is None:
                continue
            postings = slice(self._offsets[term_id], self._offsets[term_id + 1])
            doc_ids = self._doc_ids[postings]
            scores[doc_ids] += count * self._weights[postings]
            matched[doc_ids] = True
        hits = np.flatnonzero(matched)
        order = hits[np.argsort(-scores[hits], kind="stable")]
        return [(int(position), float(scores[position])) for position in order]

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {
            "vocab": _to_bytes(list(self._vocab)),
            "offsets": self._offsets,
            "doc_ids": self._doc_ids,
            "weights": self._weights,
            "size": np.asarray(self._size),
        }

    @classmethod
    def from_arrays(cls, arrays: Any) -> "TokenIndex":
        index = cls.__new__(cls)
        index._vocab = {term: i for i, term in enumerate(_from_bytes(arrays["vocab"]))}
        index._offsets = arrays["offsets"]
        index._doc_ids = arrays["doc_ids"]
        index._weights = arrays["weights"]
        index._size = int(arrays["size"])
        return index


def _to_bytes(value: Any) -> np.ndarray:
    """JSON as a byte array, so the cache file never needs pickle to load."""
    return np.frombuffer(json.dumps(value, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)


def _from_bytes(array: np.ndarray) -> Any:
    return json.loads(array.tobytes().decode("utf-8"))


def _corpus_signature() -> str:
    """Changes exactly when an article or the quarantine list changes.

    One directory listing per folder: about 5 ms for 1,600 articles, because
    ``scandir`` returns size and mtime with the names on Windows.
    """
    import config

    knowledge_dir = config.KNOWLEDGE_DIR
    digest = hashlib.sha256(f"{_CACHE_VERSION}\0{knowledge_dir}".encode("utf-8"))
    for subdir in _ARTICLE_DIRS:
        try:
            with os.scandir(knowledge_dir / subdir) as entries:
                rows = sorted(
                    (entry.name, stat.st_mtime_ns, stat.st_size)
                    for entry in entries
                    if entry.name.endswith(".md")
                    for stat in (entry.stat(),)
                )
        except FileNotFoundError:
            rows = []
        digest.update(f"\0{subdir}\0{rows}".encode("utf-8"))
    try:
        digest.update((knowledge_dir / "contradictions.json").read_bytes())
    except FileNotFoundError:
        pass
    return digest.hexdigest()


def _iter_article_zones() -> tuple[list[dict[str, Any]], bool]:
    """One corpus record per non-empty (slug, zone) pair, and whether that is all.

    False when an article could not be opened just now: the caller must not keep
    an index without it, because nothing would trigger a rebuild later.

    ``index_text`` is what gets indexed: the zone with the title folded in.
    ``text`` is the excerpt shown to callers, without the title. Indexing
    ``text`` would silently drop every title term from search.

    Imports live inside the function so the module stays cheap to import
    under pytest (no compile_truth pull-in until the first search).
    """
    from compile_truth import (
        TruthZones,
        extract_fallback_truth,
        extract_zones,
        parse_frontmatter,
    )
    import config
    from utils import load_contradictions

    knowledge_dir = config.KNOWLEDGE_DIR
    articles: list[Path] = []
    for subdir in _ARTICLE_DIRS:
        root = knowledge_dir / subdir
        if root.exists():
            articles.extend(sorted(root.glob("*.md")))

    quarantined = load_contradictions(
        knowledge_dir / "contradictions.json"
    )
    records: list[dict[str, Any]] = []
    complete = True

    for article in articles:
        # One unreadable article must not take search down.
        try:
            content = article.read_text(encoding="utf-8")
        except OSError as exc:
            _log.warning("article left out of this search: %s: %s", article.name, exc)
            complete = False
            continue
        except UnicodeDecodeError:
            continue  # stays unreadable until somebody changes the file

        slug = article.relative_to(knowledge_dir).as_posix().removesuffix(".md")
        fm = parse_frontmatter(content)
        zones = extract_zones(content)

        if not zones.observed and not zones.synthesized:
            legacy = extract_fallback_truth(content)
            if legacy:
                zones = TruthZones(observed=legacy, synthesized="")

        title = fm.get("title") or slug.split("/")[-1]
        base_metadata = {
            "slug": slug,
            "title": title,
            "type": fm.get("type"),
            "confidence": float(fm.get("confidence", 0.5)),
            "quarantined": slug in quarantined,
            "updated": fm.get("updated") or fm.get("created") or "unknown",
            "pinned": bool(fm.get("pinned", False)),
        }

        for zone_name, zone_text in (("observed", zones.observed), ("synthesized", zones.synthesized)):
            if not zone_text.strip():
                continue
            records.append({
                "id": f"{slug}::{zone_name}",
                "slug": slug,
                "text": zone_text,
                "index_text": f"{title} {zone_text}",
                "metadata": {**base_metadata, "zone": zone_name},
            })

    return records, complete


def _cache_file() -> Path:
    import config

    # One file per knowledge tree, so a redirected tree never reads or evicts
    # the real one's index.
    key = hashlib.sha256(str(config.KNOWLEDGE_DIR).encode("utf-8")).hexdigest()[:12]
    return config.CACHE_DIR / f"bm25-{key}.npz"


def _load_cached(signature: str) -> "tuple[TokenIndex, list[dict[str, Any]]] | None":
    """The saved index when it matches ``signature``; None for any other reason."""
    try:
        with np.load(_cache_file(), allow_pickle=False) as arrays:
            if arrays["signature"].tobytes().decode("ascii") != signature:
                return None
            return TokenIndex.from_arrays(arrays), _from_bytes(arrays["docs"])
    except FileNotFoundError:
        return None
    except Exception as exc:  # truncated or foreign file: rebuild over it
        _log.warning("ignoring unreadable BM25 cache: %s: %s", type(exc).__name__, exc)
        return None


def _save_cached(signature: str, index: TokenIndex, docs: list[dict[str, Any]]) -> None:
    """Best effort: a search must still answer when the cache is not writable."""
    target = _cache_file()
    tmp = target.with_name(f"{target.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("wb") as handle:
            np.savez(
                handle,
                signature=np.frombuffer(signature.encode("ascii"), dtype=np.uint8),
                docs=_to_bytes(docs),
                **index.to_arrays(),
            )
        tmp.replace(target)
    except OSError as exc:  # e.g. another process is reading the old file
        _log.debug("BM25 cache not saved: %s", exc)
        tmp.unlink(missing_ok=True)


def _ensure_index() -> "tuple[TokenIndex | None, list[dict[str, Any]]]":
    """The current index and its docs, loaded or rebuilt when articles changed."""
    global _index, _docs, _signature
    with _lock:
        # Taken before the read, so an article written during the build makes
        # the next search rebuild instead of being missed.
        signature = _corpus_signature()
        if signature != _signature:
            cached = _load_cached(signature)
            if cached is None:
                records, complete = _iter_article_zones()
                index = TokenIndex([record.pop("index_text") for record in records])
                if not complete:
                    return (index if records else None), records
                _save_cached(signature, index, records)
                cached = index, records
            index, docs = cached
            _index, _docs, _signature = (index if docs else None), docs, signature
        return _index, _docs


def invalidate() -> None:
    """Drop the in-memory index; the next search loads or rebuilds it."""
    global _index, _docs, _signature
    with _lock:
        _index = None
        _docs = []
        _signature = None


def _passes_filters(
    meta: dict[str, Any],
    min_confidence: float | None,
    type_filter: str | None,
    zone_filter: str | None,
    include_quarantined: bool,
) -> bool:
    if not include_quarantined and meta.get("quarantined"):
        return False
    if min_confidence is not None and float(meta.get("confidence", 0.0)) < min_confidence:
        return False
    if type_filter is not None and meta.get("type") != type_filter:
        return False
    if zone_filter is not None and meta.get("zone") != zone_filter:
        return False
    return True


def search_articles(
    query: str,
    limit: int = 5,
    min_confidence: float | None = None,
    type_filter: str | None = None,
    zone_filter: str | None = None,
    include_quarantined: bool = False,
) -> list[dict[str, Any]]:
    """Return BM25-ranked articles matching ``query``.

    Result shape mirrors ``vector_store.search_articles`` with one added
    ``score`` field (higher is better, native BM25 score). ``distance`` is
    set to ``-score`` so callers that sort by ascending distance still get
    sensible ordering.
    """
    index, docs = _ensure_index()
    if index is None:
        return []

    # TokenIndex applies the tokenizer and the negative-IDF presence gate;
    # only the metadata filters are this layer's business.
    out: list[dict[str, Any]] = []
    for position, score in index.rank(query):
        if len(out) >= limit:
            break
        doc = docs[position]
        meta = doc["metadata"]
        if not _passes_filters(meta, min_confidence, type_filter, zone_filter, include_quarantined):
            continue
        out.append({
            "id": doc["id"],
            "slug": doc["slug"],
            "text": doc["text"],
            "metadata": meta,
            "score": score,
            "distance": -score,
        })
    return out


def stats() -> dict[str, int]:
    """Return a tiny summary for diagnostic tooling."""
    index, docs = _ensure_index()
    return {
        "documents": len(docs),
        "built": index is not None,
    }
