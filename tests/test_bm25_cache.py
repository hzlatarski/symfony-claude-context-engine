"""The saved keyword index: reused when valid, never trusted when not.

A wrong cache is worse than a slow one — search would keep answering from
articles that no longer say that — so most of these tests are about the cases
where the file on disk must be ignored.
"""
from __future__ import annotations

import math
import random
from collections import Counter

import pytest

import bm25_store


@pytest.fixture
def kb(tmp_path, monkeypatch):
    import config
    import utils

    knowledge = tmp_path / "knowledge"
    (knowledge / "concepts").mkdir(parents=True)
    monkeypatch.setattr(config, "KNOWLEDGE_DIR", knowledge)
    monkeypatch.setattr(utils, "CONTRADICTIONS_FILE", knowledge / "contradictions.json")
    bm25_store.invalidate()
    yield knowledge
    bm25_store.invalidate()


def _article(kb, name: str, text: str) -> None:
    (kb / "concepts" / f"{name}.md").write_text(
        f"---\ntitle: {name}\ntype: fact\nconfidence: 0.9\n---\n\n"
        f"## Truth\n\n### Observed\n\n- {text}\n",
        encoding="utf-8",
    )


def _slugs(query: str, **kwargs) -> list[str]:
    return [hit["slug"] for hit in bm25_store.search_articles(query, **kwargs)]


@pytest.fixture
def builds(monkeypatch) -> list[int]:
    """Counts how often the articles are read and indexed."""
    calls: list[int] = []
    original = bm25_store._iter_article_zones

    def counting():
        calls.append(1)
        return original()

    monkeypatch.setattr(bm25_store, "_iter_article_zones", counting)
    return calls


def test_a_new_process_loads_the_saved_index(kb, builds):
    _article(kb, "retry", "the messenger retry policy")
    first = bm25_store.search_articles("messenger retry")
    bm25_store.invalidate()  # what a new process starts with
    assert bm25_store.search_articles("messenger retry") == first
    assert len(builds) == 1


@pytest.mark.parametrize("change", ["edit", "add", "delete", "quarantine"])
def test_every_kind_of_change_is_seen(kb, builds, change):
    """No state.json write needed: articles are also edited by hand."""
    _article(kb, "retry", "the messenger retry policy")
    _article(kb, "other", "something about caching")
    assert _slugs("messenger") == ["concepts/retry"]

    if change == "edit":
        _article(kb, "other", "the messenger transport, in more words than before")
        expected = {"concepts/retry", "concepts/other"}
    elif change == "add":
        _article(kb, "third", "messenger again")
        expected = {"concepts/retry", "concepts/third"}
    elif change == "delete":
        (kb / "concepts" / "retry.md").unlink()
        expected = set()
    else:
        (kb / "contradictions.json").write_text('{"quarantined": ["concepts/retry"]}', encoding="utf-8")
        expected = set()

    assert set(_slugs("messenger")) == expected
    assert len(builds) == 2


@pytest.mark.parametrize("content", [b"", b"not a zip file", b"PK\x03\x04 truncated"])
def test_a_damaged_cache_file_is_rebuilt(kb, builds, content):
    _article(kb, "retry", "the messenger retry policy")
    _slugs("messenger")
    bm25_store._cache_file().write_bytes(content)
    bm25_store.invalidate()
    assert _slugs("messenger") == ["concepts/retry"]
    assert len(builds) == 2


def test_an_unwritable_cache_does_not_stop_the_search(kb, monkeypatch, tmp_path):
    import config

    blocked = tmp_path / "file-not-folder"
    blocked.write_text("", encoding="utf-8")
    monkeypatch.setattr(config, "CACHE_DIR", blocked)
    _article(kb, "retry", "the messenger retry policy")
    assert _slugs("messenger") == ["concepts/retry"]


def test_an_index_without_a_locked_article_is_not_kept(kb, monkeypatch):
    _article(kb, "retry", "the messenger retry policy")
    _article(kb, "other", "the messenger transport")
    locked = kb / "concepts" / "retry.md"
    read_text = type(locked).read_text

    def read(path, *args, **kwargs):
        if path == locked:
            raise PermissionError("sharing violation")
        return read_text(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(locked), "read_text", read)
        assert _slugs("messenger") == ["concepts/other"]
    assert set(_slugs("messenger")) == {"concepts/other", "concepts/retry"}


def test_scores_equal_textbook_okapi():
    """The index precomputes weights; the numbers must stay those of BM25Okapi
    as the ``rank_bm25`` package defined it, which this module replaced."""
    rng = random.Random(7)
    words = [f"w{i:02d}" for i in range(40)]
    corpus = [[rng.choice(words[: rng.randint(3, 40)]) for _ in range(rng.randint(1, 60))] for _ in range(50)]
    k1, b, epsilon = 1.5, 0.75, 0.25
    average = sum(map(len, corpus)) / len(corpus)
    doc_freq = Counter(term for doc in corpus for term in set(doc))
    idf = {t: math.log(len(corpus) - n + 0.5) - math.log(n + 0.5) for t, n in doc_freq.items()}
    floor = epsilon * sum(idf.values()) / len(idf)
    idf = {t: floor if value < 0 else value for t, value in idf.items()}

    def score(doc: list[str], query: list[str]) -> float:
        counts = Counter(doc)
        return sum(
            idf.get(t, 0) * counts[t] * (k1 + 1) / (counts[t] + k1 * (1 - b + b * len(doc) / average))
            for t in query
        )

    index = bm25_store.TokenIndex([" ".join(doc) for doc in corpus])
    for _ in range(20):
        query = [rng.choice(words) for _ in range(rng.randint(1, 6))]  # repeats count, too
        ranked = dict(index.rank(" ".join(query)))
        assert set(ranked) == {i for i, doc in enumerate(corpus) if set(doc) & set(query)}
        for position, value in ranked.items():
            assert value == pytest.approx(score(corpus[position], query))
