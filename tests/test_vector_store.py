"""Pytest suite for the ChromaDB wrapper."""
from __future__ import annotations

import pytest


@pytest.fixture(params=["gemma2-q4", "minilm"])
def store(request, tmp_path, monkeypatch):
    """Isolated Chroma store rooted at tmp_path for each test, once per embedder.

    The memory-compiler's scripts directory is on pythonpath, so every
    script in the codebase uses `from config import ...` / `import config`
    — not `from scripts import config`. Importing `scripts.config` in the
    test creates a SECOND module object and the monkeypatch would never
    reach production code. Import `config` and `vector_store` directly
    so both sides of the monkeypatch see the same module.
    """
    import config
    import vector_store

    monkeypatch.setenv("MC_EMBEDDER", request.param)
    monkeypatch.setattr(config, "CHROMA_DB_DIR", tmp_path / "chroma")
    monkeypatch.setattr(config, "KNOWLEDGE_DIR", tmp_path / "knowledge")
    # Clear ChromaDB's process-global SharedSystemClient registry so
    # the next PersistentClient actually builds a fresh backend at
    # tmp_path/chroma instead of reusing the cached one.
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
        SharedSystemClient._identifier_to_system = {}
    except (ImportError, AttributeError):
        pass
    vector_store._client = None
    return vector_store


class TestVectorStoreBasics:
    def test_upsert_and_search_article(self, store):
        store.upsert_article(
            slug="concepts/stimulus-naming",
            title="Stimulus Naming Convention",
            zone="observed",
            text="Stimulus controllers use kebab-case identifiers and underscore filenames.",
            metadata={
                "type": "fact",
                "confidence": 0.9,
                "quarantined": False,
                "updated": "2026-04-12",
            },
        )
        results = store.search_articles("how should I name my stimulus controller?", limit=3)
        assert len(results) >= 1
        assert results[0]["slug"] == "concepts/stimulus-naming"
        assert results[0]["metadata"]["type"] == "fact"

    def test_metadata_filter_type(self, store):
        store.upsert_article(
            slug="concepts/a", title="A", zone="observed",
            text="fact about stimulus naming",
            metadata={"type": "fact", "confidence": 0.9, "quarantined": False, "updated": "2026-04-12"},
        )
        store.upsert_article(
            slug="concepts/b", title="B", zone="observed",
            text="advice about stimulus naming",
            metadata={"type": "advice", "confidence": 0.9, "quarantined": False, "updated": "2026-04-12"},
        )
        results = store.search_articles("stimulus naming", limit=10, type_filter="advice")
        slugs = [r["slug"] for r in results]
        assert "concepts/b" in slugs
        assert "concepts/a" not in slugs

    def test_the_current_quarantine_list_decides(self, store):
        """Flagging an article does not embed it again, so the stored flag is old."""
        import config
        import utils

        for name, flag_when_embedded in (("released", True), ("flagged", False)):
            store.upsert_article(
                slug=f"concepts/{name}", title=name, zone="observed",
                text=f"{name} article",
                metadata={"type": "fact", "confidence": 0.9, "quarantined": flag_when_embedded,
                          "updated": "2026-04-12"},
            )
        utils.save_contradictions({"concepts/flagged"}, config.KNOWLEDGE_DIR / "contradictions.json")

        def slugs(**kwargs):
            return {hit["slug"] for hit in store.search_articles("article", limit=10, **kwargs)}

        assert slugs() == {"concepts/released"}
        assert slugs(include_quarantined=True) == {"concepts/released", "concepts/flagged"}

    def test_confidence_floor_filter(self, store):
        store.upsert_article(
            slug="concepts/firm", title="Firm", zone="observed",
            text="firm decision",
            metadata={"type": "decision", "confidence": 0.9, "quarantined": False, "updated": "2026-04-12"},
        )
        store.upsert_article(
            slug="concepts/tentative", title="Tentative", zone="observed",
            text="tentative plan",
            metadata={"type": "decision", "confidence": 0.3, "quarantined": False, "updated": "2026-04-12"},
        )
        results = store.search_articles("decision", limit=10, min_confidence=0.5)
        slugs = [r["slug"] for r in results]
        assert "concepts/firm" in slugs
        assert "concepts/tentative" not in slugs

    def test_delete_article_removes_all_zones(self, store):
        store.upsert_article(
            slug="concepts/x", title="X", zone="observed",
            text="obs facts", metadata={"type": "fact", "confidence": 0.9, "quarantined": False, "updated": "2026-04-12"},
        )
        store.upsert_article(
            slug="concepts/x", title="X", zone="synthesized",
            text="synth inferences", metadata={"type": "fact", "confidence": 0.9, "quarantined": False, "updated": "2026-04-12"},
        )
        store.delete_article("concepts/x")
        results = store.search_articles("facts", limit=10)
        assert all(r["slug"] != "concepts/x" for r in results)

    def test_upsert_is_idempotent(self, store):
        for _ in range(3):
            store.upsert_article(
                slug="concepts/z", title="Z", zone="observed",
                text="same text",
                metadata={"type": "fact", "confidence": 0.9, "quarantined": False, "updated": "2026-04-12"},
            )
        stats = store.stats()
        assert stats["articles"] == 1

    def test_failed_article_replacement_retains_last_complete_generation(
        self, store, monkeypatch
    ):
        store.upsert_article(
            slug="concepts/durable",
            title="Durable",
            zone="observed",
            text="last complete generation",
            metadata={
                "type": "fact",
                "confidence": 0.9,
                "quarantined": False,
                "updated": "2026-07-28",
            },
        )
        # Fetch a fresh handle on every call: a write reloads the store and
        # stops the old one, so a handle held across a write is dead.
        real = store.articles_collection

        class FailingCollection:
            def get(self, *args, **kwargs):
                return real().get(*args, **kwargs)

            def upsert(self, *args, **kwargs):
                raise RuntimeError("embedding failed")

            def delete(self, *args, **kwargs):
                return real().delete(*args, **kwargs)

        monkeypatch.setattr(store, "_articles_collection", FailingCollection)
        with pytest.raises(RuntimeError, match="embedding failed"):
            store.replace_article(
                "concepts/durable",
                "Durable",
                {"observed": "incomplete replacement"},
                {
                    "type": "fact",
                    "confidence": 0.9,
                    "quarantined": False,
                    "updated": "2026-07-28",
                },
            )

        result = real().get(
            where={"slug": {"$eq": "concepts/durable"}},
            include=["documents"],
        )
        assert result["documents"] == ["last complete generation"]

    def test_article_replacement_removes_a_zone_that_no_longer_exists(self, store):
        metadata = {
            "type": "fact",
            "confidence": 0.9,
            "quarantined": False,
            "updated": "2026-07-28",
        }
        store.replace_article(
            "concepts/shrinking",
            "Shrinking",
            {"observed": "observed facts", "synthesized": "old inference"},
            metadata,
        )
        store.replace_article(
            "concepts/shrinking",
            "Shrinking",
            {"observed": "new observed facts"},
            metadata,
        )

        result = store._articles_collection().get(
            where={"slug": {"$eq": "concepts/shrinking"}},
            include=["documents", "metadatas"],
        )
        assert result["documents"] == ["new observed facts"]
        assert [item["zone"] for item in result["metadatas"]] == ["observed"]

    def test_stats_reports_collection_sizes(self, store):
        store.upsert_article(
            slug="concepts/a", title="A", zone="observed",
            text="first",
            metadata={"type": "fact", "confidence": 0.9, "quarantined": False, "updated": "2026-04-12"},
        )
        store.upsert_chunk(
            chunk_id="daily/2026-04-12#intro",
            source_file="daily/2026-04-12.md",
            text="morning standup notes",
            metadata={"section": "Intro", "date": "2026-04-12"},
        )
        stats = store.stats()
        assert stats["articles"] >= 1
        assert stats["daily_chunks"] >= 1

    def test_search_on_empty_collection_returns_empty_list(self, store):
        """Regression: _flatten_results must survive empty result shapes."""
        assert store.search_articles("anything", limit=5) == []
        assert store.search_daily("anything", limit=5) == []

    def test_zone_filter(self, store):
        store.upsert_article(
            slug="concepts/stimulus-z", title="Z", zone="observed",
            text="raw observation about stimulus",
            metadata={"type": "fact", "confidence": 0.9, "quarantined": False, "updated": "2026-04-12"},
        )
        store.upsert_article(
            slug="concepts/stimulus-z", title="Z", zone="synthesized",
            text="inference drawn from raw observation about stimulus",
            metadata={"type": "fact", "confidence": 0.9, "quarantined": False, "updated": "2026-04-12"},
        )
        results = store.search_articles(
            "observation about stimulus", limit=10, zone_filter="synthesized"
        )
        assert len(results) >= 1
        assert all(r["metadata"]["zone"] == "synthesized" for r in results)

    def test_delete_chunks_for_daily_removes_only_target_file(self, store):
        store.upsert_chunk(
            chunk_id="daily/2026-04-10.md#section-a",
            source_file="daily/2026-04-10.md",
            text="old content",
            metadata={"section": "A", "date": "2026-04-10"},
        )
        store.upsert_chunk(
            chunk_id="daily/2026-04-11.md#section-b",
            source_file="daily/2026-04-11.md",
            text="new content",
            metadata={"section": "B", "date": "2026-04-11"},
        )
        store.delete_chunks_for_daily("daily/2026-04-10.md")
        results = store.search_daily("content", limit=10)
        ids = [r["id"] for r in results]
        assert "daily/2026-04-11.md#section-b" in ids
        assert "daily/2026-04-10.md#section-a" not in ids

    def test_daily_embedding_uses_loss_safe_source_replacement(
        self, tmp_path, monkeypatch,
    ):
        import utils
        import vector_store

        knowledge = tmp_path / "knowledge"
        daily = knowledge / "daily" / "2026-07-28.md"
        daily.parent.mkdir(parents=True)
        daily.write_text(
            "# Daily Log\n\n## Sessions\n\n### Session\n\nKeep this.\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(utils, "KNOWLEDGE_DIR", knowledge)
        replacements = []
        monkeypatch.setattr(
            vector_store,
            "replace_chunks_for_source",
            lambda source, chunks, force=False: replacements.append((source, chunks)),
        )
        monkeypatch.setattr(
            vector_store,
            "delete_chunks_for_daily",
            lambda *_args: pytest.fail("daily embedding deleted the live generation first"),
        )

        count = utils.embed_daily_file(daily)

        assert count > 0
        assert replacements[0][0] == "daily/2026-07-28.md"
        assert len(replacements[0][1]) == count

    def test_search_daily_date_range(self, store):
        for date_str, section in [("2026-04-01", "old"), ("2026-04-10", "mid"), ("2026-04-15", "new")]:
            store.upsert_chunk(
                chunk_id=f"daily/{date_str}.md#{section}",
                source_file=f"daily/{date_str}.md",
                text=f"{section} content",
                metadata={"section": section, "date": date_str},
            )
        results = store.search_daily(
            "content", limit=10, date_from="2026-04-05", date_to="2026-04-12"
        )
        ids = [r["id"] for r in results]
        assert "daily/2026-04-10.md#mid" in ids
        assert "daily/2026-04-01.md#old" not in ids
        assert "daily/2026-04-15.md#new" not in ids

    def test_upsert_chunk_flattens_list_metadata(self, store):
        """upsert_chunk must flatten lists the same way upsert_article does."""
        store.upsert_chunk(
            chunk_id="daily/2026-04-12.md#tagged",
            source_file="daily/2026-04-12.md",
            text="chunk with tags",
            metadata={"section": "Tagged", "date": "2026-04-12", "tags": ["foo", "bar"]},
        )
        results = store.search_daily("chunk with tags", limit=5)
        assert len(results) >= 1
        assert results[0]["metadata"].get("tags") == "foo,bar"

    def test_upsert_chunks_indexes_a_batch(self, store):
        store.upsert_chunks([
            {
                "chunk_id": "daily/transcripts/s1.jsonl#1",
                "source_file": "daily/transcripts/s1.jsonl",
                "text": "first unique transcript payload",
                "metadata": {"section": "record 1", "date": "2026-07-28"},
            },
            {
                "chunk_id": "daily/transcripts/s1.jsonl#2",
                "source_file": "daily/transcripts/s1.jsonl",
                "text": "second unique transcript payload",
                "metadata": {"section": "record 2", "date": "2026-07-28"},
            },
        ])

        assert store.stats()["daily_chunks"] == 2
        results = store.search_daily("second unique transcript payload", limit=2)
        assert {result["id"] for result in results} == {
            "daily/transcripts/s1.jsonl#1",
            "daily/transcripts/s1.jsonl#2",
        }

    def test_search_daily_exact_finds_literal_url(self, store):
        url = "https://claude.ai/code/artifact/exact-identifier"
        store.upsert_chunk(
            chunk_id="daily/transcripts/s1.jsonl#url",
            source_file="daily/transcripts/s1.jsonl",
            text=f'{{"text": "Open {url} for the design."}}',
            metadata={"section": "assistant record", "date": "2026-07-28"},
        )

        results = store.search_daily_exact(url, limit=5)

        assert [result["id"] for result in results] == [
            "daily/transcripts/s1.jsonl#url"
        ]
        assert url in results[0]["text"]

    def test_get_daily_chunk_returns_full_long_reference(self, store):
        url = "https://example.test/artifact/" + ("a" * 700)
        chunk_id = "daily/transcripts/s1.jsonl#long-url"
        store.upsert_chunk(
            chunk_id=chunk_id,
            source_file="daily/transcripts/s1.jsonl",
            text=f'{{"text": "Open {url} for the design."}}',
            metadata={"section": "assistant record", "date": "2026-07-28"},
        )

        result = store.get_daily_chunk(chunk_id)

        assert url in result["text"]
        assert result["metadata"]["source_file"] == "daily/transcripts/s1.jsonl"

    def test_replace_chunks_for_source_removes_stale_chunks(self, store):
        source = "daily/transcripts/s1.jsonl"
        store.upsert_chunk(
            chunk_id="stale",
            source_file=source,
            text="obsolete payload",
            metadata={"section": "old", "date": "2026-07-28"},
        )

        store.replace_chunks_for_source(source, [{
            "chunk_id": "current",
            "source_file": source,
            "text": "current payload",
            "metadata": {"section": "new", "date": "2026-07-28"},
        }])

        assert store.search_daily_exact("obsolete payload") == []
        current = store.search_daily_exact("current payload")
        assert len(current) == 1
        assert current[0]["text"] == "current payload"

    def test_failed_source_replacement_keeps_previous_chunks_searchable(
        self,
        store,
        monkeypatch,
    ):
        source = "daily/transcripts/s1.jsonl"
        store.upsert_chunk(
            chunk_id="existing",
            source_file=source,
            text="irreplaceable previous payload",
            metadata={"section": "old", "date": "2026-07-28"},
        )
        monkeypatch.setattr(
            store,
            "_upsert_prepared_chunks",
            lambda prepared: (_ for _ in ()).throw(RuntimeError("embedding failed")),
        )

        with pytest.raises(RuntimeError, match="embedding failed"):
            store.replace_chunks_for_source(source, [{
                "chunk_id": "replacement",
                "source_file": source,
                "text": "new payload",
                "metadata": {"section": "new", "date": "2026-07-28"},
            }])

        assert store.search_daily_exact("irreplaceable previous payload")
        assert store.search_daily_exact("new payload") == []

    def test_failed_replacement_promotion_keeps_complete_new_chunks_searchable(
        self,
        store,
        monkeypatch,
    ):
        source = "daily/transcripts/s1.jsonl"
        store.upsert_chunk(
            chunk_id="existing",
            source_file=source,
            text="previous payload",
            metadata={"section": "old", "date": "2026-07-28"},
        )
        monkeypatch.setattr(
            store,
            "_update_prepared_metadata",
            lambda prepared: (_ for _ in ()).throw(RuntimeError("promotion failed")),
            raising=False,
        )

        with pytest.raises(RuntimeError, match="promotion failed"):
            store.replace_chunks_for_source(source, [{
                "chunk_id": "replacement",
                "source_file": source,
                "text": "complete staged replacement",
                "metadata": {"section": "new", "date": "2026-07-28"},
            }])

        assert store.search_daily_exact("complete staged replacement")

    @staticmethod
    def _chunks(source, *texts):
        return [
            {
                "chunk_id": f"c{number}",
                "source_file": source,
                "text": text,
                "metadata": {"section": f"record {number}", "date": "2026-07-28"},
            }
            for number, text in enumerate(texts, start=1)
        ]

    @staticmethod
    def _record_embedded(store, monkeypatch):
        """Collect every text that is sent to the embedding step."""
        embedded = []
        original = store._upsert_prepared_chunks

        def recording(prepared):
            embedded.extend(text for _id, text, _metadata in prepared)
            original(prepared)

        monkeypatch.setattr(store, "_upsert_prepared_chunks", recording)
        return embedded

    def test_replacing_with_identical_chunks_embeds_nothing(self, store, monkeypatch):
        source = "daily/transcripts/s1.jsonl"
        chunks = self._chunks(source, "first message", "second message")
        store.replace_chunks_for_source(source, chunks)
        embedded = self._record_embedded(store, monkeypatch)

        store.replace_chunks_for_source(source, chunks)

        assert embedded == []
        assert len(store.search_daily_exact("first message")) == 1
        assert len(store.search_daily_exact("second message")) == 1

    def test_replacement_embeds_only_new_chunks(self, store, monkeypatch):
        source = "daily/transcripts/s1.jsonl"
        other = "daily/transcripts/s2.jsonl"
        store.replace_chunks_for_source(source, self._chunks(source, "kept text", "old text"))
        store.upsert_chunk("other", other, "other session", {"date": "2026-07-28"})
        embedded = self._record_embedded(store, monkeypatch)

        store.replace_chunks_for_source(
            source, self._chunks(source, "kept text", "changed text", "appended text")
        )

        assert embedded == ["changed text", "appended text"]
        assert store.search_daily_exact("old text") == []
        assert len(store.search_daily_exact("other session")) == 1
        for text in ("kept text", "changed text", "appended text"):
            found = store.search_daily_exact(text)
            assert [hit["metadata"]["source_file"] for hit in found] == [source]

    def test_replacement_resumes_after_failed_promotion(self, store, monkeypatch):
        source = "daily/transcripts/s1.jsonl"
        chunks = self._chunks(source, "staged text")
        with monkeypatch.context() as patch:
            patch.setattr(
                store,
                "_update_prepared_metadata",
                lambda prepared: (_ for _ in ()).throw(RuntimeError("promotion failed")),
            )
            with pytest.raises(RuntimeError, match="promotion failed"):
                store.replace_chunks_for_source(source, chunks)
        embedded = self._record_embedded(store, monkeypatch)

        store.replace_chunks_for_source(source, chunks)

        assert embedded == []
        found = store.search_daily_exact("staged text")
        assert [hit["metadata"]["source_file"] for hit in found] == [source]

    def test_forced_replacement_embeds_stored_chunks_again(self, store, monkeypatch):
        """reindex.py --all must rebuild vectors even when every ID is stored."""
        source = "daily/transcripts/s1.jsonl"
        chunks = self._chunks(source, "first message", "second message")
        store.replace_chunks_for_source(source, chunks)
        embedded = self._record_embedded(store, monkeypatch)

        store.replace_chunks_for_source(source, chunks, force=True)

        assert embedded == ["first message", "second message"]
        for text in embedded:
            found = store.search_daily_exact(text)
            assert [hit["metadata"]["source_file"] for hit in found] == [source]

    def test_replacing_with_no_chunks_removes_the_source(self, store):
        source = "daily/transcripts/s1.jsonl"
        store.replace_chunks_for_source(source, self._chunks(source, "gone text"))

        store.replace_chunks_for_source(source, [])

        assert store.search_daily_exact("gone text") == []

    def test_upsert_article_rejects_invalid_zone(self, store):
        with pytest.raises(ValueError, match="zone"):
            store.upsert_article(
                slug="concepts/bad", title="Bad", zone="other",
                text="x",
                metadata={"type": "fact", "confidence": 0.9, "quarantined": False, "updated": "2026-04-12"},
            )


ARTICLE_META = {"type": "fact", "confidence": 0.9, "quarantined": False, "updated": "2026-10-08"}


@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    """A store whose embedder each test sets itself."""
    import config
    import vector_store

    monkeypatch.setattr(config, "CHROMA_DB_DIR", tmp_path / "chroma")
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
        SharedSystemClient._identifier_to_system = {}
    except (ImportError, AttributeError):
        pass
    vector_store._client = None
    return vector_store


class TestEmbedderSwitch:
    def test_collection_name_follows_embedder(self, monkeypatch):
        import config

        monkeypatch.delenv("MC_EMBEDDER", raising=False)
        assert config.articles_collection_name() == "articles_gemma2_q4"
        monkeypatch.setenv("MC_EMBEDDER", "minilm")
        assert config.articles_collection_name() == "articles"
        monkeypatch.setenv("MC_EMBEDDER", " Gemma2-Q4 ")
        assert config.articles_collection_name() == "articles_gemma2_q4"

    def test_unknown_embedder_is_rejected(self, monkeypatch):
        import config

        monkeypatch.setenv("MC_EMBEDDER", "openai")
        with pytest.raises(ValueError, match="MC_EMBEDDER"):
            config.active_embedder()

    def test_gemma_writes_never_touch_the_legacy_collection(self, fresh_store, monkeypatch):
        """AC-2.2: rollback finds the MiniLM collection exactly as it was."""
        monkeypatch.setenv("MC_EMBEDDER", "minilm")
        fresh_store.upsert_article("concepts/old", "Old", "observed", "legacy text", ARTICLE_META)
        monkeypatch.setenv("MC_EMBEDDER", "gemma2-q4")
        fresh_store.upsert_article("concepts/new", "New", "observed", "gemma text", ARTICLE_META)
        fresh_store.delete_article("concepts/old")

        assert fresh_store.stats()["articles"] == 1
        monkeypatch.setenv("MC_EMBEDDER", "minilm")
        legacy = fresh_store.articles_collection().get(include=["documents"])
        assert legacy["ids"] == ["concepts/old::observed"]
        assert legacy["documents"] == ["legacy text"]

    def test_gemma_collection_vectors_are_768d(self, fresh_store, monkeypatch):
        monkeypatch.setenv("MC_EMBEDDER", "gemma2-q4")
        fresh_store.upsert_article("concepts/a", "A", "observed", "some text", ARTICLE_META)
        got = fresh_store.articles_collection().get(include=["embeddings"])
        assert len(got["embeddings"][0]) == 768


class TestGemmaWrites:
    @pytest.fixture
    def spy(self, fresh_store, monkeypatch):
        import embedder

        monkeypatch.setenv("MC_EMBEDDER", "gemma2-q4")
        model = embedder.get_model()
        calls = {"documents": [], "queries": []}
        real_docs, real_queries = model.embed_documents, model.embed_queries

        def docs(titles, texts):
            calls["documents"].append((list(titles), list(texts)))
            return real_docs(titles, texts)

        def queries(qs):
            calls["queries"].append(list(qs))
            return real_queries(qs)

        monkeypatch.setattr(model, "embed_documents", docs)
        monkeypatch.setattr(model, "embed_queries", queries)
        return fresh_store, calls

    def test_upsert_embeds_title_with_text_but_stores_plain_text(self, spy):
        """REQ-3: titles shape the vector; results keep their old shape."""
        store, calls = spy
        store.upsert_article("concepts/lock", "Bridge Session Lock", "observed", "per-session flock", ARTICLE_META)
        assert calls["documents"] == [(["Bridge Session Lock"], ["per-session flock"])]
        got = store.articles_collection().get(include=["documents"])
        assert got["documents"] == ["per-session flock"]

    def test_replace_embeds_every_zone_with_the_title(self, spy):
        store, calls = spy
        store.replace_article(
            "concepts/two", "Two Zones", {"observed": "obs", "synthesized": "syn"}, ARTICLE_META
        )
        assert calls["documents"] == [(["Two Zones", "Two Zones"], ["obs", "syn"])]

    def test_search_embeds_the_query_with_the_query_prefix(self, spy):
        store, calls = spy
        store.upsert_article("concepts/lock", "Lock", "observed", "per-session flock", ARTICLE_META)
        store.search_articles("how are bridge callbacks serialized", limit=1)
        assert calls["queries"] == [["how are bridge callbacks serialized"]]

    def test_embedding_failure_leaves_previous_generation(self, spy, monkeypatch):
        import embedder

        store, _ = spy
        store.replace_article("concepts/keep", "Keep", {"observed": "complete v1"}, ARTICLE_META)

        def broken(*_args, **_kwargs):
            raise RuntimeError("model crashed")

        monkeypatch.setattr(embedder.get_model(), "embed_documents", broken)
        with pytest.raises(RuntimeError, match="model crashed"):
            store.replace_article("concepts/keep", "Keep", {"observed": "v2"}, ARTICLE_META)
        got = store.articles_collection().get(include=["documents"])
        assert got["documents"] == ["complete v1"]


class TestReadPathNeverCreates:
    def test_search_before_rebuild_returns_empty_without_creating(self, fresh_store, monkeypatch, caplog):
        monkeypatch.setenv("MC_EMBEDDER", "gemma2-q4")
        fresh_store._missing_warned.clear()
        with caplog.at_level("WARNING", logger="vector_store"):
            assert fresh_store.search_articles("anything") == []
            assert fresh_store.search_articles("again") == []
        names = [c.name for c in fresh_store._get_client().list_collections()]
        assert "articles_gemma2_q4" not in names
        assert sum("reindex.py --articles-only" in r.getMessage() for r in caplog.records) == 1
        assert fresh_store.stats()["articles"] == 0


class TestQuarantineAfterTheQuery:
    """Chroma's own metadata filter took 0.5-1.1 s, so quarantined hits are
    dropped afterwards, and the slow filter is the fallback only."""

    class _Collection:
        """Nearest first; every id starting with ``q`` is quarantined."""

        def __init__(self, ids):
            self.rows = [(i, {"slug": i, "quarantined": i.startswith("q")}) for i in ids]
            self.wheres = []

        def query(self, query_texts, n_results, where):
            self.wheres.append(where)
            filtered = "quarantined" in str(where) or "$nin" in str(where)
            rows = [r for r in self.rows if not (filtered and r[1]["quarantined"])][:n_results]
            return {
                "ids": [[i for i, _ in rows]],
                "documents": [["text"] * len(rows)],
                "metadatas": [[m for _, m in rows]],
                "distances": [[0.1] * len(rows)],
            }

    def _search(self, ids, limit, **kwargs):
        import vector_store

        found = []
        # By the stored flag, and by a list that says the same.
        for quarantine in (None, {i for i in ids if i.startswith("q")}):
            collection = self._Collection(ids)
            hits = vector_store.query_article_collection(
                collection, "x", limit, [], kwargs.get("include_quarantined", False), quarantine,
            )
            found.append(([hit["id"] for hit in hits], len(collection.wheres)))
        assert found[0] == found[1]
        return found[0]

    def test_a_few_quarantined_hits_cost_no_second_query(self):
        assert self._search(["q1", "a", "q2", "b", "c", "d"], 3) == (["a", "b", "c"], 1)

    def test_a_small_store_is_not_asked_twice(self):
        assert self._search(["q1", "a"], 3) == (["a"], 1)

    def test_many_quarantined_hits_fall_back_to_the_exact_filter(self):
        ids = [f"q{i}" for i in range(40)] + ["a", "b", "c"]
        assert self._search(ids, 3) == (["a", "b", "c"], 2)

    def test_quarantined_hits_are_kept_on_request(self):
        assert self._search(["q1", "a"], 2, include_quarantined=True) == (["q1", "a"], 1)
