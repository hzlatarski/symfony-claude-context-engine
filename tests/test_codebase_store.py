"""Tests for the ChromaDB codebase collection wrapper."""
from __future__ import annotations

import pytest



class _Fresh:
    """Re-fetch the collection on every use. A write reloads the store and
    stops the old handle, so a handle captured before a write is dead."""

    def __init__(self, store):
        # Bound now: tests later monkeypatch _codebase_collection with fakes
        # that delegate back to this object.
        self._get = store._codebase_collection

    def __getattr__(self, name):
        return getattr(self._get(), name)

@pytest.fixture
def store(tmp_path, monkeypatch):
    import config
    import codebase_store

    monkeypatch.setattr(config, "CHROMA_DB_DIR", tmp_path / "chroma")
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
        SharedSystemClient._identifier_to_system = {}
    except (ImportError, AttributeError):
        pass
    codebase_store._client = None
    return codebase_store


class TestCodebaseStore:
    def test_upsert_and_search(self, store):
        store.upsert_chunk(
            chunk_id="src/Security/AppCustomAuthenticator.php::0",
            rel_path="src/Security/AppCustomAuthenticator.php",
            text="class AppCustomAuthenticator extends AbstractLoginFormAuthenticator\n{\n    public function authenticate(Request $request): Passport\n    {\n        $email = $request->request->get('email');\n    }",
            metadata={"file_type": "php", "start_line": 1, "end_line": 5, "symbols": "AppCustomAuthenticator,authenticate"},
        )
        results = store.search_codebase("how does authentication work?", limit=3)
        assert len(results) >= 1
        assert "AppCustomAuthenticator" in results[0]["rel_path"] or "authenticate" in results[0]["text"]

    def test_filter_by_file_type(self, store):
        store.upsert_chunk(
            chunk_id="src/Security/Foo.php::0",
            rel_path="src/Security/Foo.php",
            text="class Foo implements AuthInterface { public function check() {} }",
            metadata={"file_type": "php", "start_line": 1, "end_line": 1},
        )
        store.upsert_chunk(
            chunk_id="assets/controllers/auth_controller.js::0",
            rel_path="assets/controllers/auth_controller.js",
            text="export default class extends Controller { connect() { this.authenticate(); } }",
            metadata={"file_type": "js", "start_line": 1, "end_line": 1},
        )
        php_results = store.search_codebase("auth", limit=5, file_type="php")
        assert all(r["metadata"]["file_type"] == "php" for r in php_results)

    def test_delete_chunks_for_file(self, store):
        store.upsert_chunk(
            chunk_id="src/Foo.php::0",
            rel_path="src/Foo.php",
            text="class Foo {}",
            metadata={"file_type": "php", "start_line": 1, "end_line": 1},
        )
        store.delete_chunks_for_file("src/Foo.php")
        results = store.search_codebase("Foo class", limit=5)
        assert not any(r["rel_path"] == "src/Foo.php" for r in results)

    def test_stats(self, store):
        store.upsert_chunk(
            chunk_id="src/Bar.php::0",
            rel_path="src/Bar.php",
            text="class Bar { public function run(): void {} }",
            metadata={"file_type": "php", "start_line": 1, "end_line": 1},
        )
        s = store.stats()
        assert s["codebase_chunks"] >= 1

    def test_failed_replacement_keeps_previous_complete_file(
        self, store, monkeypatch,
    ):
        rel = "src/Foo.php"
        store.upsert_chunk(
            chunk_id=f"{rel}::old",
            rel_path=rel,
            text="class FooOldImplementation {}",
            metadata={"file_type": "php", "start_line": 1, "end_line": 1},
        )
        collection = _Fresh(store)

        def fail_during_stage(prepared, _vectors):
            chunk_id, text, metadata = prepared[0]
            collection.upsert(
                ids=[chunk_id], documents=[text], metadatas=[metadata],
            )
            raise RuntimeError("embedding failed")

        monkeypatch.setattr(
            store, "_upsert_prepared_chunks", fail_during_stage, raising=False,
        )

        with pytest.raises(RuntimeError, match="embedding failed"):
            store.replace_chunks_for_file(
                rel,
                [{
                    "chunk_id": f"{rel}::0",
                    "text": "class FooNewImplementation {}",
                    "metadata": {
                        "file_type": "php",
                        "start_line": 1,
                        "end_line": 1,
                    },
                }],
            )

        rows = collection.get(
            where={"rel_path": {"$eq": rel}},
            include=["documents"],
        )
        assert rows["documents"] == ["class FooOldImplementation {}"]

    def test_successful_replacement_removes_previous_generation(self, store):
        rel = "src/Foo.php"
        store.upsert_chunk(
            chunk_id=f"{rel}::old",
            rel_path=rel,
            text="class FooOldImplementation {}",
            metadata={"file_type": "php", "start_line": 1, "end_line": 1},
        )

        store.replace_chunks_for_file(
            rel,
            [{
                "chunk_id": f"{rel}::0",
                "text": "class FooNewImplementation {}",
                "metadata": {
                    "file_type": "php",
                    "start_line": 1,
                    "end_line": 1,
                },
            }],
        )

        rows = store._codebase_collection().get(
            where={"rel_path": {"$eq": rel}},
            include=["documents"],
        )
        assert rows["documents"] == ["class FooNewImplementation {}"]

    def test_leftovers_of_a_run_that_died_are_hidden_and_cleaned_up(self, store):
        rel = "src/Foo.php"

        def chunk(text):
            return {"chunk_id": f"{rel}::0", "text": text,
                    "metadata": {"file_type": "php", "start_line": 1, "end_line": 1}}

        store.replace_chunks_for_file(rel, [chunk("class FooOne {}")])
        # The state between the two writes of a replacement.
        store.upsert_chunk(
            chunk_id=f"{rel}::half", rel_path=f"{rel}::pending-replacement",
            text="class FooHalfWritten {}", metadata=chunk("")["metadata"],
        )
        assert [hit["text"] for hit in store.search_codebase("class Foo")] == ["class FooOne {}"]

        store.replace_chunks_for_file(rel, [chunk("class FooTwo {}")])
        assert store._codebase_collection().get()["documents"] == ["class FooTwo {}"]

    def test_identical_replacement_does_not_touch_the_store(self, store, monkeypatch):
        rel = "src/Idempotent.php"
        chunks = [{
            "chunk_id": f"{rel}::0",
            "text": "class Idempotent {}",
            "metadata": {
                "file_type": "php",
                "start_line": 1,
                "end_line": 1,
            },
        }]
        store.replace_chunks_for_file(rel, chunks)
        monkeypatch.setattr(store, "_upsert_prepared_chunks", lambda *a: pytest.fail("written again"))

        store.replace_chunks_for_file(rel, chunks)

        rows = store._codebase_collection().get(
            where={"rel_path": {"$eq": rel}},
            include=["documents"],
        )
        assert rows["documents"] == ["class Idempotent {}"]

    def test_moved_chunk_keeps_its_vector(self, store, monkeypatch):
        rel = "src/Moved.php"

        def chunk(number: int, text: str, line: int) -> dict:
            return {
                "chunk_id": f"{rel}::{number}",
                "text": text,
                "metadata": {"file_type": "php", "start_line": line, "end_line": line},
            }

        store.replace_chunks_for_file(rel, [chunk(0, "function one() {}", 1), chunk(1, "function two() {}", 2)])
        embedded: list[str] = []
        embed = store.embedder.SharedMiniLM.__call__
        monkeypatch.setattr(
            store.embedder.SharedMiniLM, "__call__",
            lambda self, input: embedded.extend(input) or embed(self, input),
        )

        store.replace_chunks_for_file(rel, [
            chunk(0, "function one() {}", 1), chunk(1, "function new() {}", 2), chunk(2, "function two() {}", 3),
        ])

        assert embedded == ["function new() {}"]
        rows = store._codebase_collection().get(where={"rel_path": {"$eq": rel}}, include=["documents", "metadatas"])
        lines = {doc: meta["start_line"] for doc, meta in zip(rows["documents"], rows["metadatas"])}
        assert lines == {"function one() {}": 1, "function new() {}": 2, "function two() {}": 3}

    def test_store_can_be_written_inside_an_open_session(self, store, monkeypatch):
        """A second lock object for the same file would wait for the first forever."""
        import chroma_client
        import chroma_lock

        monkeypatch.setattr(chroma_lock, "CHROMA_LOCK_TIMEOUT_SECONDS", 0.2)
        with chroma_client.write_session(store.CHROMA_COLLECTION_CODEBASE):
            store.upsert_chunk("a::0", "a.php", "class A {}", {"file_type": "php"})
        assert store.stats()["codebase_chunks"] == 1
