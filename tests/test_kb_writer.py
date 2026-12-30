"""The part that compile.py and ingest.py share: prompt parts, run, proof of work."""

from __future__ import annotations

import argparse
import asyncio
import subprocess
from pathlib import Path

import pytest

import compile as compiler
import ingest
import kb_writer
import utils

LIMIT_TEXT = "You've hit your session limit · resets 3pm"


def _completed(returncode: int = 0, stdout: str = "done", stderr: str = ""):
    return subprocess.CompletedProcess(["claude"], returncode, stdout=stdout, stderr=stderr)


@pytest.fixture
def kb(tmp_path, monkeypatch):
    """A small knowledge base with one CRLF article that credits both sources."""
    for folder in ("concepts", "connections", "daily"):
        (tmp_path / folder).mkdir()
    (tmp_path / "concepts" / "old.md").write_bytes(
        b"fact [src:daily/2026-12-01.md]\r\nfact [src:sources/docs/doc.md]\r\n"
    )
    agents = tmp_path / "AGENTS.md"
    agents.write_text("# schema\n\n## Full Project Structure\n\nhooks", encoding="utf-8")
    for module in (compiler, ingest):
        monkeypatch.setattr(module, "AGENTS_FILE", agents)
        monkeypatch.setattr(module, "KNOWLEDGE_DIR", tmp_path)
        monkeypatch.setattr(module, "CONCEPTS_DIR", tmp_path / "concepts")
        monkeypatch.setattr(module, "CONNECTIONS_DIR", tmp_path / "connections")
    monkeypatch.setattr(compiler.dedup, "similar_to_text", lambda *_a, **_k: [])
    monkeypatch.setattr(utils, "STATE_FILE", tmp_path / "state.json")
    return tmp_path


def _daily(kb: Path, text: str = "# Daily Log: 2026-12-01\n\n### Session (10:00)\n\nnews\n") -> Path:
    path = kb / "daily" / "2026-12-01.md"
    path.write_text(text, encoding="utf-8")
    return path


def _source(kb: Path) -> tuple[utils.SourceGroup, Path]:
    path = kb / "doc.md"
    path.write_text("# doc", encoding="utf-8")
    return utils.SourceGroup(id="docs", type="markdown", include=["x"]), path


# ── proof of work ─────────────────────────────────────────────────────


def test_an_untouched_crlf_article_is_no_proof(kb, monkeypatch) -> None:
    """Hashing decoded text made every CRLF article look changed."""
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: _completed())
    group, source = _source(kb)

    assert asyncio.run(compiler.compile_daily_log(_daily(kb), {})) is False
    assert asyncio.run(ingest.ingest_source_file(group, source, {"ingested_sources": {}}))[1] is False
    state = utils.load_state()
    assert state["ingested_daily"] == {} and state["ingested_sources"] == {}


def test_an_ingest_that_only_extends_the_build_log_does_not_count(kb, monkeypatch) -> None:
    """Unlike compile: RecordIt finds a call through the claims that cite it."""
    group, source = _source(kb)

    def run(*_args, **_kwargs):
        with (kb / "log.md").open("a", encoding="utf-8") as handle:
            handle.write("## [2026-12-01T10:00:00] ingest | doc.md\n- Source: sources/docs/doc.md\n")
        return _completed()

    monkeypatch.setattr(subprocess, "run", run)

    assert asyncio.run(ingest.ingest_source_file(group, source, {"ingested_sources": {}}))[1] is False


@pytest.mark.parametrize(("added", "credited"), [
    ("## [t] ingest | doc.md\n", True),
    ("## [t] ingest | sources/docs/doc.md\n", True),
    ("## [t] ingest (no-op) | doc.md\n", True),
    ("## [t] ingest | doc.md (second pass)\n", True),
    ("## [t] failed to ingest | doc.md\n", False),
    ("- could not ingest | doc.md\n", False),
    ("## [t] ingest | doc.md.bak\n", False),
    ("## [t] ingest | other-doc.md\n", False),
    ("## [t] compile | doc.md\n", False),
    ("- Source: sources/docs/doc.md\n", False),
])
def test_build_log_entry_must_name_this_source_and_step(added, credited) -> None:
    assert kb_writer.build_log_credits("old\n", "old\n" + added, "ingest", "doc.md") is credited


def test_a_file_that_could_not_be_read_proves_nothing(kb, monkeypatch) -> None:
    """Locked before the run, readable after it: that is not the agent's work."""
    article, log = kb / "concepts" / "old.md", kb / "log.md"
    log.write_text("## [t] compile | 2026-12-01.md\n", encoding="utf-8")
    locked = {article, log}
    read_bytes, read_text = Path.read_bytes, Path.read_text

    def guard(real):
        def read(path, *args, **kwargs):
            if path in locked:
                raise PermissionError("sharing violation")
            return real(path, *args, **kwargs)
        return read

    monkeypatch.setattr(Path, "read_bytes", guard(read_bytes))
    monkeypatch.setattr(Path, "read_text", guard(read_text))
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: locked.clear() or _completed())

    assert asyncio.run(compiler.compile_daily_log(_daily(kb), {})) is False


def test_source_files_that_gave_up_are_not_called_up_to_date(kb, monkeypatch, capsys) -> None:
    group, source = _source(kb)
    monkeypatch.setattr(ingest, "load_sources_config", lambda: [group])
    monkeypatch.setattr(ingest, "resolve_source_files", lambda _group: [source])
    for _ in range(ingest.MAX_INGEST_ATTEMPTS):
        ingest.record_failure({}, ingest.source_state_key(group, source), utils.file_hash(source))

    with pytest.raises(SystemExit) as stopped:
        ingest._run(argparse.Namespace(source=None, all=False, verbose=False, dry_run=False,
                                       file=None, local_call=False))

    assert stopped.value.code == 1
    assert "up to date" not in capsys.readouterr().out


def test_entries_added_during_the_run_are_compiled_next_time(kb, monkeypatch) -> None:
    log = _daily(kb)

    def run(*_args, **_kwargs):
        (kb / "concepts" / "new.md").write_text("x [src:daily/2026-12-01.md]", encoding="utf-8")
        with log.open("a", encoding="utf-8") as handle:
            handle.write("### Session (10:05)\n\nlate news\n")
        return _completed()

    monkeypatch.setattr(subprocess, "run", run)

    assert asyncio.run(compiler.compile_daily_log(log, {})) is True
    assert compiler.select_logs_to_compile([log], utils.load_state()) == [log]


# ── prompt ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("step", ["compile", "ingest"])
def test_prompt_names_every_article_and_no_maintenance_docs(step, kb, monkeypatch) -> None:
    (kb / "connections" / "a-and-b.md").write_text("x", encoding="utf-8")
    (kb / "index.md").write_text("| [[concepts/ghost]] | summary |", encoding="utf-8")
    (kb / "compiled-truth.md").write_text("COMPILED TRUTH BODY", encoding="utf-8")
    prompts = []
    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **kwargs: prompts.append(kwargs["input"]) or _completed(1, "x")
    )

    if step == "compile":
        asyncio.run(compiler.compile_daily_log(_daily(kb), {}))
    else:
        asyncio.run(ingest.ingest_source_file(*_source(kb), {"ingested_sources": {}}))

    prompt = prompts[0]
    assert "### concepts/" in prompt and "\nold\n" in prompt
    assert "a-and-b" in prompt
    assert "ghost" not in prompt, "the catalog must come from the files"
    assert "Full Project Structure" not in prompt
    assert "COMPILED TRUTH BODY" not in prompt


def test_flush_notices_of_older_versions_are_not_compiled(kb, monkeypatch) -> None:
    prompts = []
    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **kwargs: prompts.append(kwargs["input"]) or _completed(1, "x")
    )
    notices = (
        "# Daily Log: 2026-12-01\n\n## Sessions\n\n## Memory Maintenance\n\n"
        "### Memory Flush (09:00)\n\nFLUSH_OK - Nothing worth saving from this session\n\n"
        "### Memory Flush (09:30)\n\nFLUSH_ERROR: claude CLI exited 1\n\n"
    )

    only_notices = _daily(kb, notices)
    assert asyncio.run(compiler.compile_daily_log(only_notices, {})) is True
    assert prompts == [], "an empty day cost an LLM run"
    assert compiler.select_logs_to_compile([only_notices], utils.load_state()) == []

    asyncio.run(compiler.compile_daily_log(_daily(kb, notices + "### Session (10:00)\n\nreal news\n"), {}))
    assert "real news" in prompts[0]
    assert "FLUSH_OK" not in prompts[0] and "FLUSH_ERROR" not in prompts[0]


# ── usage limit ───────────────────────────────────────────────────────


def test_a_usage_limit_stops_the_compile_and_counts_no_failure(kb, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_k: calls.append(1) or _completed(1, LIMIT_TEXT, "warning: x")
    )
    first = _daily(kb)
    second = kb / "daily" / "2026-12-02.md"
    second.write_text("### Session (10:00)\n\nmore", encoding="utf-8")

    assert asyncio.run(compiler.compile_logs([second, first], {})) == [False]
    assert len(calls) == 1
    assert "failed_daily" not in utils.load_state()


def test_a_usage_limit_stops_the_ingest_and_counts_no_failure(kb, monkeypatch, capsys) -> None:
    sources = kb / "drop"
    sources.mkdir()
    for name in ("a.md", "b.md"):
        (sources / name).write_text(f"# {name}", encoding="utf-8")
    group = utils.SourceGroup(id="docs", type="markdown", include=["x"])
    calls = []
    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_k: calls.append(1) or _completed(1, LIMIT_TEXT)
    )
    monkeypatch.setattr(ingest, "load_sources_config", lambda: [group])
    monkeypatch.setattr(ingest, "resolve_source_files", lambda _g: sorted(sources.iterdir()))
    monkeypatch.setattr(ingest, "regenerate_truth", lambda: None)
    monkeypatch.setattr(ingest, "list_wiki_articles", lambda: [])
    for name in ("clear_stop", "write_status"):
        monkeypatch.setattr(ingest.ingest_state, name, lambda **_k: None)
    monkeypatch.setattr(ingest.ingest_state, "should_stop", lambda: False)
    monkeypatch.setitem(
        __import__("sys").modules, "reindex",
        __import__("types").SimpleNamespace(reindex_articles=lambda force=False: (0, 0)),
    )

    with pytest.raises(SystemExit):
        ingest._run(argparse.Namespace(all=False, source=None, dry_run=False, verbose=False,
                                       file=None, local_call=False))

    assert len(calls) == 1
    assert "failed_sources" not in utils.load_state()
    assert LIMIT_TEXT in capsys.readouterr().err
