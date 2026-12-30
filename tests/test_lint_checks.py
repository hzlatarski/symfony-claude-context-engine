"""Lint checks that read the whole knowledge base."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import pytest

import crosslink
import dedup
import lint
import utils


@pytest.fixture
def kb(tmp_path, monkeypatch):
    (tmp_path / "concepts").mkdir()
    for module in (lint, utils):
        monkeypatch.setattr(module, "KNOWLEDGE_DIR", tmp_path)
    monkeypatch.setattr(utils, "CONCEPTS_DIR", tmp_path / "concepts")
    monkeypatch.setattr(utils, "CONNECTIONS_DIR", tmp_path / "connections")
    monkeypatch.setattr(utils, "QA_DIR", tmp_path / "qa")
    monkeypatch.setattr(utils, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(utils, "SOURCES_FILE", tmp_path / "sources.yaml")
    monkeypatch.setattr(utils, "CONTRADICTIONS_FILE", tmp_path / "contradictions.json")

    def write(name: str, text: str) -> None:
        (tmp_path / "concepts" / f"{name}.md").write_text(text, encoding="utf-8")

    return SimpleNamespace(root=tmp_path, write=write)


def test_only_a_link_from_another_article_saves_an_orphan(kb) -> None:
    kb.write("hub", "[[concepts/linked]]{depends_on}")
    kb.write("linked", "text")
    kb.write("selfish", "[[concepts/selfish]]")
    kb.write("disabled", "text")
    kb.write("other", "<!-- BROKEN-LINK: [[concepts/disabled]] -->")

    orphans = {issue["file"].replace("\\", "/") for issue in lint.check_orphan_pages()}

    assert orphans == {
        "concepts/hub.md", "concepts/selfish.md", "concepts/disabled.md", "concepts/other.md",
    }


def test_source_anchor_of_an_ingested_file_is_not_broken(kb) -> None:
    """``sources/<group>/<file>`` is a name, not a path. Reported as broken, it
    made ``lint --fix`` comment out thousands of valid anchors."""
    utils.update_state(lambda s: s["ingested_sources"].update({"docs/known.md": {}}))
    kb.write("a", "x [src:sources/docs/known.md] y [src:sources/docs/unknown.md]")
    kb.write("b", "<!-- BROKEN-SRC: [src:sources/docs/gone.md] --> [src:sources/docs/known.md]")

    broken = [i["broken_anchor"] for i in lint.check_source_anchors() if i["severity"] == "error"]

    assert broken == ["sources/docs/unknown.md"]


def test_edited_article_is_read_again(kb) -> None:
    kb.write("a", "first")
    path = kb.root / "concepts" / "a.md"
    assert lint._read(path) == "first"
    kb.write("a", "second one")
    assert lint._read(path) == "second one"


def _fake_llm(monkeypatch, answer: str) -> list[str]:
    prompts: list[str] = []

    class TextBlock:
        text = answer

    class AssistantMessage:
        content = [TextBlock()]

    async def query(prompt, options):
        prompts.append(prompt)
        yield AssistantMessage()

    monkeypatch.setitem(sys.modules, "claude_agent_sdk", SimpleNamespace(
        AssistantMessage=AssistantMessage, TextBlock=TextBlock, query=query,
        ClaudeAgentOptions=lambda **kwargs: kwargs, ResultMessage=object,
    ))
    return prompts


def test_quarantine_is_judged_again_with_the_article_text(kb, monkeypatch) -> None:
    kb.write("still-wrong", "CLAIM ONE")
    kb.write("fixed-now", "CLAIM TWO")
    utils.save_contradictions({"concepts/still-wrong", "concepts/fixed-now"}, kb.root / "contradictions.json")
    monkeypatch.setattr(lint, "load_contradictions",
                        lambda: utils.load_contradictions(kb.root / "contradictions.json"))
    monkeypatch.setattr(lint, "save_contradictions",
                        lambda slugs: utils.save_contradictions(slugs, kb.root / "contradictions.json"))
    prompts = _fake_llm(monkeypatch, "INCONSISTENCY: [concepts/still-wrong] - differs")

    asyncio.run(lint.check_contradictions())

    assert "CLAIM ONE" in prompts[0] and "CLAIM TWO" in prompts[0]
    assert lint.load_contradictions() == {"concepts/still-wrong"}

    monkeypatch.setattr(lint, "QUARANTINE_REVIEW_CHARS", 3)
    _fake_llm(monkeypatch, "NO_ISSUES")
    asyncio.run(lint.check_contradictions())
    assert lint.load_contradictions() == {"concepts/still-wrong"}, "an unread article was released"

    monkeypatch.setattr(lint, "QUARANTINE_REVIEW_CHARS", 150_000)
    _fake_llm(monkeypatch, "")
    issues = asyncio.run(lint.check_contradictions())
    assert issues[0]["severity"] == "error"
    assert lint.load_contradictions() == {"concepts/still-wrong"}, "no answer released the quarantine"


def test_duplicate_check_samples_a_long_source_to_its_end() -> None:
    text = "\n\n".join(f"part {n} " + "x" * 890 for n in range(100))

    chunks = dedup._chunk_for_query(text)

    assert len(chunks) == dedup.MAX_QUERY_CHUNKS
    assert chunks[0].startswith("part 0 ")
    assert chunks[-1].startswith("part 99 ")


def test_masking_keeps_length_and_lines() -> None:
    body = "a `code` b\n```\nblock\nof code\n```\n[[concepts/x]] end"

    masked = crosslink.mask_non_prose(body)

    assert [len(line) for line in masked.split("\n")] == [len(line) for line in body.split("\n")]
    assert "code" not in masked and "concepts" not in masked
    assert masked.endswith(" end")


def test_atomic_write_waits_for_a_reader(tmp_path, monkeypatch) -> None:
    target = tmp_path / "f.txt"
    real_replace = utils.os.replace
    failures = iter([True, True, False])

    def busy(source, destination):
        if next(failures):
            raise PermissionError("in use")
        real_replace(source, destination)

    monkeypatch.setattr(utils.os, "replace", busy)
    monkeypatch.setattr(utils.time, "sleep", lambda _s: None)

    utils.atomic_write_text(target, "text")

    assert target.read_text(encoding="utf-8") == "text"
    assert list(tmp_path.iterdir()) == [target]


def test_quarantined_slug_cannot_leave_the_wiki(kb) -> None:
    secret = kb.root.parent / "secret.md"
    secret.write_text("private", encoding="utf-8")
    kb.write("a", "text of a")

    text, covered = lint._quarantined_for_review({"concepts/a", "concepts/../../secret", "../secret"})

    assert "text of a" in text and "private" not in text
    assert covered == {"concepts/a", "concepts/../../secret", "../secret"}, "a malformed flag is dropped"


@pytest.mark.parametrize("answer", [
    "I cannot help with that.",
    "Contradiction between concepts/a and concepts/b",
    "CONTRADICTION: [a] vs [b] - names without a folder",
])
def test_an_answer_that_judges_nothing_keeps_the_quarantine(answer, kb, monkeypatch) -> None:
    kb.write("a", "CLAIM")
    saved = []
    monkeypatch.setattr(lint, "load_contradictions", lambda: {"concepts/a"})
    monkeypatch.setattr(lint, "save_contradictions", saved.append)
    _fake_llm(monkeypatch, answer)

    issues = asyncio.run(lint.check_contradictions())

    assert issues
    assert saved in ([], [{"concepts/a"}])


def test_a_link_cannot_lead_out_of_the_wiki(kb, monkeypatch) -> None:
    """``lint --fix`` writes to the files that links name."""
    import lint_fixes

    outside = kb.root.parent / "notes.md"
    outside.write_text("mine\n", encoding="utf-8")
    link = "concepts/../../notes"
    kb.write("a", f"see [[{link}]]")
    monkeypatch.setattr(lint_fixes, "KNOWLEDGE_DIR", kb.root)

    assert [issue["broken_target"] for issue in lint.check_broken_links()] == [link]
    assert lint.check_missing_backlinks() == []
    assert lint_fixes.fix_missing_backlink({"source_slug": "concepts/a", "target_slug": link}) is False
    assert outside.read_text(encoding="utf-8") == "mine\n"


def test_a_repair_keeps_the_line_ends(tmp_path) -> None:
    for content in (b"a\r\nb\r\n", b"a\nb\n"):
        path = tmp_path / "article.md"
        path.write_bytes(content)
        utils.rewrite_text(path, path.read_text(encoding="utf-8").replace("a", "c"))
        assert path.read_bytes() == content.replace(b"a", b"c")
