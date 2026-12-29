"""What the UserPromptSubmit hook sends, and that it always sends something.

Claude Code kills the hook at its timeout and drops the output, so "too slow"
and "one part broke" both used to look like "nothing to say".
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

HOOK_PATH = Path(__file__).parent.parent / "hooks" / "user-prompt-submit.py"


class _Exit(BaseException):
    """Stands in for ``os._exit``, which would take pytest down with it."""


@pytest.fixture
def hook(monkeypatch):
    spec = importlib.util.spec_from_file_location("user_prompt_submit_output", HOOK_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def leave(code):
        raise _Exit(code)

    monkeypatch.setattr(module.os, "_exit", leave)
    return module


@pytest.fixture
def servers(monkeypatch):
    """Fake MCP modules, so no index and no model is needed."""
    knowledge = types.ModuleType("scripts.knowledge_mcp_server")
    knowledge._search_knowledge_impl = lambda **_kw: [
        {"slug": "concepts/retry", "snippet": "why we retry", "metadata": {"type": "decision", "confidence": 0.9}},
    ]
    knowledge._search_codebase_impl = lambda **_kw: [{"path": "src/Retry.php:1-9", "symbols": "Retry"}]
    code = types.ModuleType("scripts.mcp_server")
    code._build_file_deps = lambda rel: f"deps of {rel}"
    code._build_trace_route = lambda method, path: f"trace of {path}"
    monkeypatch.setitem(sys.modules, "scripts.knowledge_mcp_server", knowledge)
    monkeypatch.setitem(sys.modules, "scripts.mcp_server", code)
    return types.SimpleNamespace(knowledge=knowledge, code=code)


def _run(hook, monkeypatch, capsys, prompt: str) -> dict:
    monkeypatch.setattr(hook.sys, "stdin", types.SimpleNamespace(read=lambda: json.dumps({"prompt": prompt})))
    with pytest.raises(_Exit):
        hook.main()
    return json.loads(capsys.readouterr().out)


def _context(output: dict) -> str:
    return output["hookSpecificOutput"]["additionalContext"]


def test_a_why_question_gets_articles_and_code(hook, servers, monkeypatch, capsys):
    output = _run(hook, monkeypatch, capsys, "Why do we retry failed messages?")
    assert "concepts/retry" in _context(output)
    assert "src/Retry.php" in _context(output)
    assert output["systemMessage"] == "[code-intel] auto-fetch: KB x1, related-code x1"


def test_the_real_modules_offer_what_the_hook_imports():
    """The hook swallows import errors, so a renamed function goes unnoticed:
    the knowledge section was once missing for exactly that reason."""
    from scripts import knowledge_mcp_server, mcp_server

    assert callable(knowledge_mcp_server._search_knowledge_impl)
    assert callable(knowledge_mcp_server._search_codebase_impl)
    assert callable(mcp_server._build_file_deps)
    assert callable(mcp_server._build_trace_route)


def test_a_broken_lookup_does_not_drop_the_others(hook, servers, monkeypatch, capsys, tmp_path):
    (tmp_path / "src").mkdir()
    for name in ("A", "B"):
        (tmp_path / "src" / f"{name}.php").write_text("<?php", encoding="utf-8")
    monkeypatch.setattr(hook, "PROJECT_ROOT", tmp_path)

    def deps(rel):
        if rel.endswith("A.php"):
            raise RuntimeError("parser failed")
        return f"deps of {rel}"

    servers.code._build_file_deps = deps
    context = _context(_run(hook, monkeypatch, capsys, "Look at src/A.php and src/B.php"))
    assert "deps of src/B.php" in context
    assert "src/Retry.php" in context


def test_plain_talk_costs_no_import(hook, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "scripts.knowledge_mcp_server", None)  # import would raise
    assert _context(_run(hook, monkeypatch, capsys, "thanks, looks good")) == ""


def test_at_the_deadline_the_finished_part_is_sent(hook, capsys):
    found = hook._Collected()
    found.code.append("### `src/A.php`\ndeps")
    found.fired.append("deps x1")
    with pytest.raises(_Exit):
        found.emit()
    assert "deps" in _context(json.loads(capsys.readouterr().out))


def test_only_the_question_of_a_long_paste_is_searched(hook):
    prompt = "why does this fail?" + "x" * 50_000 + "please fix it"
    query = hook._query_text(prompt)
    assert query.startswith("why does this fail?") and query.endswith("please fix it")
    assert len(query) <= hook.MAX_QUERY_HEAD_CHARS + hook.MAX_QUERY_TAIL_CHARS + 1
    assert hook._query_text("short") == "short"


def test_a_stack_trace_does_not_walk_the_project_hundreds_of_times(hook, monkeypatch, tmp_path):
    monkeypatch.setattr(hook, "PROJECT_ROOT", tmp_path)
    walks: list[str] = []
    monkeypatch.setattr(hook, "_glob_first", lambda pattern: walks.append(pattern))
    assert hook._resolve_files(" ".join(f"Missing{i}.php Missing{i}Service" for i in range(300))) == []
    assert len(walks) <= hook.MAX_FILES * 4
