"""Tests for MCP server tool implementations.

We test the underlying `_build_*` helpers rather than spinning up a full
FastMCP stdio process — the FastMCP decorator layer is thin and adds no
logic worth testing, and stdio harnesses are brittle on Windows.
"""
from pathlib import Path

from scripts import mcp_server


def test_build_codebase_overview_returns_markdown():
    result = mcp_server._build_codebase_overview()
    assert isinstance(result, str)
    assert "PHP" in result
    assert "Twig" in result or "templates" in result.lower()
    assert "Stimulus" in result or "controllers" in result.lower()


def test_codebase_overview_mentions_unified_graph():
    result = mcp_server._build_codebase_overview()
    assert "Unified Graph" in result
    assert "Articles:" in result
    assert "Orphan articles" in result


def test_build_file_deps_for_real_controller():
    result = mcp_server._build_file_deps("src/Entity/User.php")
    assert isinstance(result, str)
    assert "User" in result
    # Should mention imports or classification
    assert "entity" in result.lower() or "imports" in result.lower()


def test_build_file_deps_for_missing_file():
    result = mcp_server._build_file_deps("src/Doesnt/Exist.php")
    assert isinstance(result, str)
    assert "not found" in result.lower() or "unknown" in result.lower()


def test_build_route_map_with_prefix():
    result = mcp_server._build_route_map("/api")
    assert isinstance(result, str)
    assert "/api" in result


def test_build_route_map_empty_prefix_returns_all():
    result = mcp_server._build_route_map("")
    assert isinstance(result, str)
    assert len(result) > 100  # non-trivial output


def test_build_stimulus_map_for_arena():
    result = mcp_server._build_stimulus_map("arena")
    assert isinstance(result, str)
    assert "arena" in result.lower()


def test_build_template_graph_for_specific_template():
    result = mcp_server._build_template_graph("arena/index.html.twig")
    assert isinstance(result, str)
    # Should reference extends or includes or stimulus
    assert "arena" in result.lower()


def test_build_hotspots_returns_ranked_list():
    result = mcp_server._build_hotspots(5)
    assert isinstance(result, str)
    assert "commits" in result.lower() or "score" in result.lower()


def test_build_trace_route_for_known_post_route():
    result = mcp_server._build_trace_route("POST", "/api/session/start")
    assert isinstance(result, str)
    assert "SessionApiController" in result
    # Trace from controller action — should include the action name `start`
    # somewhere and at least one downstream symbol
    assert "::start" in result


def test_build_trace_route_unknown_route_explains():
    result = mcp_server._build_trace_route("GET", "/does/not/exist/12345")
    assert isinstance(result, str)
    assert "not found" in result.lower() or "no route" in result.lower()


def test_build_trace_route_respects_max_depth():
    deep = mcp_server._build_trace_route("POST", "/api/session/start", max_depth=4)
    shallow = mcp_server._build_trace_route("POST", "/api/session/start", max_depth=1)
    # Shallow output should be strictly shorter (fewer rendered lines)
    assert len(shallow) < len(deep)


def test_build_impact_of_change_no_changes_explains():
    """When there's no diff vs the given ref, output must say so cleanly."""
    # An empty diff comes back from comparing HEAD against itself.
    result = mcp_server._build_impact_of_change(file=None, since_ref="HEAD..HEAD")
    assert isinstance(result, str)
    assert "no changes" in result.lower() or "nothing changed" in result.lower()


def test_build_impact_of_change_with_synthetic_changes(monkeypatch):
    """Verify the rendering pipeline end-to-end by injecting fake diff output."""
    # Pick a method we know exists in the call graph and seed a fake diff
    # whose line range falls inside that method.
    graph = mcp_server._cache.get_call_graph()
    target_id = "App\\Service\\Session\\AccessControlService::canAccess"
    target = graph["symbols"].get(target_id)
    assert target is not None, "expected canAccess to be in the call graph"

    fake_diff = (
        f"diff --git a/{target['file']} b/{target['file']}\n"
        f"--- a/{target['file']}\n"
        f"+++ b/{target['file']}\n"
        f"@@ -{target['line']},0 +{target['line']},1 @@\n"
        "+// dummy\n"
    )
    monkeypatch.setattr(mcp_server, "_run_git_diff", lambda *a, **kw: fake_diff)

    result = mcp_server._build_impact_of_change(file=None, since_ref="HEAD")
    assert "AccessControlService" in result
    # SessionApiController::start calls canAccess — should appear as an
    # upstream caller / affected route.
    assert "SessionApiController" in result


def test_parse_cache_uses_mtime_invalidation():
    """The ParseCache should return the same dict on two quick calls."""
    cache = mcp_server.ParseCache()
    a = cache.get_php_graph()
    b = cache.get_php_graph()
    # Same object reference — cache hit
    assert a is b


def test_a_view_that_lacks_a_locked_file_is_not_kept(tmp_path, monkeypatch):
    controllers = tmp_path / "src" / "Controller"
    controllers.mkdir(parents=True)
    for name in ("One", "Two"):
        (controllers / f"{name}Controller.php").write_text(
            f"<?php\nnamespace App\\Controller;\nclass {name}Controller {{\n"
            f"#[Route('/{name.lower()}')]\npublic function show() {{}}\n}}\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(mcp_server, "CODE_ROOT", tmp_path)
    cache = mcp_server.ParseCache()
    read_bytes = Path.read_bytes

    def read(path):
        if path.name == "TwoController.php":
            raise PermissionError("sharing violation")
        return read_bytes(path)

    def paths():
        return [route["path"] for route in cache.get_route_map()["routes"]]

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", read)
        assert paths() == ["/one"]
    assert paths() == ["/one", "/two"]


def test_build_explore_php_file_bundles_api_and_deps():
    """A file target returns API surface AND dependency view in one payload."""
    result = mcp_server._build_explore("src/Entity/User.php")
    assert isinstance(result, str)
    assert "User" in result
    # API-surface section (signatures) and deps section (imports/imported-by)
    assert "API surface" in result
    assert "Imported By" in result or "Imports" in result
    # Every file/route/class explore ends with the knowledge section
    assert "Related knowledge" in result


def test_build_explore_route_with_method_traces_call_chain():
    result = mcp_server._build_explore("POST /api/session/start")
    assert isinstance(result, str)
    assert "SessionApiController" in result
    assert "::start" in result
    # A route explore includes the call-tree trace
    assert "Call tree" in result or "Trace:" in result
    assert "Related knowledge" in result


def test_build_explore_bare_path_defaults_method():
    """A bare '/path' (no verb) still resolves to the route + controller."""
    result = mcp_server._build_explore("/api/session/start")
    assert isinstance(result, str)
    assert "SessionApiController" in result


def test_build_explore_twig_file_without_prefix():
    """A Twig path (with or without the templates/ prefix) resolves cleanly."""
    result = mcp_server._build_explore("arena/index.html.twig")
    assert isinstance(result, str)
    assert "arena" in result.lower()
    # Must NOT fall into the 'Template not found' error path
    assert "not found" not in result.lower()
    assert "Related knowledge" in result


def test_build_explore_fqcn_resolves_to_file():
    result = mcp_server._build_explore("App\\Service\\Session\\AccessControlService")
    assert isinstance(result, str)
    assert "AccessControlService" in result
    # Resolves to the class's file and shows its method surface
    assert "canAccess" in result
    assert "API surface" in result


def test_build_explore_bare_shortname_resolves():
    """A bare class short-name (no namespace) resolves when unambiguous."""
    result = mcp_server._build_explore("AccessControlService")
    assert isinstance(result, str)
    assert "AccessControlService" in result
    assert "canAccess" in result


def test_build_explore_unknown_target_explains_without_raising():
    result = mcp_server._build_explore("TotallyMadeUpThing1234567")
    assert isinstance(result, str)
    assert "could not" in result.lower() or "not found" in result.lower() or "no " in result.lower()


def test_build_explore_windows_backslash_path_is_a_file():
    """A Windows-style path must classify as a file, not a class (regression)."""
    result = mcp_server._build_explore("src\\Entity\\User.php")
    assert isinstance(result, str)
    assert "API surface" in result
    assert "No class or file found" not in result


def test_build_explore_route_verb_mismatch_rejected_cleanly():
    """GET on a POST-only route must be rejected up front, not shown as success."""
    result = mcp_server._build_explore("GET /api/session/start")
    assert isinstance(result, str)
    assert "does not handle" in result.lower()
    assert "POST" in result
    # Must NOT print a call-tree for a verb the route rejects
    assert "Call tree" not in result


def test_build_explore_method_symbol_missing_flags_it():
    """A typo'd ::method still shows the class but flags the missing method."""
    result = mcp_server._build_explore(
        "App\\Service\\Session\\AccessControlService::noSuchMethod9000"
    )
    assert isinstance(result, str)
    assert "not found on" in result.lower()
    assert "API surface" in result  # still shows the class


def test_build_explore_case_insensitive_class_name():
    """PHP class names are case-insensitive — a lowercased name still resolves."""
    result = mcp_server._build_explore("accesscontrolservice")
    assert isinstance(result, str)
    assert "AccessControlService" in result
    assert "canAccess" in result


def test_build_explore_header_names_detected_kind():
    """The header states which target kind was detected, for transparency."""
    result = mcp_server._build_explore("src/Entity/User.php")
    lowered = result.lower()
    assert "explore" in lowered
    assert "file" in lowered


def test_mcp_server_launches_without_import_error(tmp_path):
    """Regression: `python scripts/mcp_server.py` must not fail with
    ModuleNotFoundError when launched directly (the way Claude Code
    launches MCP servers).

    Pytest's `pythonpath = ["."]` config in pyproject.toml hides this bug
    from in-process tests by pre-populating sys.path. We spawn a clean
    subprocess with PYTHONPATH="" and cwd=tmp_path to guarantee the script
    cannot rely on inherited path configuration — it must bootstrap its own
    sys.path.

    If the bootstrap at the top of mcp_server.py works, the import chain
    succeeds, FastMCP enters its stdio loop, and the server exits cleanly
    when we close stdin.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    memory_compiler = Path(__file__).resolve().parent.parent
    script = memory_compiler / "scripts" / "mcp_server.py"
    assert script.exists(), f"mcp_server.py not found at {script}"

    # Scrub PYTHONPATH and run from an unrelated cwd so the only way imports
    # can succeed is via the script's own sys.path bootstrap.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = ""

    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(tmp_path),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
        )
    except subprocess.TimeoutExpired as e:
        # Timeout is a signal the server is alive in its stdio loop — treat
        # as success as long as no import error was logged before the timeout.
        stderr = (e.stderr or b"").decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        assert "ModuleNotFoundError" not in stderr, f"Import failed before timeout:\n{stderr}"
        return

    # If subprocess exited (stdin closed → FastMCP shutdown), stderr must be
    # clean of import errors regardless of exit code.
    assert "ModuleNotFoundError" not in result.stderr, (
        f"Direct script execution failed with import error:\n{result.stderr}"
    )
    assert "No module named 'scripts" not in result.stderr, (
        f"Direct script execution failed with import error:\n{result.stderr}"
    )


def test_unified_graph_cache_returns_nodes_and_edges():
    graph = mcp_server._cache.get_unified_graph()
    assert isinstance(graph, dict)
    assert "nodes" in graph
    assert "edges" in graph
    # Live project has both articles and code, so neither should be empty.
    article_nodes = [n for n in graph["nodes"] if n.startswith("article:")]
    file_nodes = [n for n in graph["nodes"] if n.startswith("file:")]
    assert len(article_nodes) > 0, "no article nodes in unified graph — knowledge_root path likely wrong"
    assert len(file_nodes) > 0, "no file nodes in unified graph — call graph likely empty"


def test_unified_graph_cache_is_memoized():
    g1 = mcp_server._cache.get_unified_graph()
    g2 = mcp_server._cache.get_unified_graph()
    assert g1 is g2  # second call returns the same dict object (cache hit)


def test_build_unified_neighbors_for_known_article():
    # Pick any article from the live KB — concepts/admin-audit-logging.md exists per the gitignore listing.
    result = mcp_server._build_unified_neighbors("article:concepts/admin-audit-logging", depth=1)
    assert isinstance(result, str)
    assert "admin-audit-logging" in result or "article" in result.lower()


def test_build_unified_neighbors_for_missing_node_returns_error():
    result = mcp_server._build_unified_neighbors("article:concepts/does-not-exist", depth=1)
    assert "not found" in result.lower()


def test_build_unified_neighbors_clamps_depth():
    # depth must be >= 1 and <= 3 — out-of-range silently clamps.
    result = mcp_server._build_unified_neighbors("article:concepts/admin-audit-logging", depth=99)
    assert isinstance(result, str)


def test_build_communities_returns_ranked_markdown():
    result = mcp_server._build_communities(min_size=3, top_n=5)
    assert isinstance(result, str)
    assert "Community" in result or "community" in result
    # Live KB has dozens of articles + hundreds of files — should find at least one cluster.
    assert "members" in result.lower() or "hub" in result.lower()


def test_build_find_community_for_known_node():
    # Pick an article that we know exists in the KB.
    result = mcp_server._build_find_community("article:concepts/admin-audit-logging")
    assert isinstance(result, str)
    # Either reports the community membership or "not in any community" — both are valid outputs.
    assert "admin-audit-logging" in result or "community" in result.lower() or "not in" in result.lower()


def test_build_find_community_for_missing_node():
    result = mcp_server._build_find_community("article:concepts/does-not-exist-anywhere")
    assert "not found" in result.lower() or "not in" in result.lower()


# --- get_file_api -----------------------------------------------------------

def test_slice_signature_keeps_route_placeholder_brace():
    # The ``{id}`` placeholder lives inside ``[...]`` and ``(...)`` — its brace
    # must NOT be mistaken for the body brace, or the signature truncates.
    text = (
        "#[Route('/user/{id}/status', methods: ['GET'])]\n"
        "public function status(int $id): JsonResponse\n"
        "{"
    )
    sig = mcp_server._slice_signature(text)
    assert sig == (
        "#[Route('/user/{id}/status', methods: ['GET'])] "
        "public function status(int $id): JsonResponse"
    )


def test_slice_signature_stops_at_abstract_semicolon():
    sig = mcp_server._slice_signature("public function foo(): void;")
    assert sig == "public function foo(): void"


def test_slice_signature_ignores_comment_braces_in_params():
    # A ``//`` comment inside the param list must not truncate the slice, even
    # if it carries a stray ``)`` or ``{`` (a real case in UsageCostService).
    text = (
        "public function __construct(\n"
        "    private readonly Foo $foo, // keep this ) { last\n"
        "    private readonly Bar $bar,\n"
        ") {"
    )
    sig = mcp_server._slice_signature(text)
    assert sig == (
        "public function __construct( private readonly Foo $foo, "
        "private readonly Bar $bar, )"
    )


def test_slice_signature_keeps_attribute_after_hash_guard():
    # ``#[Autowire(...)]`` on a promoted param is an attribute, not a comment.
    text = "public function __construct(#[Autowire('x')] Foo $foo): void {"
    sig = mcp_server._slice_signature(text)
    assert sig == "public function __construct(#[Autowire('x')] Foo $foo): void"


def test_slice_signature_ignores_js_template_literal_brace():
    text = "connect(value = `) {`) {"
    sig = mcp_server._slice_signature(text)
    assert sig == "connect(value = `) {`)"


def test_slice_signature_collapses_multiline_constructor():
    text = (
        "public function __construct(\n"
        "    private readonly Foo $foo,\n"
        "    private readonly Bar $bar,\n"
        ") {"
    )
    sig = mcp_server._slice_signature(text)
    assert sig == (
        "public function __construct( private readonly Foo $foo, "
        "private readonly Bar $bar, )"
    )


def test_build_file_api_lists_methods_without_bodies():
    from scripts.parsers import PROJECT_ROOT

    result = mcp_server._build_file_api("src/Entity/User.php")
    assert isinstance(result, str)
    assert "API surface" in result
    assert "Signatures only" in result
    assert "User" in result
    # Token-cheap property: the API surface must be far smaller than the source.
    source = (PROJECT_ROOT / "src/Entity/User.php").read_text(
        encoding="utf-8", errors="replace"
    )
    assert len(result) < len(source)


def test_build_file_api_missing_file():
    result = mcp_server._build_file_api("src/Doesnt/Exist.php")
    assert "No parsed API surface" in result


def test_build_file_api_twig_not_indexed():
    result = mcp_server._build_file_api("templates/arena/index.html.twig")
    assert "No parsed API surface" in result
