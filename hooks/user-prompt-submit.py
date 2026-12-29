"""UserPromptSubmit hook — auto-inject code-intel context for code tasks.

This is the "per-task" context layer (the SessionStart hook is "per-session").
When the user's prompt names a concrete code entity — a file path, a Symfony
route, a PascalCase class, or a Stimulus controller — this hook resolves it and
runs the matching code-intel builder (file deps / route trace / template graph),
then injects the result as additional context. Claude gets "what depends on this
file before I edit it" *without having to decide to fetch it*.

Design constraints (in priority order):
  1. NEVER block or break a turn. Any failure → empty context, exit 0.
  2. Zero cost on conversational prompts. The expensive import (mcp_server, which
     parses the PHP/Twig/call graphs) only happens if regex matched an entity.
  3. Bounded latency. Cap resolved entities and the text used as a query; the
     in-process cache is warmed once and reused across the few builder calls in
     this single hook process. Claude Code kills the hook at its timeout and
     drops everything, so at SOFT_DEADLINE_S it sends what is ready instead.

Wired in .claude/settings.json:
    "UserPromptSubmit": [{
        "matcher": "",
        "hooks": [{"type": "command",
                   "command": "cd .claude/memory-compiler && unset VIRTUAL_ENV && PATH=... uv run python hooks/user-prompt-submit.py",
                   "timeout": 12}]
    }]
"""

import json
import os
import re
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # .../memory-compiler
PROJECT_ROOT = ROOT.parent.parent                      # repo root
# Same slug as install.py / session-start.py, so the MCP names below match
# the servers actually registered for this project (AiTutor → aitutor).
PROJECT_SLUG = re.sub(r"[^a-z0-9]+", "-", PROJECT_ROOT.name.lower()).strip("-") or "project"

# Caps — keep total work bounded so we never add more than ~1-2s on a code task.
MAX_FILES = 3
MAX_ROUTES = 2
MAX_SECTION_CHARS = 1_600
MAX_TOTAL_CHARS = 9_000
MAX_CODEBASE_HITS = 3
MAX_KB_HITS = 4
# A prompt can carry a pasted log. Embedding thousands of tokens takes seconds
# and blurs the question, which people write at the start or the end.
MAX_QUERY_HEAD_CHARS = 1_000
MAX_QUERY_TAIL_CHARS = 500
# Below the 12 s hook timeout that install.py writes, with room for the
# interpreter start that happened before this file ran.
SOFT_DEADLINE_S = 9.0

# Conceptual-question triggers. When the prompt has NO concrete code entity but
# DOES read like a why/decision/how question, we run a KB search so the curated
# knowledge base is surfaced automatically — the gap where the code-entity
# regexes match nothing and the agent would otherwise never see the KB.
#
# Stems use ``\w*`` so derivatives fire too (reason→reasons/reasoning,
# strateg→strategy/strategic, architect→architecture) — a plain trailing ``\b``
# silently killed every plural/derivative. Bare domain nouns (grading, scenario,
# persona, pricing) are deliberately NOT triggers: they're everyday nouns in
# this codebase and would fire the ~1.5s KB load on ordinary mechanical prompts
# ("improve the grading UI", "bump the persona image size"). We trigger on
# genuine question/decision language instead.
_CONCEPTUAL_RE = re.compile(
    r"\b(?:"
    r"why|reason\w*|rational\w*|purpose|"
    r"decision\w*|decid\w*|"
    r"architect\w*|approach\w*|trade-?off\w*|convention\w*|prefer\w*|strateg\w*|"
    r"how (?:does|do we|is|are|should|did)|"
    r"we (?:discussed|decided|agreed)|the decision|"
    r"what.?s the (?:point|purpose|reason)"
    r")\b",
    re.IGNORECASE,
)


def _looks_conceptual(prompt: str) -> bool:
    return bool(_CONCEPTUAL_RE.search(prompt))


# Code-work triggers. Imperative "change/find code" prompts frequently name NO
# concrete entity (no *.php path, no PascalCase class, no ``VERB /route``), so
# the entity regexes above miss them and the agent gets zero code context —
# then falls back to blind Grep/Read. We fire the semantic codebase search on
# strong structural *verbs* and *locators* only. Deliberately EXCLUDED, to keep
# the ~1.3s search off trivial edits (mirroring _CONCEPTUAL_RE's caution):
# trivial-edit verbs (fix/patch/rename/add/tweak) and bare domain nouns
# (controller/service/route/endpoint). "Fix the typo" must stay cheap; a
# named file/class already routes through the entity regexes above.
_CODE_INTENT_RE = re.compile(
    r"\b(?:"
    r"implement\w*|refactor\w*|debug\w*|"
    r"where(?:'s| is| are| does| do)|find the|locate\b|"
    r"which (?:file|class|service|method|controller|function|handler)|"
    r"call ?(?:site|chain|graph)|blast[ -]?radius|what (?:calls|uses|depends on)"
    r")\b",
    re.IGNORECASE,
)


def _looks_codey(prompt: str) -> bool:
    return bool(_CODE_INTENT_RE.search(prompt))

# Hook disable mechanism, mirroring the other memory-compiler hooks.
_disabled = os.environ.get("MEMORY_COMPILER_DISABLED_HOOKS", "").lower().split(",")
if "all" in _disabled or "user-prompt-submit" in _disabled:
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit", "additionalContext": ""}}))
    sys.exit(0)


_emit_lock = threading.Lock()


def _emit(context: str, system_message: str = "") -> None:
    """Emit the hook result.

    ``additionalContext`` is injected into Claude's context (the user does not
    see it). ``systemMessage`` is rendered to the *user* in the terminal — we
    use it for a short "what was auto-fetched" marker so the retrieval is
    visible instead of silent.
    """
    out: dict = {"hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit",
        "additionalContext": context,
    }}
    if system_message:
        out["systemMessage"] = system_message
    # Never released: the main path and the deadline timer can both get here,
    # and only the first may write. os._exit skips the teardown of Chroma and
    # ONNX threads, which has nothing left to save in this read-only process.
    _emit_lock.acquire()
    print(json.dumps(out), flush=True)
    os._exit(0)


def _bullet_count(section: str) -> int:
    """Number of ``- `` list items in a rendered section (for the marker)."""
    return sum(1 for ln in section.splitlines() if ln.startswith("- "))


# -----------------------------------------------------------------------------
# Entity extraction (cheap — pure regex, runs on every prompt)
# -----------------------------------------------------------------------------

# Symfony class suffixes worth resolving to a source file.
_CLASS_SUFFIXES = (
    "Controller", "Service", "Repository", "Subscriber", "Manager",
    "Builder", "Resolver", "Voter", "Handler", "Composer", "Provider",
    "Processor", "Factory", "Listener", "Command",
)

_PATH_RE = re.compile(r"[A-Za-z0-9_./\\-]+\.(?:php|twig|js)\b")
_ROUTE_RE = re.compile(r"\b(GET|POST|PUT|DELETE|PATCH)\s+(/[A-Za-z0-9/_{}.-]*)")
_CLASS_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9]+(?:" + "|".join(_CLASS_SUFFIXES) + r"))\b"
)


def _glob_first(pattern: str) -> Path | None:
    """Return the first existing match for a glob under PROJECT_ROOT, or None."""
    try:
        for match in PROJECT_ROOT.glob(pattern):
            if match.is_file():
                return match
    except OSError:
        return None
    return None


def _to_rel(path: Path) -> str | None:
    """Repo-relative, forward-slashed path — the key the builders expect."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return None


def _resolve_files(prompt: str) -> list[str]:
    """Resolve file paths + class/controller names mentioned in the prompt to
    existing repo-relative paths. Order-preserving, deduplicated."""
    rels: list[str] = []
    seen: set[str] = set()
    seen_names: set[str] = set()

    def add(rel: str | None) -> None:
        if rel and rel not in seen:
            seen.add(rel)
            rels.append(rel)

    # 1. Explicit paths with a known extension.
    for raw in dict.fromkeys(_PATH_RE.findall(prompt)):
        if len(rels) >= MAX_FILES or len(seen_names) >= MAX_FILES * 4:
            break  # a pasted stack trace names hundreds; each miss walks src/
        seen_names.add(raw)
        token = raw.replace("\\", "/").lstrip("./")
        if token.endswith(".js") and not token.endswith("_controller.js"):
            continue  # only Stimulus controllers are in the JS graph
        candidate = PROJECT_ROOT / token
        if candidate.is_file():
            add(_to_rel(candidate))
            continue
        # Bare filename → glob it into place.
        name = Path(token).name
        if token.endswith(".php"):
            add(_to_rel(_glob_first(f"src/**/{name}") or Path("/nonexistent")))
        elif token.endswith(".twig"):
            add(_to_rel(_glob_first(f"templates/**/{name}") or Path("/nonexistent")))
        elif token.endswith("_controller.js"):
            add(_to_rel(_glob_first(f"assets/controllers/{name}") or Path("/nonexistent")))

    # 2. PascalCase Symfony classes → src/**/<Class>.php
    for cls in dict.fromkeys(_CLASS_RE.findall(prompt)):
        if len(rels) >= MAX_FILES or len(seen_names) >= MAX_FILES * 4:
            break
        seen_names.add(cls)
        hit = _glob_first(f"src/**/{cls}.php")
        if hit:
            add(_to_rel(hit))

    return rels[:MAX_FILES]


def _resolve_routes(prompt: str) -> list[tuple[str, str]]:
    routes: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for method, path in _ROUTE_RE.findall(prompt):
        key = (method.upper(), path)
        if key not in seen:
            seen.add(key)
            routes.append(key)
    return routes[:MAX_ROUTES]


def _query_text(prompt: str) -> str:
    """The part of the prompt used as a search query: its start and its end."""
    if len(prompt) <= MAX_QUERY_HEAD_CHARS + MAX_QUERY_TAIL_CHARS:
        return prompt
    return f"{prompt[:MAX_QUERY_HEAD_CHARS]}\n{prompt[-MAX_QUERY_TAIL_CHARS:]}"


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + "\n…(truncated)"


# -----------------------------------------------------------------------------
# Section builders (each self-contained + failure-isolated — one broken section
# must never suppress the others or break the turn).
# -----------------------------------------------------------------------------

def _kb_section(prompt: str) -> str:
    """Top curated-KB matches for a conceptual prompt (hybrid BM25+vector).

    Uses the same `_search_knowledge_impl` the MCP tool exposes.
    """
    try:
        from scripts.knowledge_mcp_server import _search_knowledge_impl
        hits = _search_knowledge_impl(query=prompt, limit=MAX_KB_HITS, mode="hybrid")
    except Exception:
        return ""
    if not hits:
        return ""
    lines = [
        "## Auto-fetched knowledge base",
        "",
        "Your prompt reads like a why/decision/how question. Top matches from the "
        "curated KB — call `get_article(slug)` for the full body, or "
        "`search_knowledge` for more/filtered results:",
        "",
    ]
    for h in hits:
        slug = h.get("slug")
        snippet = (h.get("snippet") or "").replace("\n", " ")
        md = h.get("metadata") or {}
        mtype = md.get("type")
        conf = md.get("confidence")
        meta = f" _(type={mtype}, conf={conf})_" if mtype else ""
        lines.append(f"- **{slug}**{meta} — {snippet}")
    return "\n".join(lines)


def _codebase_section(prompt: str, exclude_rels: set[str]) -> str:
    """Semantically-related code chunks not already named in the prompt.

    Exclusion and dedup are by **basename**: the codebase index can key the
    same file under both a repo-relative path and a bare filename (a Windows
    drive-letter-case fallback in index_codebase), so `src/Foo.php` and
    `Foo.php` are the same hit — comparing full paths would leak the named
    file back in and let duplicates crowd out the slots. Over-fetch generously
    since the prompt usually names the most-similar file itself.
    """
    exclude_names = {r.rsplit("/", 1)[-1] for r in exclude_rels}
    try:
        from scripts.knowledge_mcp_server import _search_codebase_impl
        hits = _search_codebase_impl(query=prompt, limit=MAX_CODEBASE_HITS * 2 + len(exclude_rels) + 2)
    except Exception:
        return ""
    rows = []
    seen_base: set[str] = set()
    for h in hits:
        rel = (h.get("path") or "").split(":")[0]
        # Skip indexed copies living in sibling worktrees / vendor — they're
        # duplicates of real src files and pure noise in a "related code" list.
        if ".worktrees/" in rel or rel.startswith("vendor/"):
            continue
        base = rel.rsplit("/", 1)[-1]
        if not base or base in exclude_names or base in seen_base:
            continue
        seen_base.add(base)
        rows.append(h)
        if len(rows) >= MAX_CODEBASE_HITS:
            break
    if not rows:
        return ""
    lines = [
        "## Auto-fetched related code",
        "",
        "Semantically-related code the dependency graph does not directly link:",
        "",
    ]
    for h in rows:
        sym = f" — {h['symbols']}" if h.get("symbols") else ""
        lines.append(f"- `{h.get('path')}`{sym}")
    return "\n".join(lines)


class _Collected:
    """Sections gathered so far. ``emit`` may run at any moment, from the main
    path when all is done or from the deadline timer with what is ready."""

    def __init__(self) -> None:
        self.code: list[str] = []
        self.search: list[str] = []
        self.fired: list[str] = []

    def emit(self) -> None:
        sections = self.code + self.search
        if not sections:
            _emit("")
        # Visible marker (systemMessage → shown to the user; additionalContext
        # is not). Pure ASCII — a Unicode marker (emoji / × / →) risks a cp1252
        # render fault on Windows terminals, which would defeat the whole point
        # of a visible line.
        marker = "[code-intel] auto-fetch: " + ", ".join(self.fired)
        header = (
            "## Auto-fetched context\n\n"
            "Pulled automatically from the memory-compiler MCP servers so you don't "
            f"re-derive it: `{PROJECT_SLUG}-code-intel` for *what connects to what* "
            f"(dependencies, routes, call chains) and `{PROJECT_SLUG}-knowledge` for *why it "
            "was built this way* (curated articles). Treat the code structure as "
            "ground truth. For anything not shown — deeper chains, template "
            "inheritance, full articles — unlock and call the MCP tools "
            "(`get_file_deps`, `trace_route`, `impact_of_change`, `get_article`, "
            "`search_knowledge`).\n\n"
        )
        _emit(_clip(header + "\n\n".join(sections), MAX_TOTAL_CHARS), marker)


def _collect_code(found: _Collected, files: list[str], routes: list[tuple[str, str]]) -> None:
    """Structure from the code graph for the named files and routes."""
    from scripts.mcp_server import _build_file_deps, _build_trace_route

    miss_markers = ("not found", "Unknown file type", "No route found")

    def collect(build, args: tuple[str, ...], heading: str) -> int:
        try:
            out = build(*args)
        except Exception:
            return 0  # one broken lookup must not drop the others
        if not out or any(marker in out for marker in miss_markers):
            return 0
        found.code.append(f"### {heading}\n{_clip(out, MAX_SECTION_CHARS)}")
        return 1

    n_deps = sum(collect(_build_file_deps, (rel,), f"`{rel}`") for rel in files)
    if n_deps:
        found.fired.append(f"deps x{n_deps}")
    n_trace = sum(
        collect(_build_trace_route, route, f"Route trace: {' '.join(route)}") for route in routes
    )
    if n_trace:
        found.fired.append(f"route-trace x{n_trace}")


def main() -> None:
    # 1. Read the prompt (stdin JSON). Failure → no-op.
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        payload = {}
    prompt = payload.get("prompt") if isinstance(payload, dict) else None
    if not isinstance(prompt, str) or not prompt.strip():
        _emit("")

    found = _Collected()
    deadline = threading.Timer(SOFT_DEADLINE_S, found.emit)
    deadline.daemon = True
    deadline.start()

    # 2. Cheap entity extraction + conceptual sniff. If nothing at all matched,
    #    exit before any costly import — conversational prompts pay only regex.
    files = _resolve_files(prompt)
    routes = _resolve_routes(prompt)
    conceptual = _looks_conceptual(prompt)
    codey = _looks_codey(prompt)
    if not files and not routes and not conceptual and not codey:
        _emit("")

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    # 3. Code-intel sections. Failure-isolated so a parse error here still lets
    #    the search sections below run.
    if files or routes:
        try:
            _collect_code(found, files, routes)
        except Exception:
            pass

    # 4. Search sections (curated KB + semantically-related code). These load
    #    Chroma once; both share the import cost. Related-code also fires on
    #    conceptual/code-work prompts (not only when a file is named) so ordinary
    #    "fix/where-is/how-does" questions surface code, not just the KB.
    query = _query_text(prompt)
    if conceptual:
        section = _kb_section(query)
        if section:
            found.search.append(_clip(section, MAX_SECTION_CHARS))
            found.fired.append(f"KB x{_bullet_count(section)}")
    if files or conceptual or codey:
        section = _codebase_section(query, set(files))
        if section:
            found.search.append(_clip(section, MAX_SECTION_CHARS))
            found.fired.append(f"related-code x{_bullet_count(section)}")

    found.emit()


if __name__ == "__main__":
    main()
