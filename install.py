#!/usr/bin/env python3
"""
One-command installer for Claude Context Engine — Symfony Edition.

Usage (from inside the cloned repo):
    uv run python install.py

Full one-liner clone + install:
    git clone https://github.com/hzlatarski/symfony-claude-context-engine.git .claude/memory-compiler
    uv run --directory .claude/memory-compiler python install.py

After an upgrade, to refresh only the registrations (steps 1, 2 and the
CLAUDE.md section; no model run, no indexing, safe to repeat):
    uv run --directory .claude/memory-compiler python install.py --config-only

What it does:
    1. Merges Claude Code hooks  →  .claude/settings.json
    2. Registers MCP servers     →  ~/.claude.json  (User scope, per-project slug)
    3. Copies sources.yaml.example → sources.yaml  (if not already present)
    4. Asks about memory symlink   →  links .claude/memory/ to your Claude memory dir
    5. Runs initial ingest + ChromaDB vector reindex (articles + daily + codebase)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Force UTF-8 on stdout/stderr so the Unicode box-drawing chars and ANSI
# sequences below render on Windows consoles whose default codepage is cp1252
# (default in cmd.exe/PowerShell). Without this the very first print() crashes
# with UnicodeEncodeError before the user even sees an error message.
for _stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(_stream, "reconfigure", None)
    if reconfigure is not None:
        try:
            reconfigure(encoding="utf-8")
        except Exception:
            pass

# ── Path anchors ──────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent      # .claude/memory-compiler/
CLAUDE_DIR = HERE.parent                    # .claude/
PROJECT_ROOT = HERE.parent.parent           # your Symfony project root

# ── Hook config ───────────────────────────────────────────────────────────────
# (event, script, timeout). The full shell command is built at install time by
# ``_build_hooks()`` so it can bake in an absolute uv location — see
# ``_uv_hook_prefix()`` for why a bare ``uv`` is never safe to emit.
_HOOK_SPECS: tuple[tuple[str, str, int], ...] = (
    ("SessionStart",     "hooks/session-start.py",      15),
    # Ships in every install but went unregistered until 2026-07-26, so the
    # auto-injection feature was simply absent wherever nobody wired it by
    # hand — 4 of 7 projects. If the hook file ships, the installer registers it.
    ("UserPromptSubmit", "hooks/user-prompt-submit.py", 12),
    ("PreCompact",       "hooks/pre-compact.py",        10),
    ("SessionEnd",       "hooks/session-end.py",        10),
    ("PostToolUse",      "hooks/post-tool-use.py",       5),
)

# ── MCP server config ─────────────────────────────────────────────────────────
# The VS Code Claude Code extension reads user-scope MCP servers from
# ~/.claude.json (top-level "mcpServers" object) — NOT project-root .mcp.json,
# which is a CLI-only convention. So the installer registers per-project
# entries there using absolute paths + a project slug derived from the folder
# name. Example keys: aitutor-code-intel, aitutor-knowledge.
_MCP_SUFFIXES: dict[str, str] = {
    "code-intel": "scripts/mcp_server.py",            # Symfony parser surface
    "knowledge":  "scripts/knowledge_mcp_server.py",  # Knowledge retrieval surface
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def _h1(msg: str) -> None:
    print(f"\n\033[1;34m▶ {msg}\033[0m")

def _ok(msg: str) -> None:
    print(f"  \033[32m✓\033[0m {msg}")

def _skip(msg: str) -> None:
    print(f"  \033[33m–\033[0m {msg}  (already present — skipped)")

def _warn(msg: str) -> None:
    print(f"  \033[33m!\033[0m {msg}")

def _fail(msg: str) -> None:
    print(f"  \033[31m✗\033[0m {msg}")

def _ask(prompt: str, default: str = "") -> str:
    """Prompt user for input; return default on empty enter."""
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"  \033[36m?\033[0m {prompt}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    return answer if answer else default

def _confirm(prompt: str, default: bool = True) -> bool:
    """Ask a yes/no question."""
    suffix = " [Y/n]" if default else " [y/N]"
    try:
        answer = input(f"  \033[36m?\033[0m {prompt}{suffix}: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    if answer in ("y", "yes"):
        return True
    if answer in ("n", "no"):
        return False
    return default


# ── Step 1: merge hooks ───────────────────────────────────────────────────────
def _read_json_object(path: Path) -> dict:
    """The JSON object in ``path``; ``{}`` if there is no file.

    Anything else stops the install. These files hold the user's permissions,
    hooks and sign-in state, so "could not read it, start fresh" would destroy
    them over one stray comma.
    """
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        _fail(f"{path} could not be read as JSON: {exc}")
        _warn("Nothing was changed in it. Fix the file, then run the installer again.")
        sys.exit(1)
    if not isinstance(data, dict):
        _fail(f"{path} does not hold a JSON object. Nothing was changed in it.")
        sys.exit(1)
    return data


def _write_json(path: Path, data: dict) -> None:
    """Replace ``path`` in one step: Claude Code may be reading it right now."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            json.dump(data, tmp, indent=2, ensure_ascii=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def merge_settings_json() -> None:
    _h1("Merging hooks → .claude/settings.json")
    path = CLAUDE_DIR / "settings.json"

    data = _read_json_object(path)
    hooks = data.setdefault("hooks", {})
    if not isinstance(hooks, dict):
        _fail(f'"hooks" in {path} is not an object. Nothing was changed in it.')
        sys.exit(1)

    built = _build_hooks()
    added = repaired = 0
    for event, script, _timeout in _HOOK_SPECS:
        entries = built[event]
        bucket = hooks.setdefault(event, [])
        our_cmd: str = entries[0]["hooks"][0]["command"]

        existing = next(
            (h for entry in bucket for h in _inner_hooks(entry)
             if _is_our_hook(h["command"], script)),
            None,
        )
        if existing is None:
            bucket.extend(entries)
            added += 1
        elif existing["command"] != our_cmd and (
            _is_broken_uv_command(existing["command"])
            or _is_former_command(existing["command"], script)
        ):
            # Repair ONLY what is known to be broken, or was written by an
            # older version of this installer word for word. Matching on the
            # whole command string (the original behaviour) treated a stale
            # command as a different hook, so a re-run left it broken — how
            # three projects ended up with dead bare-uv hooks. But rewriting
            # *any* difference would instead destroy deliberate customisation
            # (added env vars, wrappers, redirection). See _uv_hook_prefix().
            existing["command"] = our_cmd
            repaired += 1

    rel = path.relative_to(PROJECT_ROOT)
    if added or repaired:
        _write_json(path, data)
    if added:
        _ok(f"Added {added} hook(s) to {rel}")
    if repaired:
        _ok(f"Repaired {repaired} stale hook command(s) in {rel}")
    if not added and not repaired:
        _skip(f"Hooks already present in {rel}")


# ── Step 2: register MCP servers at User scope ───────────────────────────────
def merge_mcp_json() -> None:
    _h1("Registering MCP servers → ~/.claude.json (User scope)")

    claude_json = Path.home() / ".claude.json"
    if not claude_json.exists():
        _fail(f"{claude_json} not found — open Claude Code once to initialize it, then re-run.")
        return

    slug = _project_slug(PROJECT_ROOT.name)
    entries = {f"{slug}-{suffix}": _mcp_entry(script) for suffix, script in _MCP_SUFFIXES.items()}

    data = _read_json_object(claude_json)
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        _fail(f'"mcpServers" in {claude_json} is not an object. Nothing was changed in it.')
        sys.exit(1)

    added = updated = 0
    for key, config in entries.items():
        current = servers.get(key)
        if not isinstance(current, dict):
            servers[key] = config
            added += 1
        elif {**current, **config} != current:
            # Ours are command and args. An `env` (LINKED_PROJECTS, a model
            # choice) or a timeout next to them is the user's, and stays.
            servers[key] = {**current, **config}
            updated += 1

    if added or updated:
        # Timestamped backup so a bad edit can always be rolled back.
        backup = claude_json.with_suffix(f".json.bak-install-{_timestamp()}")
        shutil.copy2(claude_json, backup)
        _write_json(claude_json, data)
        _warn(f"Backup saved: {backup}")

    noun = ", ".join(entries.keys())
    if added and updated:
        _ok(f"Added {added} + updated {updated} server(s) in ~/.claude.json ({noun})")
    elif added:
        _ok(f"Added {added} server(s) to ~/.claude.json ({noun})")
    elif updated:
        _ok(f"Updated {updated} server(s) in ~/.claude.json ({noun})")
    else:
        _skip(f"Servers already registered in ~/.claude.json ({noun})")

    # Warn about legacy configs that earlier installer versions wrote to.
    for legacy in (PROJECT_ROOT / ".mcp.json", CLAUDE_DIR / ".mcp.json"):
        if not legacy.exists():
            continue
        try:
            legacy_data = json.loads(legacy.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        legacy_servers = legacy_data.get("mcpServers") or {}
        ours_in_legacy = [k for k in legacy_servers if k.endswith("-code-intel") or k.endswith("-knowledge")
                          or k in ("symfony-code-intel", "knowledge-compiler",
                                   "memory-compiler-intel", "memory-compiler-knowledge")]
        if ours_in_legacy:
            _warn(
                f"Legacy MCP entries found in {legacy} ({', '.join(ours_in_legacy)}) — "
                "the VS Code extension ignores this file. Safe to remove these entries."
            )


def _venv_python() -> Path:
    """The engine's own interpreter; ``uv run install.py`` has just created it."""
    rel = "Scripts/python.exe" if platform.system() == "Windows" else "bin/python"
    return HERE / ".venv" / rel


def _mcp_entry(script: str) -> dict:
    """How Claude Code starts one server: the venv's Python on the script.

    Not through ``uv run``: that keeps a second process alive for as long as
    the server lives (41 of them were counted on one machine), and re-checks
    the environment on every start.
    """
    return {
        "command": _venv_python().as_posix(),
        "args": [(HERE / script).as_posix()],
    }


def _project_slug(name: str) -> str:
    """AiTutor → aitutor, My_Project → my-project, mixed123 → mixed123."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "project"


def _find_uv() -> str | None:
    """Resolve uv from PATH or common user-install directories."""
    for candidate in ("uv", "uv.exe"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    home = Path.home()
    candidates = [
        home / ".local" / "bin" / ("uv.exe" if platform.system() == "Windows" else "uv"),
        home / "AppData" / "Roaming" / "Python" / "Scripts" / "uv.exe",
    ]
    python_root = home / "AppData" / "Roaming" / "Python"
    if python_root.exists():
        candidates.extend(
            sorted(
                python_root.glob("Python*/Scripts/uv.exe"),
                reverse=True,
            )
        )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _uv_hook_prefix() -> str:
    """Return a hook prefix using the project environment's Python directly.

    Hooks execute in a bash shell whose PATH is NOT the one this installer
    inherited. On Windows, uv installed under ``%APPDATA%\\Python\\Scripts`` is
    routinely absent from Git Bash's PATH, so a bare ``uv run`` dies with
    "uv: command not found" — and because a hook's non-zero exit is swallowed,
    every hook then silently no-ops. The project stops flushing sessions and
    accumulating knowledge with no visible error at all.

    That is not hypothetical: on 2026-07-26 three projects were found with all
    four hooks dead this way, two of them with about a month of lost capture.
    Re-running this installer was itself the trigger, because it rewrote
    hand-patched commands back to a bare ``uv``. So the command never needs uv.

    ``$CLAUDE_PROJECT_DIR`` is set by Claude Code for every hook. A plain
    relative path fails the same silent way once a session has moved into a
    subfolder. ``unset VIRTUAL_ENV`` keeps an activated project virtualenv from
    leaking into what the hook starts.
    """
    python_rel = (
        ".venv/Scripts/python.exe"
        if platform.system() == "Windows"
        else ".venv/bin/python"
    )
    return (
        'cd "${CLAUDE_PROJECT_DIR:-.}/.claude/memory-compiler" && unset VIRTUAL_ENV && '
        f'"{python_rel}"'
    )


def _is_former_command(command: str, script: str) -> bool:
    """True for a command exactly as 0.12 – 0.16 of this installer wrote it.

    Works, but only from the project root, or by way of ``uv run``. One changed
    character makes it the user's own, and none of our business.
    """
    prefix = r"cd \.claude/memory-compiler && unset VIRTUAL_ENV && "
    python = r'(?:PATH="\$PATH:[^"]*" uv run python|"\.venv/(?:Scripts/python\.exe|bin/python)")'
    return re.fullmatch(prefix + python + " " + re.escape(script), command) is not None


def _inner_hooks(entry: object) -> list[dict]:
    """The hook objects inside one settings.json entry that run a command.

    settings.json is user-editable and may hold shapes we did not write —
    ``{"hooks": []}``, non-dict members, or several inner hooks grouped under
    one entry with ours not first. Indexing ``[0]`` blindly raises IndexError
    and aborts the install; looking only at ``[0]`` would miss our own hook in
    a grouped entry and append a duplicate — or rewrite the neighbour's.
    """
    if not isinstance(entry, dict):
        return []
    inner = entry.get("hooks")
    if not isinstance(inner, list):
        return []
    return [h for h in inner if isinstance(h, dict) and isinstance(h.get("command"), str)]


def _normalise(command: str) -> str:
    """Windows backslashes → forward slashes, for path comparison."""
    return command.replace("\\", "/")


def _is_our_hook(command: str, script: str) -> bool:
    """True only for a command this installer owns.

    A suffix test alone is not ownership: a user's own
    ``python .claude/my/hooks/session-end.py`` also ends with
    ``hooks/session-end.py`` and must never be rewritten — so we additionally
    require the memory-compiler directory.

    Matching is on the script as a *token*, not via ``endswith``: a command may
    carry arguments or redirection (``… session-end.py 2>>err``) and would
    otherwise go unrecognised, causing a second copy to be appended so the
    event fires twice. Backslash spellings are normalised for the same reason.
    """
    if not command:
        return False
    normalised = _normalise(command)
    if ".claude/memory-compiler" not in normalised:
        return False
    return any(token == script or token.endswith("/" + script)
               for token in normalised.split())


# A real PATH assignment, not an incidental substring. ``MYPATH=…`` (different
# variable) and ``echo PATH=missing`` (an argument, not an assignment) must not
# make a genuinely broken hook look repaired, or it never gets fixed and the
# project silently stops capturing. So the match must sit at the start of a
# command segment — start of string or just after ``;`` / ``&&`` / ``||`` / ``|``
# — optionally via ``export``.
_PATH_ASSIGNMENT = re.compile(r"(?:^|[;&|]\s*)(?:export\s+)?PATH=")


def _is_broken_uv_command(command: str) -> bool:
    """True for the specific dead shape: invokes ``uv`` with no PATH baked in.

    Deliberately narrow — anything else (a wrapper, extra env vars, a different
    uv path) is treated as intentional and left untouched.
    """
    return bool(re.search(r"(?:^|[\s;&])uv\s+run\b", command)) and \
        not _PATH_ASSIGNMENT.search(command)


def _build_hooks() -> dict[str, list]:
    """Materialise ``_HOOK_SPECS`` into Claude Code's settings.json shape."""
    prefix = _uv_hook_prefix()
    return {
        event: [{
            "matcher": "",
            "hooks": [{
                "type": "command",
                "command": f"{prefix} {script}",
                "timeout": timeout,
            }],
        }]
        for event, script, timeout in _HOOK_SPECS
    }


def _timestamp() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d-%H%M%S")


# ── Step 2b: patch CLAUDE.md ──────────────────────────────────────────────────
# Sentinel tags used to bracket the managed block so re-running install is safe.
_CLAUDE_MD_SENTINEL_START = "<!-- memory-compiler-mcp-start -->"
_CLAUDE_MD_SENTINEL_END   = "<!-- memory-compiler-mcp-end -->"

_CLAUDE_MD_MCP_BLOCK = """\
<!-- memory-compiler-mcp-start -->
### Code Intelligence MCP (`@SLUG@-code-intel`)

On-demand code structure queries — mtime-cached, never needs a rebuild. Tools appear in the session as `mcp__@SLUG@-code-intel__<tool>`:

| Tool | When to call it |
|---|---|
| `explore(target)` | **Start here.** One file path, route, class or method → its API, dependencies, routes, history and related articles in one call |
| `get_codebase_overview()` | Start of any architecture discussion or when you need to orient in an unfamiliar area |
| `get_file_api(path)` | Before reading a PHP/JS file in full — class and method signatures only |
| `get_file_deps(path)` | Before editing a PHP/Twig/JS file — reveals what depends on it and what it depends on |
| `get_route_map(prefix)` | When tracing how a URL maps to a controller, or finding which routes touch a service |
| `get_template_graph(template)` | Before changing a Twig file — shows inheritance chain, all includes, and Stimulus bindings |
| `get_stimulus_map(controller)` | When adding or removing a Stimulus controller — finds every template that references it |
| `get_hotspots(top_n)` | Before a refactor — surfaces high-churn files so you avoid merging into a hot area |
| `trace_route(method, path)` | When you need the full call chain a route triggers — controller action down through services, repositories, and rendered templates with confidence per hop |
| `impact_of_change(file=None, since_ref="HEAD")` | Before merging or after editing — reverse-walks the call graph from changed lines to surface affected HTTP routes and Stimulus controllers, risk-scored by hotspot weight. Pass a branch name to see what your branch impacts. |

**Skip calling these** when you are making a trivial one-file change with no dependencies, or when the user has already confirmed the scope explicitly.

### Knowledge Base MCP (`@SLUG@-knowledge`)

Two-tier retrieval — **search first, fetch only what you need**. Tools appear in the session as `mcp__@SLUG@-knowledge__<tool>`:

| Tool | When to call it |
|---|---|
| `search_knowledge(query, ...)` | **Always call this first** when you need context about a product decision, architecture choice, past finding, or behavioural scenario. Use `mode="hybrid"` (default). Use `mode="bm25"` for exact identifiers. |
| `get_article(slug)` / `get_articles([slugs])` | After `search_knowledge` returns promising slim hits — fetch only the slugs worth reading in full |
| `search_raw_daily(query, ...)` | When `search_knowledge` gives weak results and you need verbatim session material to verify a claim |
| `search_codebase(query, file_type)` | When you need to find *where* a concept is implemented in code — returns chunked file excerpts with line ranges. Complements `get_file_deps`. |
| `list_contradictions()` | When a knowledge article seems inconsistent — check if it is already quarantined before acting on it |

**`search_knowledge` filter tips:**
- `type_filter`: `fact` | `event` | `discovery` | `preference` | `advice` | `decision`
- `zone_filter`: `observed` (low hallucination risk) | `synthesized` (compiler inferences — verify before trusting)
- `min_confidence`: use `0.7` when you need firm answers; omit when exploring

**Call `search_knowledge` before:**
- Implementing a feature that touches product behaviour, grading logic, or AI prompts
- Answering a question about why something was built a certain way
- Writing copy or setting strategy — check `preference` and `decision` type articles first

**Do NOT call it** for pure syntax questions, refactoring mechanical code, or anything the codebase itself answers unambiguously.

The session-start hook injects a compact summary (file counts + top hotspots + available MCP tools) so you always know the codebase shape without burning tokens on full dumps.
<!-- memory-compiler-mcp-end -->"""


def _claude_md_block() -> str:
    """The managed section, naming the servers as step 2 registers them."""
    return _CLAUDE_MD_MCP_BLOCK.replace("@SLUG@", _project_slug(PROJECT_ROOT.name))


def patch_claude_md() -> None:
    """Idempotently insert the MCP usage section into CLAUDE.md.

    Strategy:
    - If the sentinel block already exists, skip (idempotent).
    - If a legacy "### Code Intelligence (MCP)" section heading exists
      (older installs), replace that paragraph with the new sentinel block.
    - Otherwise append the block at the end of the file.
    """
    _h1("Patching CLAUDE.md with MCP usage instructions")

    block = _claude_md_block()

    # Try .claude/CLAUDE.md first, then project root CLAUDE.md
    candidates = [CLAUDE_DIR / "CLAUDE.md", PROJECT_ROOT / "CLAUDE.md"]
    path = next((p for p in candidates if p.exists()), None)

    if path is None:
        _warn("No CLAUDE.md found — creating .claude/CLAUDE.md with MCP block")
        path = CLAUDE_DIR / "CLAUDE.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "# CLAUDE.md\n\nThis file provides guidance to Claude Code when working with code in this repository.\n\n"
            + block + "\n",
            encoding="utf-8",
        )
        _ok(f"Created {path.relative_to(PROJECT_ROOT)}")
        return

    eol = "\r\n" if b"\r\n" in path.read_bytes() else "\n"
    content = path.read_text(encoding="utf-8")
    managed = _CLAUDE_MD_SENTINEL_START in content and _CLAUDE_MD_SENTINEL_END in content
    if not managed and f"mcp__{_project_slug(PROJECT_ROOT.name)}-code-intel__" in content:
        _skip(f"{path.relative_to(PROJECT_ROOT)} already describes the MCP tools in its own words")
        return

    # Sentinel present — replace the bracketed region only if its content
    # has drifted from the current expected block. Re-runnable across engine
    # upgrades, so users get new tools listed without manual edits.
    if managed:
        sentinel_pattern = re.compile(
            re.escape(_CLAUDE_MD_SENTINEL_START)
            + r".*?"
            + re.escape(_CLAUDE_MD_SENTINEL_END),
            re.DOTALL,
        )
        existing_match = sentinel_pattern.search(content)
        if existing_match and existing_match.group(0) == block:
            _skip(f"MCP block already up to date in {path.relative_to(PROJECT_ROOT)}")
            return
        new_content = sentinel_pattern.sub(lambda _match: block, content)
        path.write_text(new_content, encoding="utf-8", newline=eol)
        _ok(f"Updated MCP block in {path.relative_to(PROJECT_ROOT)}")
        return

    # Replace legacy heading block if it exists
    legacy = re.compile(
        r"### Code Intelligence \(MCP\)\n.*?(?=\n## |\n### |\Z)",
        re.DOTALL,
    )
    if legacy.search(content):
        new_content = legacy.sub(lambda _match: block, content)
        path.write_text(new_content, encoding="utf-8", newline=eol)
        _ok(f"Replaced legacy MCP section in {path.relative_to(PROJECT_ROOT)}")
        return

    # Append before the first top-level `## Code Style` section if present,
    # otherwise just append at end of file.
    insert_marker = "\n## Code Style"
    if insert_marker in content:
        new_content = content.replace(
            insert_marker,
            "\n" + block + "\n" + insert_marker,
            1,
        )
    else:
        separator = "\n" if content.endswith("\n") else "\n\n"
        new_content = content + separator + block + "\n"

    path.write_text(new_content, encoding="utf-8", newline=eol)
    _ok(f"Inserted MCP block into {path.relative_to(PROJECT_ROOT)}")


# ── Step 3: sources.yaml ──────────────────────────────────────────────────────
def copy_sources_yaml() -> None:
    _h1("Setting up sources.yaml")
    dst = HERE / "sources.yaml"
    src = HERE / "sources.yaml.example"

    if dst.exists():
        _skip("sources.yaml")
        return

    if not src.exists():
        _warn("sources.yaml.example not found — skipping")
        return

    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    _ok("Copied sources.yaml.example → sources.yaml")
    _warn("Edit sources.yaml to point at your project's docs and specs")


# ── Step 4: memory symlink ────────────────────────────────────────────────────
def _claude_memory_slug(project_root: Path) -> str:
    """Replicate Claude Code's per-project slug: lowercase the drive letter,
    then replace every non-alphanumeric character (one-for-one, NOT collapsed)
    with a dash. The one-for-one substitution is why ``C:\\foo`` becomes
    ``c--foo`` (two dashes — one for ``:``, one for ``\\``).

    Examples:
        C:\\wamp64\\www\\AiTutor       → c--wamp64-www-AiTutor
        C:\\wamp64\\www\\Sentinel AI   → c--wamp64-www-Sentinel-AI
        /home/me/some proj             → -home-me-some-proj
    """
    posix = project_root.as_posix()
    if len(posix) >= 2 and posix[1] == ":":
        posix = posix[0].lower() + posix[1:]
    return re.sub(r"[^a-zA-Z0-9]", "-", posix)


def _find_existing_memory_dir(project_root: Path) -> Path | None:
    """Look in ~/.claude/projects/ for an existing dir matching this project.
    Falls back to suffix-matching on the project's folder name in case the
    slugging differs from our prediction.
    """
    projects_dir = Path.home() / ".claude" / "projects"
    if not projects_dir.exists():
        return None

    expected_slug = _claude_memory_slug(project_root)
    direct = projects_dir / expected_slug
    if direct.is_dir():
        return direct / "memory"

    name_suffix = re.sub(r"[^a-zA-Z0-9]+", "-", project_root.name).strip("-")
    if not name_suffix:
        return None
    for candidate in projects_dir.iterdir():
        # A whole path segment: "Tutor" must not pick up "…-AiTutor".
        if candidate.is_dir() and f"-{candidate.name}".endswith(f"-{name_suffix}"):
            return candidate / "memory"
    return None


def setup_memory_symlink() -> None:
    _h1("Claude persistent memory symlink")

    memory_link = CLAUDE_DIR / "memory"

    if memory_link.exists() or memory_link.is_symlink():
        _skip(".claude/memory already exists")
        return

    print("  The 'captured-memory' source in sources.yaml reads from .claude/memory/")
    print("  This folder holds auto-memory Claude Code writes between sessions.")
    print()

    existing = _find_existing_memory_dir(PROJECT_ROOT)
    if existing is not None:
        default_memory = existing
        print(f"  Found existing Claude memory dir: {default_memory}")
    else:
        default_memory = (
            Path.home() / ".claude" / "projects" / _claude_memory_slug(PROJECT_ROOT) / "memory"
        )
        print(f"  Predicted location: {default_memory}")
        print("  (Directory not found yet — Claude Code creates it on first session)")

    if not _confirm("Create .claude/memory → your Claude memory folder?"):
        _warn("Skipped — captured-memory source will not load until the symlink is created")
        return

    target_str = _ask("Path to your Claude memory folder", str(default_memory))
    target = Path(target_str).expanduser().resolve()

    if not target.exists():
        create = _confirm(f"  {target} does not exist. Create it?", default=True)
        if create:
            target.mkdir(parents=True, exist_ok=True)
            _ok(f"Created {target}")
        else:
            _warn("Skipped — symlink not created")
            return

    try:
        if platform.system() == "Windows":
            # mklink is a cmd.exe builtin; we MUST go through the shell. Use
            # shell=True with a quoted command string so paths containing
            # spaces (e.g. "C:\wamp64\www\Sentinel AI") survive cmd.exe's
            # tokenizer. /J makes a directory junction — works without admin
            # on Windows 10+.
            subprocess.run(
                f'mklink /J "{memory_link}" "{target}"',
                shell=True, check=True, capture_output=True, text=True,
            )
        else:
            memory_link.symlink_to(target)
        _ok(f"Linked .claude/memory → {target}")
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip() or (exc.stdout or "").strip() or str(exc)
        _fail(f"Could not create symlink: {stderr}")
        _warn(f'Create it manually:  mklink /J "{memory_link}" "{target}"  (Windows)')
        _warn(f'or:  ln -s "{target}" .claude/memory  (Mac/Linux)')
    except Exception as exc:
        _fail(f"Could not create symlink: {exc}")
        _warn(f'Create it manually:  mklink /J "{memory_link}" "{target}"  (Windows)')
        _warn(f'or:  ln -s "{target}" .claude/memory  (Mac/Linux)')


# ── Step 5: ingest + reindex ──────────────────────────────────────────────────
def run_ingest_and_reindex() -> None:
    _h1("Running initial ingest + ChromaDB vector reindex (articles, daily, codebase)")
    uv_exe = _find_uv()
    if not uv_exe:
        _fail(
            "uv was not found on PATH or in a known user install directory; "
            "cannot build the project environment."
        )
        sys.exit(1)
    uv_prefix = [uv_exe, "run", "--directory", str(HERE)]

    print("  ingest.py …")
    r = subprocess.run([*uv_prefix, "python", "scripts/ingest.py"], cwd=HERE)
    if r.returncode != 0:
        _fail("ingest.py failed — check output above")
        sys.exit(1)
    _ok("ingest.py done")

    print("  reindex.py --all …")
    r = subprocess.run([*uv_prefix, "python", "scripts/reindex.py", "--all"], cwd=HERE)
    if r.returncode != 0:
        _fail("reindex.py failed — check output above")
        sys.exit(1)
    _ok("reindex.py done (ChromaDB vector index built)")

    _run_codebase_index_step(uv_prefix)


# ── Codebase index helpers ────────────────────────────────────────────────────
def _render_progress_bar(scanned: int, total: int, label: str, width: int = 28) -> str:
    """Build a one-line progress bar string suitable for \\r overwrite.

    Total width is fixed so successive frames overwrite cleanly without
    leaving stale tail characters when paths shrink.
    """
    pct = (scanned / total) if total else 0.0
    filled = int(pct * width)
    bar = "█" * filled + "░" * (width - filled)
    # Tail of long paths so the right edge stays informative on narrow terminals.
    label = label[-50:]
    return f"\r  [{bar}] {scanned}/{total} ({pct*100:5.1f}%)  {label:<52}"


def _stream_codebase_index(uv_prefix: list[str]) -> int:
    """Run index_codebase.py --all --progress, render a live progress bar.

    Returns the subprocess exit code. Closing the terminal or Ctrl-C
    sends SIGINT/CTRL_C_EVENT to the child via the inherited process
    group — the user has already been warned in the prompt above.
    """
    cmd = [*uv_prefix, "python", "scripts/index_codebase.py", "--all", "--progress"]
    proc = subprocess.Popen(
        cmd, cwd=HERE,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        bufsize=1,
    )

    blank = "\r" + " " * 100 + "\r"
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith("PROGRESS\t"):
                parts = line.rstrip("\n").split("\t")
                if len(parts) == 4:
                    try:
                        scanned = int(parts[1])
                        total = int(parts[2])
                    except ValueError:
                        continue
                    sys.stdout.write(_render_progress_bar(scanned, total, parts[3]))
                    sys.stdout.flush()
            else:
                # "Scanning…", "Done:", warnings — print on a fresh line so
                # they don't get clobbered by the bar.
                sys.stdout.write(blank)
                sys.stdout.write(line)
                sys.stdout.flush()
    except KeyboardInterrupt:
        proc.terminate()
        sys.stdout.write(blank)
        sys.stdout.flush()
        _warn("Indexing cancelled by user")
        return 130

    sys.stdout.write(blank)
    sys.stdout.flush()
    return proc.wait()


def _run_codebase_index_step(uv_prefix: list[str]) -> None:
    """Step 6c — prompt the user, then either build the codebase index or skip."""
    _h1("Codebase ChromaDB index (semantic search over your source code)")
    print("  This is the longest install step — typically 1–3 minutes for a")
    print("  mid-size Symfony project. Uses the bundled local ONNX embedder")
    print("  (no API key, no network).")
    print()
    print("  \033[33m!\033[0m Indexing runs in this terminal. Closing the window")
    print("    or Ctrl-C cancels the build — partially-indexed files are kept,")
    print("    you can resume later by re-running:")
    print("      uv run --directory .claude/memory-compiler "
          "python scripts/index_codebase.py --all")
    print()

    if not _confirm("Build the codebase index now?", default=True):
        _warn("Skipped — codebase search will return 0 hits until you run "
              "index_codebase.py --all")
        return

    rc = _stream_codebase_index(uv_prefix)
    if rc != 0:
        _fail(f"index_codebase.py exited with code {rc} — check output above")
        sys.exit(1)
    _ok("index_codebase.py done (codebase ChromaDB collection built)")


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Set up the context engine for this project.")
    parser.add_argument(
        "--config-only",
        action="store_true",
        help="Only register hooks, MCP servers and the CLAUDE.md section, then stop.",
    )
    args = parser.parse_args()

    print("\033[1m")
    print("╔════════════════════════════════════════════════╗")
    print("║   Claude Context Engine — Symfony Edition      ║")
    print("║   Setup                                        ║")
    print("╚════════════════════════════════════════════════╝")
    print("\033[0m", end="")
    print(f"  Project root  :  {PROJECT_ROOT}")
    print(f"  Engine path   :  {HERE}")

    merge_settings_json()
    merge_mcp_json()
    patch_claude_md()
    if args.config_only:
        print("\n\033[1;32m✅  Registrations are up to date.\033[0m")
        print("Restart Claude Code to use them.\n")
        return
    copy_sources_yaml()
    setup_memory_symlink()
    run_ingest_and_reindex()

    print("\n\033[1;32m✅  Setup complete!\033[0m\n")
    print("Next steps:")
    print("  1. Edit  .claude/memory-compiler/sources.yaml  to point at your docs")
    print("  2. Re-run ingest after editing:")
    print("       uv run --directory .claude/memory-compiler python scripts/ingest.py")
    print("  3. Start the knowledge dashboard:")
    print("       uv run --directory .claude/memory-compiler python scripts/viewer.py")
    print("       → http://127.0.0.1:9000")
    print("  4. Open Claude Code — hooks fire automatically on next session\n")


if __name__ == "__main__":
    main()
