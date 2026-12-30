"""Twig template dependency graph parser.

Scans templates/**/*.twig for extends/include/embed/render directives and
builds parent→child inheritance chains. Also detects Stimulus controllers
referenced via data-controller attributes and {{ stimulus_controller(...) }}.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import FileMemo, scan_files

# {% extends 'base.html.twig' %}
_EXTENDS_RE = re.compile(r"{%\s*extends\s+['\"]([^'\"]+)['\"]\s*%}")

# {% include 'foo.html.twig' %}
_INCLUDE_TAG_RE = re.compile(r"{%\s*include\s+['\"]([^'\"]+)['\"]")

# {% embed 'foo.html.twig' %}
_EMBED_RE = re.compile(r"{%\s*embed\s+['\"]([^'\"]+)['\"]")

# {{ include('foo.html.twig') }}
_INCLUDE_FN_RE = re.compile(r"\{\{\s*include\s*\(\s*['\"]([^'\"]+)['\"]")

# data-controller="foo" or data-controller="foo bar"
_DATA_CONTROLLER_RE = re.compile(r'data-controller\s*=\s*["\']([^"\']+)["\']')

# {{ stimulus_controller('foo', { ... }) }}
_STIMULUS_CTRL_FN_RE = re.compile(r"stimulus_controller\s*\(\s*['\"]([^'\"]+)['\"]")


def _template_path(ref: str) -> str:
    """Map 'arena/index.html.twig' → 'templates/arena/index.html.twig'.

    ``@Bundle/...`` refs are external and stay as they are. The template need
    not exist, so a typo shows up as a path nobody has.
    """
    return ref if ref.startswith("@") else f"templates/{ref}"


def _parse_template(source: bytes, _rel: str) -> tuple[str | None, list[str], list[str]]:
    """(parent, included templates, Stimulus controllers) of one template."""
    content = source.decode("utf-8", errors="replace")
    parent = _EXTENDS_RE.search(content)
    includes = [
        _template_path(ref)
        for pattern in (_INCLUDE_TAG_RE, _EMBED_RE, _INCLUDE_FN_RE)
        for ref in pattern.findall(content)
    ]
    controllers = [
        name for names in _DATA_CONTROLLER_RE.findall(content) for name in names.split()
    ] + _STIMULUS_CTRL_FN_RE.findall(content)
    return (
        _template_path(parent.group(1)) if parent else None,
        list(dict.fromkeys(includes)),
        list(dict.fromkeys(controllers)),
    )


_memo: FileMemo[tuple[str | None, list[str], list[str]]] = FileMemo()


def parse(project_root: Path) -> dict:
    """Build the Twig template graph."""
    templates_dir = project_root / "templates"
    templates: dict[str, dict] = {
        f"templates/{rel}": {
            "extends": parent,
            "includes": includes,
            "included_by": [],   # filled below
            "stimulus_controllers": controllers,
        }
        for rel, (parent, includes, controllers) in _memo.read(
            templates_dir, scan_files(templates_dir, ".twig"), _parse_template,
        )
    }

    inheritance: dict[str, list[str]] = {}  # parent → [children]
    for path, info in templates.items():
        for child_path in info["includes"]:
            if child_path in templates:
                templates[child_path]["included_by"].append(path)
        if info["extends"]:
            inheritance.setdefault(info["extends"], []).append(path)

    return {
        "templates": templates,
        "inheritance_chains": inheritance,
        "stats": {
            "total_templates": len(templates),
        },
    }
