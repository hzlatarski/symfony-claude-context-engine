"""Stimulus controller ↔ template bidirectional map.

Scans assets/controllers/*_controller.js for controller files and
templates/**/*.twig for references. Controller name is derived from
the filename: admin_cost_charts_controller.js → admin-cost-charts.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import FileMemo, scan_files, twig_graph

# static values = { ... }    (declared on class)
_VALUES_RE = re.compile(r"static\s+values\s*=\s*\{([^}]*)\}", re.DOTALL)

# static targets = [ ... ]
_TARGETS_RE = re.compile(r"static\s+targets\s*=\s*\[([^\]]*)\]", re.DOTALL)

# static outlets = [ ... ]
_OUTLETS_RE = re.compile(r"static\s+outlets\s*=\s*\[([^\]]*)\]", re.DOTALL)

# Individual quoted items: "foo" or 'bar'
_QUOTED_ITEM_RE = re.compile(r"['\"]([\w-]+)['\"]")

# value keys: fooBar: String, ...
_VALUE_KEY_RE = re.compile(r"(\w+)\s*:\s*\w+")


def _filename_to_controller_name(filename: str) -> str:
    """admin_cost_charts_controller.js → admin-cost-charts."""
    stem = filename[:-len("_controller.js")] if filename.endswith("_controller.js") else filename
    return stem.replace("_", "-")


def _parse_controller(source: bytes, _rel: str) -> dict:
    """The values, targets and outlets one controller declares."""
    content = source.decode("utf-8", errors="replace")

    def declared(block: re.Pattern, item: re.Pattern) -> list[str]:
        match = block.search(content)
        return list(dict.fromkeys(item.findall(match.group(1)))) if match else []

    return {
        "values": declared(_VALUES_RE, _VALUE_KEY_RE),
        "targets": declared(_TARGETS_RE, _QUOTED_ITEM_RE),
        "outlets": declared(_OUTLETS_RE, _QUOTED_ITEM_RE),
    }


_memo: FileMemo[dict] = FileMemo()


def parse(project_root: Path, twig: dict | None = None) -> dict:
    """Build the Stimulus controller ↔ template map.

    ``twig`` is the ``twig_graph.parse`` result, if the caller already has it.
    """
    controllers_dir = project_root / "assets" / "controllers"
    controllers: dict[str, dict] = {
        _filename_to_controller_name(name): {
            "file": f"assets/controllers/{name}",
            "used_in": [],
            **declared,
        }
        for name, declared in _memo.read(
            controllers_dir,
            scan_files(controllers_dir, "_controller.js", recursive=False),
            _parse_controller,
        )
    }

    referenced: set[str] = set()
    for path, info in (twig or twig_graph.parse(project_root))["templates"].items():
        for name in info["stimulus_controllers"]:
            referenced.add(name)
            if name in controllers:
                controllers[name]["used_in"].append(path)

    # Compute orphans (JS file, no template usage) and missing (template uses, no JS file)
    orphan = [name for name, info in controllers.items() if not info["used_in"]]
    missing = sorted(referenced - set(controllers.keys()))

    total_usages = sum(len(info["used_in"]) for info in controllers.values())

    return {
        "controllers": controllers,
        "orphan_controllers": sorted(orphan),
        "missing_controllers": missing,
        "stats": {
            "total_controllers": len(controllers),
            "total_usages": total_usages,
            "orphan_count": len(orphan),
            "missing_count": len(missing),
        },
    }


def summary(project_root: Path) -> str:
    """Fast summary — count JS controller files via glob."""
    controllers_dir = project_root / "assets" / "controllers"
    if not controllers_dir.is_dir():
        return "no Stimulus controllers"
    return f"{len(scan_files(controllers_dir, '_controller.js', recursive=False))} controllers"
