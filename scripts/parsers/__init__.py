"""
Symfony code intelligence parsers.

Parsers for PHP dependencies, the call graph, Symfony routes and Messenger
messages, Twig templates, Stimulus controllers, and git history. Each exposes
``parse(project_root) -> dict``; the ones session-start prints also have a
``summary(project_root) -> str``.

No LLM calls: regex and tree-sitter on real files.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Generic, TypeVar

T = TypeVar("T")

# (mtime_ns, size) of one file.
Stamp = tuple[int, int]

# scripts/parsers/__init__.py → scripts/parsers → scripts → memory-compiler → .claude → project_root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent


def code_root(project_root: Path) -> Path:
    """Directory that holds the Symfony app (``src/``, ``templates/``, ``assets/``).

    Usually the project root. Some repos keep the app in a subfolder
    (e.g. ``app/``). Set ``MEMORY_COMPILER_CODE_DIR`` to that subfolder, or
    leave it unset to auto-detect: if ``<root>/src`` is missing and exactly
    one direct child has ``src/``, that child is used.
    """
    override = os.environ.get("MEMORY_COMPILER_CODE_DIR", "").strip().strip("/\\")
    if override:
        return project_root / override
    if (project_root / "src").is_dir():
        return project_root
    candidates = [
        d for d in sorted(project_root.iterdir())
        if d.is_dir() and not d.name.startswith(".") and (d / "src").is_dir()
    ] if project_root.is_dir() else []
    return candidates[0] if len(candidates) == 1 else project_root


CODE_ROOT = code_root(PROJECT_ROOT)
# Repo-relative prefix of CODE_ROOT, e.g. "app/" (empty when the app is at the root).
CODE_PREFIX = "" if CODE_ROOT == PROJECT_ROOT else CODE_ROOT.relative_to(PROJECT_ROOT).as_posix() + "/"


def to_code_rel(path: str) -> str:
    """Map a repo-relative or absolute path to a graph key (``src/X.php``)."""
    path = path.replace("\\", "/")
    root = PROJECT_ROOT.as_posix().rstrip("/") + "/"
    if path.lower().startswith(root.lower()):
        path = path[len(root):]
    if CODE_PREFIX and path.startswith(CODE_PREFIX):
        return path[len(CODE_PREFIX):]
    return path


def scan_files(root: Path, suffix: str, *, recursive: bool = True) -> dict[str, Stamp]:
    """``{path relative to root: stamp}`` for every file ending in ``suffix``.

    One directory walk answers both "which files" and "did any change", so an
    edit, an addition and a deletion all show up as a different dict.
    """
    found: dict[str, Stamp] = {}
    pending = [(str(root), "")]
    while pending:
        directory, prefix = pending.pop()
        try:
            entries = os.scandir(directory)
        except OSError:
            continue
        with entries:
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if recursive:
                            pending.append((entry.path, f"{prefix}{entry.name}/"))
                    elif entry.name.endswith(suffix):
                        info = entry.stat()
                        found[prefix + entry.name] = (info.st_mtime_ns, info.st_size)
                except OSError:
                    continue
    return dict(sorted(found.items()))


class FileMemo(Generic[T]):
    """Per-file parse results, reused until the file's stamp changes.

    Callers must not modify what they get back: the next call returns the same
    objects.
    """

    # Files that could not be read, over all memos. Whoever keeps a result
    # compares it before and after, to not keep one that lacks a file.
    read_failures = 0

    def __init__(self) -> None:
        self._root: Path | None = None
        self._results: dict[str, tuple[Stamp, T]] = {}

    def read(
        self, root: Path, files: dict[str, Stamp], parse: Callable[[bytes, str], T],
    ) -> Iterator[tuple[str, T]]:
        """Yield ``(path, parse(content, path))`` for every readable file."""
        known = self._results if self._root == root else {}
        results: dict[str, tuple[Stamp, T]] = {}
        for rel, stamp in files.items():
            hit = known.get(rel)
            if hit is None or hit[0] != stamp:
                try:
                    source = (root / rel).read_bytes()
                except OSError:
                    FileMemo.read_failures += 1
                    continue
                hit = (stamp, parse(source, rel))
            results[rel] = hit
        self._root, self._results = root, results
        for rel, (_stamp, result) in results.items():
            yield rel, result
