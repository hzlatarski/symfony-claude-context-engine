"""One writer at a time for the small JSON stores in the knowledge folder.

Two sessions can rate a search result, or mark an article cold, in the same
second. Each of those is a read-modify-write of the whole file, so without a
lock the second one would drop what the first one added.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

try:
    from scripts import config
except ImportError:  # pragma: no cover - exercised only via CLI entrypoint
    import config

LOCK_TIMEOUT_SECONDS = 10


@contextmanager
def writing(path: Path) -> Iterator[None]:
    """Hold the write lock of ``path`` from the read to the write."""
    locks = config.CACHE_DIR / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    with FileLock(str(locks / f"{path.name}.lock"), timeout=LOCK_TIMEOUT_SECONDS):
        yield


def save(path: Path, data: dict) -> None:
    """Replace ``path`` in one step, so no reader ever sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
