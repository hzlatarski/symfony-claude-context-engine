"""
PreCompact hook - captures conversation transcript before auto-compaction.

When Claude Code's context window fills up, it auto-compacts (summarizes and
discards detail). This hook fires BEFORE that happens, so the knowledge that
would be lost to summarization still reaches the daily log. See
``scripts/capture.py``.

The hook itself does NO API calls - only local file I/O for speed (<10s).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Recursion guard: flush.py runs the ``claude`` CLI, which fires this hook again.
if os.environ.get("CLAUDE_INVOKED_BY"):
    sys.exit(0)

# Hook disable mechanism: set MEMORY_COMPILER_DISABLED_HOOKS to skip hooks.
# Values: "all" (disable everything), or comma-separated names like "session-start,session-end"
_disabled = os.environ.get("MEMORY_COMPILER_DISABLED_HOOKS", "").lower().split(",")
if "all" in _disabled or "pre-compact" in _disabled:
    sys.exit(0)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from capture import capture  # noqa: E402


def main() -> int:
    return capture("PreCompact", job_prefix="flush-context", log_tag="pre-compact")


if __name__ == "__main__":
    raise SystemExit(main())
