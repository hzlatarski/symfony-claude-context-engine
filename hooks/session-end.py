"""
SessionEnd hook - captures conversation transcript for memory extraction.

When a Claude Code session ends, this hook archives the transcript, queues the
turns that are not summarized yet, and starts flush.py in the background to
extract knowledge into the daily log. See ``scripts/capture.py``.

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
if "all" in _disabled or "session-end" in _disabled:
    sys.exit(0)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from capture import capture  # noqa: E402


def main() -> int:
    return capture("SessionEnd", job_prefix="session-flush", log_tag="hook")


if __name__ == "__main__":
    raise SystemExit(main())
