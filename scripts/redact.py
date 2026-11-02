"""Scrub credentials from text before it is written under knowledge/.

The tool drawer and daily logs are committed to git, so anything secret that
lands in them leaks with the repo. A 2026-05-15 drawer line stored a full AWS
key pair because the Bash command carried it as inline env vars. This module
is the single choke point every writer calls before touching disk.

Pure stdlib and regex-only: it runs inside the PostToolUse hook on every tool
call, so it must stay fast and must never raise.
"""
from __future__ import annotations

import logging
import re

REDACTED = "[REDACTED]"

_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    re.DOTALL,
)

# NAME=value / NAME: value / "name": "value" where NAME looks like a credential.
# The lengths are bounded here and in the URL scheme below: with ``*`` one long
# word, such as a base64 file in a tool argument, took seconds to minutes.
_ASSIGNMENT = re.compile(
    r"(?i)([A-Za-z0-9_.-]{0,64}(?:secret|password|passwd|pwd|token|api[_-]?key|"
    r"access[_-]?key(?:[_-]?id)?|private[_-]?key|credentials?)[A-Za-z0-9_.-]{0,64})"
    r"([\"']?\s*[:=]\s*[\"']?)"
    r"([^\s\"'&;,)]{4,})"
)

_URL_CREDENTIALS = re.compile(r"([a-z][a-z0-9+.-]{0,30}://[^:/\s@]+):([^@\s/]+)@", re.IGNORECASE)

_BEARER = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}")

_TOKEN_PATTERNS = [
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    re.compile(r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
]

# AWS secret access keys: 40 chars of base64 alphabet. Git SHAs are also 40
# chars, so only redact when the run mixes upper case, lower case and digits.
_BASE64_40 = re.compile(r"(?<![A-Za-z0-9/+])[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+=])")


def _redact_base64_40(match: re.Match) -> str:
    value = match.group(0)
    if re.search(r"[A-Z]", value) and re.search(r"[a-z]", value) and re.search(r"[0-9]", value):
        return REDACTED
    return value


def redact_secrets(value):
    """Return ``value`` with credentials replaced by ``[REDACTED]``.

    Non-strings pass through untouched so callers can map it over digests.
    """
    if not isinstance(value, str) or not value:
        return value
    try:
        text = _PRIVATE_KEY_BLOCK.sub(REDACTED, value)
        text = _URL_CREDENTIALS.sub(rf"\1:{REDACTED}@", text)
        text = _BEARER.sub(rf"\1{REDACTED}", text)
        text = _ASSIGNMENT.sub(rf"\1\2{REDACTED}", text)
        for pattern in _TOKEN_PATTERNS:
            text = pattern.sub(REDACTED, text)
        return _BASE64_40.sub(_redact_base64_40, text)
    except Exception as exc:  # never let scrubbing break a hook; fail closed
        logging.warning("redact_secrets failed, dropping value: %s", exc)
        return REDACTED
