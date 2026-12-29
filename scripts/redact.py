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

# Every repeat below has an upper bound. With ``*`` one long word, such as a
# base64 file in a tool argument, took seconds to minutes.

# To the END line, or, in a text that was cut off, as far as the key goes.
_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN [A-Z ]{0,40}PRIVATE KEY(?: BLOCK)?-----"
    r"(?:.*?-----END [A-Z ]{0,40}PRIVATE KEY(?: BLOCK)?-----"
    # "Version: GnuPG v2 (GNU/Linux)" and the like, then the key itself
    r"|(?:(?:\s|\\[rn]){0,8}[A-Z][A-Za-z-]{2,20}: [^\n\\]{0,200}){0,8}[A-Za-z0-9+/=:,\\\s-]*)",
    re.DOTALL,
)

_CREDENTIAL_WORD = (
    r"(?:secret|password|passwd|passphrase|pwd|token|api[ _-]?key|"
    r"access[ _-]?key(?:[ _-]?id)?|private[ _-]?key|credentials?|"
    r"_pass(?![a-z])|(?-i:[a-z]Pass(?![a-z])))"  # DB_PASS, smtpPass; "first-pass" is none
)
# For a field that is known to be one; in running text these are plain words.
_CREDENTIAL_FIELD = re.compile(
    rf"{_CREDENTIAL_WORD}|authorization|passcode|cookie|jwt|"
    r"(?:^|[_.-])(?:auth|pass|pw|pin|otp)(?:$|[_.-])",
    re.IGNORECASE,
)
_CAMEL_CASE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

# A quoted value up to the same quote, over an escaped one inside it. The quote
# may be escaped itself: ``\"`` in JSON inside a string.
_QUOTED = (
    r"(?P<quote>\\{0,4}[\"'])(?:(?!(?P=quote))(?:\\[^\n]|[^\n\\])){1,2000}(?P=quote)"
)


# "&" and ";" end a value before the next parameter of a link or the next
# command. Inside a word, as in an env file, they belong to the password.
_INNER_SEPARATOR = r"[&;](?=[^\s&;\"'])(?![\w.%-]{1,64}=)"


def _shell_word(plain: str) -> str:
    """One word as a shell reads it: ``"a b"'c'\\ d`` is a single word.

    ``plain`` is the set of characters that end it outside quotes, unless more
    of the word follows (see _INNER_SEPARATOR). A quote that is never closed
    takes the rest of the line.
    """
    inner = f"|{_INNER_SEPARATOR}" if plain else ""
    return (
        r"(?P<word>\\{1,4}(?P<escaped>[\"'])(?:(?!\\{1,4}(?P=escaped))[^\n]){1,2000}\\{1,4}(?P=escaped)"
        r"|(?:\\[^\n]|\"(?:\\[^\n]|[^\"\\\n]){0,2000}\"|'[^'\n]{0,2000}'"
        rf"|[^\s\"'\\{plain}]{inner}|[\"'][^\n]*)+)"
    )


# NAME=value on a command line or in an env file.
_SHELL_ASSIGNMENT = re.compile(
    rf"(?P<head>[A-Za-z0-9_.-]{{0,64}}{_CREDENTIAL_WORD}[A-Za-z0-9_.-]{{0,64}}=){_shell_word('&;')}",
    re.IGNORECASE,
)

# NAME=value / NAME: value / "name": "value" / 'name' => 'value' where NAME
# looks like a credential. Also **NAME:** value and `NAME`: value; the daily
# log is markdown.
_ASSIGNMENT = re.compile(
    rf"(?P<head>[A-Za-z0-9_.-]{{0,64}}{_CREDENTIAL_WORD}[A-Za-z0-9_.-]{{0,64}}"
    rf"(?:\\{{0,4}}[\"']|[`*_]{{0,4}})\s{{0,20}}(?:=>|:|(?P<equals>=))[`*_]{{0,4}}\s{{0,20}})"
    rf"(?:{_QUOTED}|(?P<open>\\{{0,4}}[\"']?)"
    rf"(?(equals)(?:[^\s\"'&;]|{_INNER_SEPARATOR})|[^\s\"']){{4,}})",
    re.IGNORECASE,
)

# --password value, -pw value
_FLAG = re.compile(
    rf"(?P<head>(?<![\w-])--?(?:[a-z0-9-]{{0,40}}{_CREDENTIAL_WORD}[a-z0-9-]{{0,20}}|pass|pw)\s{{1,20}})"
    rf"(?!-){_shell_word('')}",
    re.IGNORECASE,
)

# mysql -u root -pSECRET, sshpass -p SECRET
_ATTACHED_PASSWORD = re.compile(
    r"(?P<head>\b(?:mysql|mariadb)[a-z-]{0,12}(?:\.exe)?\b[^\n|;]{0,300}?\s-p|\bsshpass\s{1,20}-p\s{0,20})"
    rf"(?!`){_shell_word('')}"
)
# curl -u user:SECRET
_USER_OPTION = re.compile(
    rf"(?P<head>(?<!\S)(?:-u|--user|--proxy-user)(?:\s{{1,20}}|=)){_shell_word('')}"
)
# curl -sSuuser:SECRET, after flags that take no value: -XPUT is not a user.
_CURL_LINE = re.compile(r"\bcurl(?:\.exe)?\b[^\n]*")
_CURL_USER = re.compile(
    rf"(?P<head>(?<!\S)-[fgGiIjJklLnNOpqRsSvZ0-6#]{{0,10}}[uU]\s{{0,20}}){_shell_word('')}"
)

# PHP's json_encode writes "/" as "\/", once more for each level of nesting.
_SLASH = r"\\{0,4}/"

# scheme://user:password@host, redis://:password@host, https://token@host and
# https://token:x-oauth-basic@host. The password goes up to the last "@" of the
# host part, over a quote unless that ends a JSON string. A short name before
# the ":" or "@" is a user, not a token.
_URL_CREDENTIALS = re.compile(
    rf"([a-z][a-z0-9+.-]{{0,30}}:{_SLASH}{_SLASH}[^:/\s@\"']{{0,200}}:)"
    r"(?:[^/\s\"']|[\"'](?![,:}\])\s])){1,8192}@",
    re.IGNORECASE,
)
_URL_TOKEN = re.compile(
    rf"([a-z][a-z0-9+.-]{{0,30}}:{_SLASH}{_SLASH})[^:/\s@\"']{{16,8192}}(?::[^/\s\"']{{0,8192}})?@",
    re.IGNORECASE,
)

# A signed link opens the file for whoever has it: S3 and Google Storage
# (X-…-Signature=), CloudFront (Signature=), Azure (sig=). Only as a query
# parameter; elsewhere "signature" is an ordinary word in code.
_URL_SIGNATURE = re.compile(
    r"((?:[?&;]|\\u0026)(?:[\w.-]{0,40}signature|(?:[\w.-]{0,40}[_.-])?sig)=)[^\s&;\"'<>\\]{8,8192}",
    re.IGNORECASE,
)
# In these links the path is the secret.
_WEBHOOK = re.compile(
    r"(\bhooks\.slack(?:-gov)?\.com/(?:services|workflows|triggers)/"
    r"|\bdiscord(?:app)?\.com/api/(?:v\d{1,2}/)?webhooks/"
    r"|\.webhook\.office\.com/"
    r"|\bhooks\.zapier\.com/hooks/"
    r"|\bapi\.telegram\.org/(?:file/)?bot)".replace("/", _SLASH)
    + rf"(?:[^\s\"'<>\\]|{_SLASH}){{8,8192}}",
    re.IGNORECASE,
)

_BEARER = re.compile(r"(?i)\b(Bearer\s{1,20})[A-Za-z0-9._~+/=-]{8,}")
# Authorization: Basic …; without a known scheme only what cannot be a word.
_AUTHORIZATION = re.compile(
    r"(?i)(\bauthorization\\{0,4}[\"']?\s{0,20}[:=]\s{0,20}\\{0,4}[\"']?)"
    r"(?:((?:Basic|Digest|Token|ApiKey|Negotiate|AWS4-HMAC-SHA256)\s{1,20})[^\n\"']{4,2000}"
    r"|(?=[^\s\"']{0,200}\d)[^\s\"']{8,})"
)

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


def _hide_value(match: re.Match) -> str:
    quote = match["quote"]
    if quote:
        return f"{match['head']}{quote}{REDACTED}{quote}"
    return f"{match['head']}{match['open']}{REDACTED}"


def _hide_word(match: re.Match) -> str:
    return f"{match['head']}{REDACTED}"


def _hide_long_word(match: re.Match) -> str:
    # "--token is …" in a sentence; no password has three characters.
    return match[0] if len(match["word"]) < 4 else _hide_word(match)


def _hide_after_user(match: re.Match) -> str:
    user, colon, _password = match["word"].partition(":")
    quote = re.match(r"\\*[\"']|", match["word"])[0]
    return f"{match['head']}{user}:{REDACTED}{quote}" if colon else match[0]


def redact_field(name: str, value):
    """``[REDACTED]`` when a field called ``name`` holds a credential, else ``value``.

    Next to its name a password needs no pattern of its own; without this a
    ``{"password": "hunter2"}`` argument would pass as an ordinary word. The
    value itself is not searched: that is ``redact_secrets``.
    """
    if value is None or isinstance(value, bool) or value == "":
        return value
    return REDACTED if _CREDENTIAL_FIELD.search(_CAMEL_CASE.sub("_", name)) else value


def redact_secrets(value):
    """Return ``value`` with credentials replaced by ``[REDACTED]``.

    Non-strings pass through untouched so callers can map it over digests.
    """
    if not isinstance(value, str) or not value:
        return value
    try:
        text = _PRIVATE_KEY_BLOCK.sub(REDACTED, value)
        text = _URL_TOKEN.sub(rf"\1{REDACTED}@", text)
        text = _URL_CREDENTIALS.sub(rf"\1{REDACTED}@", text)
        text = _URL_SIGNATURE.sub(rf"\1{REDACTED}", text)
        text = _WEBHOOK.sub(rf"\1{REDACTED}", text)
        text = _AUTHORIZATION.sub(lambda m: f"{m[1]}{m[2] or ''}{REDACTED}", text)
        text = _BEARER.sub(rf"\1{REDACTED}", text)
        text = _ATTACHED_PASSWORD.sub(_hide_word, text)
        text = _USER_OPTION.sub(_hide_after_user, text)
        text = _CURL_LINE.sub(lambda m: _CURL_USER.sub(_hide_after_user, m[0]), text)
        text = _FLAG.sub(_hide_long_word, text)
        text = _SHELL_ASSIGNMENT.sub(_hide_long_word, text)
        text = _ASSIGNMENT.sub(_hide_value, text)
        for pattern in _TOKEN_PATTERNS:
            text = pattern.sub(REDACTED, text)
        return _BASE64_40.sub(_redact_base64_40, text)
    except Exception as exc:  # never let scrubbing break a hook; fail closed
        logging.warning("redact_secrets failed, dropping value: %s", exc)
        return REDACTED
