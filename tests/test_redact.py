"""Tests for scripts/redact.py — secret scrubbing before anything hits knowledge/.

Every value here is a documented example or an obvious fake. The AWS pair is
the one AWS itself publishes in its docs (AKIAIOSFODNN7EXAMPLE).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from redact import REDACTED, redact_secrets  # noqa: E402

AWS_ID = "AKIAIOSFODNN7EXAMPLE"
AWS_SECRET = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"


class TestRedactSecrets:
    def test_aws_access_key_id(self):
        out = redact_secrets(f"key is {AWS_ID} ok")
        assert AWS_ID not in out
        assert REDACTED in out

    def test_aws_temporary_key_id(self):
        assert "ASIAIOSFODNN7EXAMPLE" not in redact_secrets("ASIAIOSFODNN7EXAMPLE")

    def test_inline_env_assignment_keeps_name(self):
        cmd = f"AWS_ACCESS_KEY_ID={AWS_ID} AWS_SECRET_ACCESS_KEY={AWS_SECRET} aws s3 ls"
        out = redact_secrets(cmd)
        assert AWS_SECRET not in out
        assert AWS_ID not in out
        assert "AWS_SECRET_ACCESS_KEY=" in out
        assert out.endswith("aws s3 ls")

    def test_quoted_and_colon_assignments(self):
        for text in (
            'DB_PASSWORD="hunter2hunter2"',
            "api_key: 'abc123def456'",
            '"client_secret": "s3cr3tvalue"',
        ):
            out = redact_secrets(text)
            assert "hunter2hunter2" not in out
            assert "abc123def456" not in out
            assert "s3cr3tvalue" not in out

    def test_bare_40_char_aws_secret_near_key_word(self):
        out = redact_secrets(f"aws secret {AWS_SECRET}")
        assert AWS_SECRET not in out

    def test_url_credentials(self):
        out = redact_secrets("mysql://app:Pa55word@127.0.0.1:3306/db")
        assert "Pa55word" not in out
        assert "127.0.0.1:3306/db" in out

    def test_well_known_token_prefixes(self):
        for token in (
            "ghp_" + "a" * 36,
            "github_pat_" + "B" * 40,
            "sk_live_" + "c" * 24,
            "sk-ant-api03-" + "d" * 40,
            "xoxb-1234567890-abcdefghij",
        ):
            assert token not in redact_secrets(f"token {token} end")

    def test_bearer_header(self):
        out = redact_secrets("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc.def")
        assert "eyJhbGciOiJIUzI1NiJ9" not in out

    def test_private_key_block(self):
        text = "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAAB3Nza\n-----END OPENSSH PRIVATE KEY-----"
        assert "AAAAB3Nza" not in redact_secrets(text)

    def test_leaves_normal_text_alone(self):
        text = "git log --all -G'AKIA[0-9A-Z]{16}' -- src/Service/Car/ListingImageService.php"
        assert redact_secrets(text) == text

    def test_non_string_passthrough(self):
        assert redact_secrets(None) is None
        assert redact_secrets(42) == 42

    def test_one_very_long_word_does_not_hold_up_the_hook(self):
        started = time.perf_counter()
        redact_secrets("a-" * 50_000)
        assert time.perf_counter() - started < 5  # was minutes
