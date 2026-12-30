"""Tests for scripts/redact.py — secret scrubbing before anything hits knowledge/.

Every value here is a documented example or an obvious fake. The AWS pair is
the one AWS itself publishes in its docs (AKIAIOSFODNN7EXAMPLE).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from redact import REDACTED, redact_field, redact_secrets  # noqa: E402

AWS_ID = "AKIAIOSFODNN7EXAMPLE"
# Built in two parts: GitHub secret scanning reports the whole string as a leak.
AWS_TEMP_ID = "ASIA" + AWS_ID[4:]
AWS_SECRET = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"


class TestRedactSecrets:
    def test_aws_access_key_id(self):
        out = redact_secrets(f"key is {AWS_ID} ok")
        assert AWS_ID not in out
        assert REDACTED in out

    def test_aws_temporary_key_id(self):
        out = redact_secrets(f"key is {AWS_TEMP_ID} ok")
        assert AWS_TEMP_ID not in out
        assert REDACTED in out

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

    @pytest.mark.parametrize("text", [
        "redis://:S3cret-pw@cache:6379/0",
        "mysql://app:S3cret-pw@x@db/app",
        "https://S3cret-pw-0123456789@github.com/org/repo.git",
        'password="S3cret-pw with spaces"',
        "'password' => 'S3cret-pw; and more'",
        'curl -d "{\\"password\\": \\"S3cret-pw word\\"}"',
        'secret: "S3cret-pw',
        "DB_PASSWORD=x,S3cret-pw)",
        "Authorization: Basic S3cret-pw==",
        '-H "Authorization: S3cret-pw123"',
        "Authorization: Digest username=u, response=S3cret-pw",
        "tool --api-key S3cret-pw run",
        "tool --password 'S3cret-pw word' run",
        "plink -pw S3cret-pw host",
        "mysqldump -u root -pS3cret-pw app",
        "sshpass -p S3cret-pw ssh host",
        "curl -u user:S3cret-pw https://example.invalid",
        "curl -u 'user:a word S3cret-pw' https://example.invalid",
        'curl --user user:"a word S3cret-pw" https://example.invalid',
        "mysql -uroot -p'a word S3cret-pw' app",
        'sshpass -p "a word S3cret-pw" ssh host',
        'curl -u "user:a \\" word S3cret-pw"tail-S3cret-pw https://example.invalid',
        r'curl -u \"user:word S3cret-pw\" https://example.invalid',
        "mysql -p'a'\"b c\"'S3cret-pw' app",
        "mysql -p'never closed S3cret-pw",
        "curl -uuser:S3cret-pw https://example.invalid",
        "curl -s -kLu user:S3cret-pw https://example.invalid",
        "curl -x proxy -U user:S3cret-pw https://example.invalid",
        "curl --user user:S3cret-pw -XPUT https://example.invalid",
        "curl --proxy-user p:S3cret-pw -u u:S3cret-pw https://example.invalid",
        "curl -XPUT -uuser:S3cret-pw https://example.invalid",
        "curl -d 'a|b;c' -uuser:S3cret-pw https://example.invalid",
        "https://S3cret-pw-0123456789:x-oauth-basic@github.com/org/repo.git",
        "https://S3cret-pw-0123456789:@api.example.invalid/v1",
        "DB_PASS=S3cret-pw run",
        '{"smtpPass": "S3cret-pw"}',
        "tool --pass S3cret-pw run",
        "tool --password 'a'\\''b S3cret-pw' run",
        "DB_PASSWORD='a'\\''b S3cret-pw' run",
        'password: "a \\" b S3cret-pw"',
        "mysql://app:quote'S3cret-pw@db/app",
        "https://user:" + "x" * 1500 + "S3cret-pw@host/",
        "https://" + "x" * 1500 + "S3cret-pw@host/",
        "-----BEGIN RSA PRIVATE KEY-----\nS3cret-pw/cut+off",
    ])
    def test_forms_a_command_line_uses(self, text):
        out = redact_secrets(text)
        assert "S3cret-pw" not in out
        assert REDACTED in out

    @pytest.mark.parametrize("text", [
        "git log --all -G'AKIA[0-9A-Z]{16}' -- src/Service/Car/ListingImageService.php",
        "The token refresh fails after a password reset; see the `--token` option.",
        "git clone git@github.com:org/repo.git && docker run -p 8080:80 app",
        "https://user@example.invalid/path and http://127.0.0.1:8001/a@b",
        "mysql -u root -P 3306 app < dump.sql",
        "`mysql -p` asks for it, and --token is optional",
        "first-pass: review notes; bypass=allowed; curl -LO https://example.invalid/a:b",
        "authorization: users sign in first",
        '{"url":"http://127.0.0.1:8001","mail":"a@example.invalid"}',
        "it looks for `-----BEGIN PRIVATE KEY-----` in the file. Then it stops.",
    ])
    def test_leaves_normal_text_alone(self, text):
        expected = text.replace("-----BEGIN PRIVATE KEY-----", REDACTED)
        assert redact_secrets(text) == expected

    @pytest.mark.parametrize(("name", "value", "kept"), [
        ("password", "hunter2", False), ("apiKey", "abc", False), ("db_token", 1234, False),
        ("authorization", "abc", False), ("Cookie", "a=b", False), ("basic_auth", "u:p", False),
        ("basicAuth", "u:p", False), ("authHeader", "x", False), ("userPin", 1234, False),
        ("otpCode", 1234, False), ("pass", "x", False), ("db_pass", "x", False),
        ("smtpPass", "x", False), ("compass", "north", True), ("author", "Ann", True), ("shipping", "fast", True),
        ("password", "", True), ("secret", None, True), ("use_token", True, True),
        ("query", "plain words", True), ("limit", 5, True),
    ])
    def test_a_field_is_judged_by_its_name_too(self, name, value, kept):
        assert redact_field(name, value) == (value if kept else REDACTED)

    def test_the_rest_of_the_line_stays(self):
        assert redact_secrets('DB_PASSWORD="a b" npm run x') == f"DB_PASSWORD={REDACTED} npm run x"
        assert redact_secrets("curl -u 'ann:a b' https://h/") == f"curl -u 'ann:{REDACTED}' https://h/"
        assert redact_secrets("https://h/?token=abcdef&page=2") == f"https://h/?token={REDACTED}&page=2"
        assert redact_secrets('{"password":"a b","user":"ann"}') == f'{{"password":"{REDACTED}","user":"ann"}}'

    def test_non_string_passthrough(self):
        assert redact_secrets(None) is None
        assert redact_secrets(42) == 42

    def test_one_very_long_word_does_not_hold_up_the_hook(self):
        for word in ("a-", "-pw ", "mysql ", "password=\\", "x://a:", "mysql -p\"", "password='\\", "-u '", 'token:"\\'):
            started = time.perf_counter()
            redact_secrets(word * (60_000 // len(word)))
            assert time.perf_counter() - started < 5, word  # was minutes


class TestLinksThatAreTheCredential:
    @pytest.mark.parametrize("before, secret, after", [
        ("https://b.s3.amazonaws.com/k?X-Amz-Date=1&X-Amz-Signature=", "fe5f80f77d5fa3be", "&x=1"),
        ("https://storage.googleapis.com/b/o?X-Goog-Signature=", "abcdef0123456789", ""),
        ("https://a.blob.core.windows.net/c/b?sv=2024&sig=", "abcDEF123%2Bxyz%3D", "&se=2026"),
        ("https://d.cloudfront.net/x?Expires=1&Signature=", "abcDEF123~xyz-__", "&Key-Pair-Id=K1"),
        (r"https://d.cloudfront.net/x?Expires=1\u0026Signature=", "abcDEF123~xyz-__", r"\u0026a=1"),
        ("https://hooks.slack.com/" "services/", "T0000/B0000/notarealtoken", " done"),
        ("https://discord.com/api/" "webhooks/", "12345/not-a-real_token", ""),
        ("https://example.webhook.office.com/", "webhookb2/not-a-real@token/x", '"}'),
        ("https://api.telegram.org/bot", "12345:not-a-real-token/sendMessage", " -d x"),
    ])
    def test_the_secret_part_goes_and_the_rest_stays(self, before, secret, after):
        assert redact_secrets(before + secret + after) == before + REDACTED + after

    @pytest.mark.parametrize("text", [
        "sig = inspect.signature(handler)",
        "the method signature: load(int $id, string $name)",
        "https://example.com/list?design=marketing-2026&page=2",
        "https://api.slack.com/messaging/webhooks",
        "https://discord.com/developers/docs/resources/webhook",
    ])
    def test_ordinary_text_and_links_stay(self, text):
        assert redact_secrets(text) == text

    def test_a_long_link_takes_no_time(self):
        start = time.perf_counter()
        redact_secrets("https://a.b/?" + "&sig" * 25_000 + "?" * 25_000 + "a-." * 25_000)
        assert time.perf_counter() - start < 2


class TestValuesThatWereCutShort:
    @pytest.mark.parametrize("before, secret, after", [
        ("password: ", "Xy&zLong123", ""),
        ("password: ", "hunter2;tail", " next"),
        ("DB_PASSWORD=", "Xy&zLong123", "\nAPP_ENV=dev"),
        ("DB_PASSWORD=", "ab;cdEF&gh1", ""),
        ("https://x.y/?access_token=", "abcd1234", "&page=2"),
        ("API_TOKEN=", "abcd1234", " && ls"),
        ("API_TOKEN=", "abcd1234", "; ls"),
    ])
    def test_a_separator_inside_the_value_does_not_end_it(self, before, secret, after):
        assert redact_secrets(before + secret + after) == before + REDACTED + after

    @pytest.mark.parametrize("before, secret, after", [
        ("- **Password:** ", "hunter2-abc", " (staging)"),
        ("- **Password**: ", "hunter2-abc", ""),
        ("- `DB_PASSWORD`: ", "hunter2-abc", ""),
        ("- `DB_PASSWORD` = ", "`hunter2-abc`", ""),
        ("- _API key:_ ", "abcd1234", ""),
        ("The API key: ", "abcd1234", " works"),
    ])
    def test_a_name_in_markdown(self, before, secret, after):
        assert redact_secrets(before + secret + after) == before + REDACTED + after

    @pytest.mark.parametrize("newline", ["\n", "\\n"])
    @pytest.mark.parametrize("end", ["-----END PGP PRIVATE KEY BLOCK----- done", ""])
    def test_a_pgp_private_key(self, newline, end):
        key = newline.join([
            "-----BEGIN PGP " "PRIVATE KEY BLOCK-----", "Version: GnuPG v2.0.22 (GNU/Linux)",
            "Comment: made for a test", "", "lQOYBF+notAKey/123", "=abcd", end,
        ])
        out = redact_secrets("key " + key)
        assert out.startswith("key " + REDACTED)
        assert "notAKey" not in out and "abcd" not in out
        assert out.endswith("done") == bool(end)

    def test_ordinary_markdown_stays(self):
        text = "**Token budget** is 4000. `api_key` is read from the env; the password field is hidden."
        assert redact_secrets(text) == text


class TestLinksInPhpJson:
    """``json_encode`` escapes every slash."""

    @pytest.mark.parametrize("slash", [r"\/", r"\\/"])
    @pytest.mark.parametrize("before, secret, after", [
        ("https://hooks.slack.com/" "services/", "T0000/B0000/notarealtoken", '"}'),
        ("https://discord.com/api/v10/" "webhooks/", "12345/not-a-real_token", '"}'),
        ("https://example.webhook.office.com/", "webhookb2/not-a-real@token/x", '"}'),
        ("https://hooks.zapier.com/hooks/", "catch/12345/notreal/", '"}'),
        ("https://api.telegram.org/file/bot", "12345:not-a-real-token/doc.pdf", '"}'),
        ("https://b.s3.amazonaws.com/k?X-Amz-Signature=", "fe5f80f77d5fa3be", '"}'),
        ("mysql://app:", "Pa55word", '@127.0.0.1:3306/db"}'),
        ("https://", "notarealtoken12345", '@example.com/x.git"}'),
    ])
    def test_the_secret_part_goes(self, slash, before, secret, after):
        text, expected = (
            ('{"url": "' + before + part + after).replace("/", slash) for part in (secret, REDACTED)
        )
        assert redact_secrets(text) == expected
