"""The flush queue: one worker, no lost turns, no turn summarized twice."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from filelock import FileLock

import flush
import flush_cursor
import pending_flush
import transcript
import utils


def _write_archive(path, turns: int) -> None:
    path.write_text(
        "".join(
            json.dumps({"type": "user", "message": {"role": "user", "content": f"turn-{n}."}}) + "\n"
            for n in range(1, turns + 1)
        ),
        encoding="utf-8",
    )


class Worker:
    """A flush worker whose LLM and vector store are fakes."""

    def __init__(self, tmp_path, monkeypatch) -> None:
        self.dir = tmp_path
        self.archive = tmp_path / "archive.jsonl"
        self.summarized: list[str] = []
        self.indexed = 0
        self.answers: list[str] = []
        self.index_error: Exception | None = None

        async def fake_run_flush(context, _tool_events=""):
            self.summarized.append(context)
            return (self.answers.pop(0) if self.answers else "**Context:** work"), 0.0

        def fake_embed(_path, force=False):
            if self.index_error is not None:
                raise self.index_error
            self.indexed += 1
            return 1

        monkeypatch.setattr(flush, "STATE_DIR", tmp_path)
        monkeypatch.setattr(flush, "STATE_FILE", tmp_path / "last-flush.json")
        monkeypatch.setattr(flush, "WIP_FILE", tmp_path / "wip.md")
        monkeypatch.setattr(flush, "DAILY_DIR", tmp_path / "daily")
        monkeypatch.setattr(flush, "run_flush", fake_run_flush)
        monkeypatch.setattr(flush, "maybe_trigger_compilation", lambda: None)
        monkeypatch.setattr(flush, "_repair_stale_daily_index", lambda: None)
        monkeypatch.setattr(flush, "_clear_stale_daily_index", lambda _name: None)
        monkeypatch.setattr(flush_cursor, "STATE_FILE", tmp_path / "cursors.json")
        monkeypatch.setattr(transcript, "embed_transcript_file", fake_embed)
        monkeypatch.setattr(utils, "embed_daily_file", lambda _path: 1)

    def queue(self, context: str, cursor: int, session: str = "s1", **kwargs):
        name = f"job-{len(list(self.dir.glob('job-*.md')))}-{session}.md"
        context_file = self.dir / name
        context_file.write_text(context, encoding="utf-8")
        pending_flush.queue_pending_flush(context_file, session, cursor, self.archive, **kwargs)
        return context_file

    def cursor(self, session: str = "s1") -> int:
        return flush_cursor.load_cursor(session)

    def attempts(self) -> list[int]:
        return [job["attempts"] for _, job in pending_flush.load_pending_flushes(self.dir)]

    def daily_text(self) -> str:
        return "".join(p.read_text(encoding="utf-8") for p in (self.dir / "daily").glob("*.md"))


@pytest.fixture
def worker(tmp_path, monkeypatch):
    result = Worker(tmp_path, monkeypatch)
    _write_archive(result.archive, 3)
    return result


def test_a_failed_index_keeps_the_summary_and_retries_only_the_index(worker) -> None:
    context_file = worker.queue("turns 1-3", 3)
    worker.index_error = RuntimeError("index unavailable")

    assert flush.drain() is False
    assert worker.cursor() == 3
    assert worker.attempts() == [1]
    assert context_file.exists()

    worker.index_error = None
    assert flush.drain() is True
    assert worker.summarized == ["turns 1-3"], "the same turns were summarized twice"
    assert worker.daily_text().count("**Context:** work") == 1
    assert not context_file.exists()
    assert worker.attempts() == []


def test_a_busy_store_costs_no_attempt(worker) -> None:
    worker.queue("turns 1-3", 3)
    worker.index_error = TimeoutError("write lock is held")

    for _ in range(pending_flush.MAX_FLUSH_ATTEMPTS + 1):
        assert flush.drain() is False

    assert worker.attempts() == [0]


def test_a_failed_summary_keeps_the_cursor_but_indexes_the_transcript(worker) -> None:
    worker.queue("turns 1-3", 3)
    worker.answers = ["FLUSH_ERROR: claude CLI exited 1"]

    assert flush.drain() is False
    assert worker.cursor() == 0
    assert worker.indexed == 1
    assert worker.attempts() == [1]
    assert worker.daily_text() == ""


def test_a_usage_limit_stops_the_worker_without_costing_attempts(worker) -> None:
    worker.queue("first", 3, session="s1", created_at=1.0)
    worker.queue("second", 3, session="s2", created_at=2.0)
    worker.answers = [flush.USAGE_LIMIT_ERROR]

    assert flush.drain() is False
    assert worker.summarized == ["first"]
    assert worker.attempts() == [0, 0]


def test_the_newest_job_of_a_session_covers_the_older_ones(worker) -> None:
    worker.queue("turns 1-2", 2, created_at=1.0)
    worker.queue("turns 1-3", 3, created_at=2.0)
    old = worker.queue("turns 1", 1, created_at=0.0, attempts=pending_flush.MAX_FLUSH_ATTEMPTS)
    other = worker.queue("other session", 3, session="s2", created_at=3.0)
    other_marker = pending_flush.pending_job_path(other)
    assert flush.drain() is True

    assert worker.summarized == ["turns 1-3", "other session"]
    assert worker.cursor() == 3
    assert not other_marker.exists()
    assert not old.exists()
    assert list(worker.dir.glob("*.pending.json*")) == []


def test_turns_flushed_meanwhile_are_not_summarized_again(worker) -> None:
    """The context was cut at turn 0; another job has finished turn 2 since."""
    worker.queue("turns 1-3 as the hook saw them", 3)
    flush_cursor.save_cursor("s1", 2)

    assert flush.drain() is True
    assert len(worker.summarized) == 1
    assert "turn-3." in worker.summarized[0]
    assert "turn-2." not in worker.summarized[0]


@pytest.mark.parametrize(("start", "summarized"), [
    (None, ["stored context"]),  # a job of an older version
    (2, ["stored context"]),  # starts where the cursor is
    (0, []),  # turns 1-2 are in there and already summarized
])
def test_an_unreadable_archive_never_repeats_turns(worker, start, summarized) -> None:
    worker.queue("stored context", 3, start_cursor=start)
    flush_cursor.save_cursor("s1", 2)
    worker.archive.unlink()

    flush.drain()

    assert worker.summarized == summarized
    if not summarized:
        assert worker.attempts() == [1]


def test_a_worker_that_dies_after_the_entry_does_not_repeat_it(worker, monkeypatch) -> None:
    worker.queue("turns 1-3", 3)

    def die(_path):
        raise KeyboardInterrupt

    monkeypatch.setattr(utils, "embed_daily_file", die)
    with pytest.raises(KeyboardInterrupt):
        flush.drain()
    assert worker.cursor() == 3

    monkeypatch.setattr(utils, "embed_daily_file", lambda _path: 1)
    assert flush.drain() is True
    assert worker.daily_text().count("**Context:** work") == 1


def test_the_daily_log_holds_no_credentials(worker) -> None:
    worker.queue("turns 1-3", 3)
    worker.answers = ["**Context:** ran it with DB_PASSWORD=hunter2hunter2"]
    assert flush.drain() is True
    assert "DB_PASSWORD=[REDACTED]" in worker.daily_text()


def test_a_failed_statistic_does_not_fail_the_job(worker, monkeypatch) -> None:
    def refuse(_mutator):
        raise PermissionError("sharing violation")

    monkeypatch.setattr(flush, "update_flush_state", refuse)
    worker.queue("turns 1-3", 3)

    assert flush.drain() is True
    assert worker.cursor() == 3


def test_the_hook_job_does_not_hold_back_a_newer_one(worker) -> None:
    """Two captures of one session; the older one's worker gets the lock first."""
    older = worker.queue("turns 1-2", 2, created_at=1.0)
    worker.queue("turns 1-3", 3, created_at=2.0)

    assert flush.main([str(older), "s1", "2", str(worker.archive)]) == 0

    assert worker.summarized == ["turns 1-3"]
    assert worker.cursor() == 3
    assert list(worker.dir.glob("*.pending.json*")) == []


def test_only_the_job_that_ran_is_charged(worker) -> None:
    worker.queue("turns 1-2", 2, created_at=1.0)
    worker.queue("turns 1-3", 3, created_at=2.0)
    worker.answers = ["FLUSH_ERROR: claude CLI exited 1"]

    assert flush.drain() is False
    assert worker.summarized == ["turns 1-3"]
    assert worker.attempts() == [0, 1]


@pytest.mark.parametrize(("answer", "entry"), [
    ("FLUSH_OK", ""),
    ("FLUSH_OK - nothing but routine edits.", ""),
    ("FLUSH_OK\n\n**Context:** a real entry", "**Context:** a real entry"),
    ("**Context:** how FLUSH_OK works", "**Context:** how FLUSH_OK works"),
])
def test_an_entry_after_the_ok_word_is_kept(answer, entry) -> None:
    assert flush._worth_saving(answer) == entry


def test_flush_ok_advances_the_cursor_and_writes_nothing(worker) -> None:
    worker.queue("small talk", 3)
    worker.answers = ["FLUSH_OK"]

    assert flush.drain() is True
    assert worker.cursor() == 3
    assert worker.daily_text() == ""


def test_a_raw_only_job_is_indexed_and_removed(worker) -> None:
    context_file = worker.queue("", 0)

    assert flush.main([str(context_file), "s1", "0", str(worker.archive)]) == 0
    assert worker.indexed == 1
    assert worker.summarized == []
    assert not context_file.exists()
    assert worker.attempts() == []


def test_the_hook_job_runs_before_the_older_ones(worker) -> None:
    worker.queue("older session", 3, session="old", created_at=1.0)
    mine = worker.queue("this session", 3, session="new", created_at=2.0)

    assert flush.main([str(mine), "new", "3", str(worker.archive)]) == 0
    assert worker.summarized == ["this session", "older session"]


def test_a_second_worker_leaves_the_queue_to_the_first(worker, monkeypatch) -> None:
    worker.queue("turns", 3)
    monkeypatch.setattr(flush, "WORKER_HANDOVER_SECONDS", 0.05)

    with FileLock(str(worker.dir / ".flush-worker.lock")):
        assert flush.main(["--drain"]) == 0

    assert worker.summarized == []
    assert worker.attempts() == [0]


@pytest.mark.parametrize("set_aside", [True, False])
def test_jobs_that_gave_up_can_be_requeued(worker, set_aside) -> None:
    worker.queue("lost turns", 3, attempts=pending_flush.MAX_FLUSH_ATTEMPTS)
    if set_aside:
        assert flush.main(["--drain"]) == 0
        assert worker.summarized == []

    assert flush.main(["--requeue-exhausted"]) == 0
    assert worker.summarized == ["lost turns"]
    assert list(worker.dir.glob("*.pending.json*")) == []


def test_a_record_never_leads_to_a_file_outside_the_queue(worker) -> None:
    """A copied or damaged record may hold any path."""
    outside = worker.dir / "elsewhere" / "keep.md"
    outside.parent.mkdir()
    outside.write_text("keep", encoding="utf-8")
    for cursor in (2, 3):  # one runs, one is covered by it
        marker = pending_flush.queue_pending_flush(
            worker.dir / f"job-{cursor}.md", "s1", cursor, worker.archive, context="turns",
        )
        payload = json.loads(marker.read_text(encoding="utf-8"))
        payload["context_file"] = str(outside)
        marker.write_text(json.dumps(payload), encoding="utf-8")

    assert flush.drain() is True
    assert worker.summarized == ["turns"]
    assert outside.read_text(encoding="utf-8") == "keep"
    assert list(worker.dir.glob("job-*")) == []


@pytest.mark.parametrize("damage", [
    {"session_id": 7}, {"new_cursor": "3"}, {"transcript_archive": None},
    {"context": ["x"]}, {"created_at": "yesterday"}, b"\xff\xfe\xff",
])
def test_a_damaged_record_does_not_stop_the_queue(worker, damage) -> None:
    broken = pending_flush.pending_job_path(worker.queue("broken", 3, session="s0", created_at=1.0))
    if isinstance(damage, bytes):
        broken.write_bytes(damage)
    else:
        record = json.loads(broken.read_text(encoding="utf-8")) | damage
        broken.write_text(json.dumps(record), encoding="utf-8")
    worker.queue("healthy", 3, session="s2", created_at=2.0)

    assert flush.drain() is True
    assert worker.summarized == ["healthy"]
    assert broken.with_name(f"{broken.name}.corrupt").exists()


def test_stale_daily_files_are_indexed_again(tmp_path, monkeypatch) -> None:
    daily = tmp_path / "daily"
    daily.mkdir()
    (daily / "2026-12-01.md").write_text("# log", encoding="utf-8")
    monkeypatch.setattr(flush, "DAILY_DIR", daily)
    monkeypatch.setattr(utils, "STATE_FILE", tmp_path / "state.json")
    utils.update_state(lambda s: s.update(stale_daily_index={"2026-12-01.md": {}, "gone.md": {}}))
    embedded = []
    monkeypatch.setattr(utils, "embed_daily_file", lambda path: embedded.append(path.name))

    flush._repair_stale_daily_index()

    assert embedded == ["2026-12-01.md"]
    assert not utils.load_state().get("stale_daily_index")


@pytest.mark.parametrize(("age", "expected_runs"), [(timedelta(hours=1), 0), (timedelta(hours=4), 1)])
def test_a_changed_log_is_not_compiled_after_every_evening_session(
    age, expected_runs, tmp_path, monkeypatch,
) -> None:
    import subprocess

    now = datetime.now(timezone.utc).astimezone()
    today = f"{now:%Y-%m-%d}.md"
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "compile.py").write_text("", encoding="utf-8")
    (scripts / "state.json").write_text(
        json.dumps({"ingested_daily": {
            today: {"hash": "old", "compiled_at": (now - age).isoformat(timespec="seconds")},
        }}),
        encoding="utf-8",
    )
    (tmp_path / today).write_text("# changed since", encoding="utf-8")
    monkeypatch.setattr(flush, "SCRIPTS_DIR", scripts)
    monkeypatch.setattr(flush, "DAILY_DIR", tmp_path)
    monkeypatch.setattr(flush, "COMPILE_AFTER_HOUR", 0)
    runs = []
    monkeypatch.setattr(subprocess, "Popen", lambda command, **_kwargs: runs.append(command))

    flush.maybe_trigger_compilation()

    assert len(runs) == expected_runs


@pytest.mark.parametrize(("stdout", "stderr", "limit"), [
    ("You've hit your session limit · resets 3pm", "", True),
    ("You've hit your weekly limit · resets Monday", "warning: slow start", True),
    ("Prompt is too long", "", False),
    ("", "rate limiter module loaded", False),
    ("", "warning: " + "x" * 600 + " You've hit your session limit", True),
])
def test_cli_failures_are_reported_from_both_streams(stdout, stderr, limit) -> None:
    from types import SimpleNamespace

    result = SimpleNamespace(stdout=stdout, stderr=stderr)
    detail = utils.cli_failure_detail(result)

    assert stdout in detail and stderr[:400] in detail
    assert len(detail) <= 500
    assert utils.hit_usage_limit(result) is limit
