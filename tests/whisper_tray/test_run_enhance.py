"""Tests for _run_enhance_task — the core enhance pipeline error handling.

All tests inject a fake enhance_fn and no_speech_cls so no real LLM or audio
API is invoked. The focus is on correct pill state transitions, history
recording, inject calls, cancelling, and logging.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest

from whisper_tray.main import _recording_context, _run_enhance_task


@dataclass
class _FakeResult:
    transcript: str = "hello"
    enhanced_prompt: str = "Hello world"
    mode: str = "rewrite"


class _NoSpeech(Exception):
    """Fake NoSpeechError injected instead of the real orchestrator class."""


def _call(
    enhance_fn,
    pill=None,
    cancel: bool = False,
    mode: str = "rewrite",
    language: str = "auto",
):
    """Helper: run _run_enhance_task with fully-mocked dependencies."""
    cancel_event = threading.Event()
    if cancel:
        cancel_event.set()

    pill_ref = [pill if pill is not None else MagicMock()]
    inject_fn = MagicMock()
    history = MagicMock()
    on_finished = MagicMock()

    _run_enhance_task(
        b"audio",
        mode=mode,
        language=language,
        history=history,
        cancel_event=cancel_event,
        on_finished=on_finished,
        pill_ref=pill_ref,
        settings={},
        inject_fn=inject_fn,
        enhance_fn=enhance_fn,
        no_speech_cls=_NoSpeech,
    )
    return history, inject_fn, pill_ref[0], on_finished


# --- success path ---

def test_success_appends_history_injects_and_shows_done():
    enhance = MagicMock(return_value=_FakeResult())
    history, inject_fn, pill, *_ = _call(enhance)

    history.append.assert_called_once()
    inject_fn.assert_called_once_with("Hello world", {}, target_hwnd=0)
    pill.show_done.assert_called_once()


def test_success_cancelled_records_history_but_skips_inject():
    enhance = MagicMock(return_value=_FakeResult())
    history, inject_fn, pill, *_ = _call(enhance, cancel=True)

    history.append.assert_called_once()  # history always recorded
    inject_fn.assert_not_called()
    pill.show_done.assert_not_called()


# --- NoSpeechError path ---

def test_no_speech_shows_correct_pill_message():
    enhance = MagicMock(side_effect=_NoSpeech("silence"))
    history, inject_fn, pill, *_ = _call(enhance)

    history.append.assert_not_called()
    inject_fn.assert_not_called()
    pill.show_error.assert_called_once_with("No speech detected", duration_ms=1500)


def test_no_speech_logs_info(caplog):
    enhance = MagicMock(side_effect=_NoSpeech())
    with patch("whisper_tray.main.logger") as mock_logger:
        _call(enhance)
    assert mock_logger.info.call_count == 2
    assert mock_logger.info.call_args_list[-1].args == ("No speech detected in audio",)


# --- generic Exception path ---

def test_generic_exception_shows_truncated_pill_error():
    long_msg = "Haiku returned non-JSON output: extra extra long error message here"
    enhance = MagicMock(side_effect=ValueError(long_msg))
    _, _, pill, *_ = _call(enhance)

    pill.show_error.assert_called_once()
    msg, = pill.show_error.call_args[0]
    assert len(msg) <= 40
    assert msg.startswith("Error:")


def test_generic_exception_logs_full_traceback():
    enhance = MagicMock(side_effect=RuntimeError("boom"))
    with patch("whisper_tray.main.logger") as mock_logger:
        _call(enhance)
    mock_logger.exception.assert_called_once()
    assert "enhance pipeline failed" in mock_logger.exception.call_args[0][0]


# --- the tray icon returns to idle whatever happened ---

@pytest.mark.parametrize("outcome", [
    {"return_value": _FakeResult()},
    {"side_effect": _NoSpeech()},
    {"side_effect": RuntimeError("boom")},
])
def test_finished_is_always_reported(outcome):
    *_, on_finished = _call(MagicMock(**outcome))
    on_finished.assert_called_once_with()


def test_cancelling_while_it_runs_prevents_the_paste():
    cancel = threading.Event()
    inject_fn = MagicMock()

    def enhance(**_kwargs):
        cancel.set()  # the user presses Cancel while the model is thinking
        return _FakeResult()

    _run_enhance_task(
        b"audio", mode="rewrite", language="auto", history=MagicMock(), cancel_event=cancel,
        pill_ref=[None], settings={}, inject_fn=inject_fn, enhance_fn=enhance, no_speech_cls=_NoSpeech,
    )
    inject_fn.assert_not_called()


# --- None pill guard ---

def test_no_pill_does_not_raise_on_error():
    enhance = MagicMock(side_effect=RuntimeError("boom"))
    # Should complete without AttributeError even though pill is None
    _run_enhance_task(
        b"audio",
        mode="rewrite",
        language="auto",
        history=MagicMock(),
        cancel_event=threading.Event(),
        pill_ref=[None],
        settings={},
        inject_fn=MagicMock(),
        enhance_fn=enhance,
        no_speech_cls=_NoSpeech,
    )


def test_no_pill_does_not_raise_on_no_speech():
    enhance = MagicMock(side_effect=_NoSpeech())
    _run_enhance_task(
        b"audio",
        mode="rewrite",
        language="auto",
        history=MagicMock(),
        cancel_event=threading.Event(),
        pill_ref=[None],
        settings={},
        inject_fn=MagicMock(),
        enhance_fn=enhance,
        no_speech_cls=_NoSpeech,
    )


def test_no_pill_does_not_raise_on_success():
    enhance = MagicMock(return_value=_FakeResult())
    _run_enhance_task(
        b"audio",
        mode="rewrite",
        language="auto",
        history=MagicMock(),
        cancel_event=threading.Event(),
        pill_ref=[None],
        settings={},
        inject_fn=MagicMock(),
        enhance_fn=enhance,
        no_speech_cls=_NoSpeech,
    )


def test_the_next_recording_does_not_change_the_target_of_this_one():
    state = MagicMock(current_mode="rewrite", target_hwnd=11, settings={"language": "en", "auto_paste": True})
    first = _recording_context(state)
    cancel_event = state.cancel_event

    state.target_hwnd, state.current_mode, state.cancel_event = 22, "verbatim", threading.Event()
    state.settings["auto_paste"] = False

    assert first == {
        "mode": "rewrite", "language": "en", "target_hwnd": 11, "cancel_event": cancel_event,
        "settings": {"language": "en", "auto_paste": True},
    }
