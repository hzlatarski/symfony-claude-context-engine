"""The hotkey, as the user sees it: which press starts, which one stops."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from pynput import keyboard

from whisper_tray.hotkey_listener import HotkeyListener


@pytest.fixture
def state():
    return SimpleNamespace(
        start_record_event=threading.Event(),
        stop_record_event=threading.Event(),
        snoozed=False,
        is_snoozed=lambda: state_ref[0].snoozed,
    )


state_ref: list = [None]


@pytest.fixture(autouse=True)
def _bind(state):
    state_ref[0] = state


def _app_handles_stop(state) -> None:
    """What main.poll does when a recording ends, whoever ended it."""
    state.start_record_event.clear()
    state.stop_record_event.clear()


def test_first_press_starts_second_press_stops(state):
    listener = HotkeyListener(state)
    listener._on_activate()
    assert state.start_record_event.is_set() and not state.stop_record_event.is_set()
    listener._on_activate()
    assert state.stop_record_event.is_set()


def test_the_hotkey_works_after_the_pill_button_ended_the_recording(state):
    listener = HotkeyListener(state)
    listener._on_activate()
    _app_handles_stop(state)  # Stop or Cancel on the pill, not the hotkey
    listener._on_activate()
    assert state.start_record_event.is_set() and not state.stop_record_event.is_set()


def test_snooze_blocks_a_start_but_not_a_stop(state):
    listener = HotkeyListener(state)
    state.snoozed = True
    listener._on_activate()
    assert not state.start_record_event.is_set()
    state.snoozed = False
    listener._on_activate()
    state.snoozed = True
    listener._on_activate()
    assert state.stop_record_event.is_set()


def test_hold_mode_records_from_press_to_release(state, monkeypatch):
    """Drives the real pynput key matching, without a system-wide listener."""
    handlers = {}

    class FakeListener:
        def __init__(self, on_press, on_release):
            handlers.update(press=on_press, release=on_release)

        canonical = staticmethod(lambda key: key)

        def start(self):
            pass

    monkeypatch.setattr(keyboard, "Listener", FakeListener)
    HotkeyListener(state, hotkey="<ctrl>+<alt>", hotkey_mode="hold").start()

    handlers["press"](keyboard.Key.ctrl)
    assert not state.start_record_event.is_set()
    handlers["press"](keyboard.Key.alt)
    handlers["press"](keyboard.Key.alt)  # key repeat while held
    assert state.start_record_event.is_set() and not state.stop_record_event.is_set()
    handlers["release"](keyboard.Key.shift)
    assert not state.stop_record_event.is_set()
    handlers["release"](keyboard.Key.alt)
    assert state.stop_record_event.is_set()


def test_a_release_without_a_recording_does_nothing(state):
    HotkeyListener(state, hotkey_mode="hold")._on_release()
    assert not state.stop_record_event.is_set()
