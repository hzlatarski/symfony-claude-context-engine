from __future__ import annotations

import threading
from typing import Any

from pynput import keyboard


class HotkeyListener:
    """Turns the global hotkey into start/stop events.

    Whether a recording runs is read from ``start_record_event`` — set from the
    first press until the app has handled the stop. A flag of its own went
    stale as soon as the pill's Stop or Cancel button ended a recording, and
    the next press of the hotkey then did nothing.
    """

    def __init__(
        self,
        state: Any,
        hotkey: str = "<ctrl>+<cmd>",
        hotkey_mode: str = "click_toggle",
    ) -> None:
        self._state = state
        self._hotkey = hotkey
        self._hotkey_mode = hotkey_mode
        self._lock = threading.Lock()
        self._listener: keyboard.Listener | None = None

    def start(self) -> None:
        if self._hotkey_mode == "hold":
            self._listener = self._hold_listener()
        else:
            self._listener = keyboard.GlobalHotKeys({self._hotkey: self._on_activate})
        self._listener.daemon = True
        self._listener.start()

    def _hold_listener(self) -> keyboard.Listener:
        """``GlobalHotKeys`` only reports the press; holding needs the release."""
        keys = keyboard.HotKey.parse(self._hotkey)
        combination = keyboard.HotKey(keys, self._on_press)

        def on_press(key: Any) -> None:
            combination.press(listener.canonical(key))

        def on_release(key: Any) -> None:
            key = listener.canonical(key)
            combination.release(key)
            if key in keys:
                self._on_release()

        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        return listener

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def _on_activate(self) -> None:
        with self._lock:
            if self._state.start_record_event.is_set():
                self._state.stop_record_event.set()
            elif not self._state.is_snoozed():
                self._state.start_record_event.set()

    def _on_press(self) -> None:
        with self._lock:
            if not self._state.start_record_event.is_set() and not self._state.is_snoozed():
                self._state.start_record_event.set()

    def _on_release(self) -> None:
        with self._lock:
            if self._state.start_record_event.is_set():
                self._state.stop_record_event.set()
