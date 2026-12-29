from __future__ import annotations

import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

# Make packages importable when run as: uv run python whisper_tray/main.py
_root = Path(__file__).parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "scripts"))

import ctypes
import tkinter as tk

from whisper_tray.app_state import AppState
from whisper_tray.audio_recorder import AudioRecorder
from whisper_tray.history import History, HistoryEntry
from whisper_tray.hotkey_listener import HotkeyListener
from whisper_tray.injector import inject
from whisper_tray.pill import Pill
from whisper_tray.settings import DEFAULTS, is_first_run, load_settings, save_settings
from whisper_tray.settings_window import FirstRunWizard, SettingsWindow
from whisper_tray.tray import TrayIcon

logger = logging.getLogger(__name__)


def _run_enhance_task(
    audio: bytes,
    *,
    mode: str,
    language: str,
    history: History,
    cancel_event: threading.Event,
    pill_ref: list,
    settings: dict,
    target_hwnd: int = 0,
    inject_fn: Callable | None = None,
    enhance_fn: Callable | None = None,
    no_speech_cls: type[Exception] | None = None,
    on_history_updated: Callable | None = None,
    on_finished: Callable | None = None,
) -> None:
    """Run the enhance pipeline in a background thread.

    ``cancel_event`` belongs to this recording alone. The start/stop events do
    not: the user may already be recording the next one, so they are left alone.

    Accepts injectable enhance_fn, inject_fn, and no_speech_cls so unit tests
    can exercise all branches without hitting real LLM/audio APIs.
    """
    if inject_fn is None:
        inject_fn = inject
    if enhance_fn is None or no_speech_cls is None:
        from whisper.orchestrator import enhance_from_audio, NoSpeechError  # type: ignore[import]
        if enhance_fn is None:
            enhance_fn = enhance_from_audio
        if no_speech_cls is None:
            no_speech_cls = NoSpeechError
    assert enhance_fn is not None
    assert no_speech_cls is not None

    _mode_map = {"raw": "verbatim", "context": "rewrite"}
    orchestrator_mode = _mode_map.get(mode, mode)
    logger.info("enhance task starting: mode=%s bytes=%d lang=%s", orchestrator_mode, len(audio), language)
    try:
        _t0 = time.monotonic()
        result = enhance_fn(audio=audio, mode=orchestrator_mode, language=language)
        logger.info("enhance task done: %.1fs mode_out=%s transcript_len=%d prompt_len=%d",
                    time.monotonic() - _t0, result.mode, len(result.transcript), len(result.enhanced_prompt))
        entry = HistoryEntry(
            transcript=result.transcript,
            enhanced_prompt=result.enhanced_prompt,
            mode=result.mode,
        )
        history.append(entry)
        if on_history_updated:
            on_history_updated()
        if not cancel_event.is_set():
            if pill_ref[0]:
                pill_ref[0].show_done()
            inject_fn(result.enhanced_prompt, settings, target_hwnd=target_hwnd)
    except no_speech_cls:
        logger.info("No speech detected in audio")
        if pill_ref[0]:
            pill_ref[0].show_error("No speech detected", duration_ms=1500)
    except Exception as exc:
        import traceback
        traceback.print_exc()  # always visible in terminal regardless of logging setup
        logger.exception("enhance pipeline failed")
        if pill_ref[0]:
            pill_ref[0].show_error(f"Error: {exc}"[:40], duration_ms=2000)
    finally:
        if on_finished:
            on_finished()


def _recording_context(state: AppState) -> dict:
    """What belongs to the recording that just ended, read now.

    When the worker gets to it, the user may already be recording for another
    window, and the text would be pasted there.
    """
    return {
        "mode": state.current_mode,
        "language": state.settings.get("language", "auto"),
        "settings": dict(state.settings),
        "target_hwnd": state.target_hwnd,
        "cancel_event": state.cancel_event,
    }


def main() -> None:
    # File logging — full tracebacks go to ~/.whisper_tray.log
    _log_path = Path.home() / ".whisper_tray.log"
    _fh = logging.FileHandler(str(_log_path), encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    # Hook the file + console handlers onto BOTH our own package AND the whisper
    # orchestrator — otherwise per-step pipeline logs never land in the log file
    # and silent hangs look identical to silent hangs.
    _stream = logging.StreamHandler()
    for _pkg in ("whisper_tray", "whisper"):
        _pkg_logger = logging.getLogger(_pkg)
        _pkg_logger.setLevel(logging.DEBUG)
        if not _pkg_logger.handlers:
            _pkg_logger.addHandler(_fh)
            _pkg_logger.addHandler(_stream)

    root = tk.Tk()
    root.withdraw()  # hide root window — only the pill and dialogs are shown

    settings = load_settings()
    history = History()
    state = AppState(settings=settings, history=history)

    recorder = AudioRecorder(device=settings.get("microphone", "auto"))
    state.recorder = recorder

    executor = ThreadPoolExecutor(max_workers=1)
    nonlocal_pill: list[Pill | None] = [None]  # mutable cell so closures can reassign
    _active_recording = [False]  # one-shot guard: prevents re-firing every 50 ms

    def _reset_recording() -> None:
        """Back to idle, ready for the next press of the hotkey."""
        recorder.cancel()
        _active_recording[0] = False
        state.stop_record_event.clear()
        state.start_record_event.clear()
        tray.set_recording(False)

    def on_cancel() -> None:
        # Stays set: an enhancement that is already running checks it before it
        # pastes. The next recording gets an event of its own.
        state.cancel_event.set()
        _reset_recording()
        if nonlocal_pill[0]:
            nonlocal_pill[0].hide()

    def on_stop() -> None:
        state.stop_record_event.set()

    def on_mode_change(mode: str) -> None:
        state.current_mode = mode
        # Persist so the next launch starts in the user's last-used mode.
        # The pill toggles mode during recording; each click saves — on SSD
        # this is sub-millisecond and not worth debouncing.
        if state.settings.get("enhancement_mode") != mode:
            state.settings["enhancement_mode"] = mode
            try:
                save_settings(state.settings)
            except OSError as exc:
                logger.warning("failed to persist enhancement_mode=%s: %s", mode, exc)

    def on_settings() -> None:
        def apply_new_settings(new_settings: dict) -> None:
            # Capture the currently-working hotkey BEFORE we overwrite state,
            # so we have a known-good fallback if the new one fails to register.
            prev_hotkey = listener._hotkey
            prev_mode = listener._hotkey_mode

            state.settings.update(new_settings)
            listener.stop()
            listener._hotkey = new_settings.get("hotkey", prev_hotkey)
            listener._hotkey_mode = new_settings.get("hotkey_mode", prev_mode)
            try:
                listener.start()
            except Exception as exc:
                logger.warning("new hotkey %r failed to register (%s); rolling back to %r",
                               listener._hotkey, exc, prev_hotkey)
                # Roll back to what was working a moment ago.
                listener._hotkey = prev_hotkey
                listener._hotkey_mode = prev_mode
                state.settings["hotkey"] = prev_hotkey
                state.settings["hotkey_mode"] = prev_mode
                try:
                    listener.start()
                except Exception as exc2:
                    logger.error("previous hotkey %r also failed (%s); hotkey disabled",
                                 prev_hotkey, exc2)
            mic = new_settings.get("microphone", "auto")
            recorder._device = None if mic == "auto" else mic

        root.after(0, lambda: SettingsWindow(root, state.settings, apply_new_settings))

    def on_paste_last() -> None:
        last = history.last()
        if last:
            inject(last.enhanced_prompt, state.settings)

    def on_quit() -> None:
        listener.stop()
        tray.stop()
        executor.shutdown(wait=False)
        root.quit()

    tray = TrayIcon(
        app_state=state,
        on_settings=on_settings,
        on_paste_last=on_paste_last,
        on_quit=on_quit,
    )

    listener = HotkeyListener(
        state=state,
        hotkey=settings.get("hotkey", DEFAULTS["hotkey"]),
        hotkey_mode=settings.get("hotkey_mode", DEFAULTS["hotkey_mode"]),
    )

    def _create_pill() -> Pill:
        return Pill(
            root=root,
            on_cancel=on_cancel,
            on_stop=on_stop,
            on_mode_change=on_mode_change,
            initial_mode=state.current_mode,
            mode_lock=state.settings.get("mode_lock_enabled", False),
            level_queue=recorder.level_queue,
            on_quit=on_quit,
        )

    def _submit_enhance(audio: bytes) -> None:
        def on_finished() -> None:
            if not _active_recording[0]:
                tray.set_recording(False)

        executor.submit(
            _run_enhance_task,
            audio,
            **_recording_context(state),
            history=history,
            pill_ref=nonlocal_pill,
            on_history_updated=tray.update_menu,
            on_finished=on_finished,
        )

    def _handle_events() -> None:
        if state.start_record_event.is_set() and not state.stop_record_event.is_set():
            if not _active_recording[0]:
                _active_recording[0] = True
                state.cancel_event = threading.Event()
                try:
                    state.target_hwnd = ctypes.windll.user32.GetForegroundWindow()
                except Exception:
                    state.target_hwnd = 0
                if nonlocal_pill[0] is None:
                    nonlocal_pill[0] = _create_pill()
                tray.set_recording(True)
                nonlocal_pill[0].show_recording()
                recorder.start()

        if state.stop_record_event.is_set():
            state.stop_record_event.clear()
            if not state.start_record_event.is_set():
                return
            state.start_record_event.clear()
            _active_recording[0] = False
            audio = recorder.stop()
            tray.set_recording(False)
            if audio:
                tray.set_processing()
                if nonlocal_pill[0]:
                    nonlocal_pill[0].show_processing()
                _submit_enhance(audio)
            elif nonlocal_pill[0]:
                nonlocal_pill[0].hide()

    def poll() -> None:
        try:
            _handle_events()
        except Exception as exc:  # e.g. the microphone was unplugged
            logger.exception("recording failed")
            _reset_recording()
            if nonlocal_pill[0]:
                nonlocal_pill[0].show_error(f"Error: {exc}"[:40], duration_ms=2000)
        finally:
            # Always: without the next tick the app no longer reacts to anything.
            root.after(50, poll)

    def start_app() -> None:
        tray.start()
        try:
            listener.start()
        except Exception as exc:
            # Bad hotkey in settings.json must never crash startup — log a
            # single warning line (no traceback — this is handled) and fall
            # back to the compiled-in default so the user can fix it through
            # the settings window.
            logger.warning("startup hotkey %r invalid (%s); falling back to %r",
                           listener._hotkey, exc, DEFAULTS["hotkey"])
            listener._hotkey = DEFAULTS["hotkey"]
            listener._hotkey_mode = DEFAULTS["hotkey_mode"]
            state.settings["hotkey"] = DEFAULTS["hotkey"]
            state.settings["hotkey_mode"] = DEFAULTS["hotkey_mode"]
            try:
                listener.start()
            except Exception as exc2:
                logger.error("default hotkey %r also failed (%s); hotkey disabled",
                             DEFAULTS["hotkey"], exc2)
        poll()
        if is_first_run():
            def on_wizard_done(new_settings: dict) -> None:
                state.settings.update(new_settings)
                listener.stop()
                listener._hotkey = new_settings["hotkey"]
                listener.start()
            FirstRunWizard(root, state.settings, on_wizard_done)

    root.after(0, start_app)
    root.mainloop()


if __name__ == "__main__":
    main()
