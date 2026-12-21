"""Global hotkeys: hold-to-talk, show/hide, emergency stop (via the `keyboard` library)."""
from __future__ import annotations

import logging
import threading
import time

import keyboard

log = logging.getLogger(__name__)


class Hotkeys:
    def __init__(self, get_cfg, on_toggle, on_stop, on_ptt_start, on_ptt_stop, on_talk_toggle):
        self._get_cfg = get_cfg
        self._on_toggle = on_toggle
        self._on_stop = on_stop
        self._on_ptt_start = on_ptt_start
        self._on_ptt_stop = on_ptt_stop
        self._on_talk_toggle = on_talk_toggle
        self._handles: list = []
        self._ptt_active = False
        self._last_talk = 0.0

    def apply(self) -> list[str]:
        """(Re)register hotkeys from config. Returns combos that failed to register."""
        self.clear()
        cfg = self._get_cfg()
        failed = []
        for combo, handler, suppress in (
            (cfg.get("toggle_window"), self._on_toggle, False),
            (cfg.get("emergency_stop"), lambda: self._on_stop("Emergency stop hotkey"), False),
            (cfg.get("talk_toggle"), self._talk_pressed, True),
            (cfg.get("push_to_talk"), self._ptt_pressed, True),
        ):
            if not combo:
                continue
            try:
                self._handles.append(keyboard.add_hotkey(combo, handler, suppress=suppress, trigger_on_release=False))
            except (ValueError, ImportError) as exc:
                log.warning("hotkey %s failed: %s", combo, exc)
                failed.append(combo)
        return failed

    def clear(self) -> None:
        for handle in self._handles:
            try:
                keyboard.remove_hotkey(handle)
            except (KeyError, ValueError):
                pass
        self._handles.clear()

    def _talk_pressed(self) -> None:
        # Ignore key auto-repeat while the combo is held down.
        now = time.time()
        if now - self._last_talk < 0.6:
            return
        self._last_talk = now
        threading.Thread(target=self._on_talk_toggle, name="talk-toggle", daemon=True).start()

    def _ptt_pressed(self) -> None:
        if self._ptt_active:          # key auto-repeat while held
            return
        self._ptt_active = True
        self._on_ptt_start()
        threading.Thread(target=self._wait_release, name="ptt-release", daemon=True).start()

    def _wait_release(self) -> None:
        main_key = (self._get_cfg().get("push_to_talk") or "space").split("+")[-1].strip()
        time.sleep(0.15)
        while keyboard.is_pressed(main_key):
            time.sleep(0.03)
        self._ptt_active = False
        self._on_ptt_stop()
