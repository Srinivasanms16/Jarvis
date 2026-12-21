"""Non-negotiable safety: risk classification, HUD approval gate, emergency stop, Esc + mouse-move override."""
from __future__ import annotations

import contextlib
import itertools
import logging
import math
import re
import threading
import time

log = logging.getLogger(__name__)


class StopRequested(Exception):
    """Raised inside automation when the user aborts (Esc, mouse move, stop button/hotkey)."""


# Tools that always need approval, and tools that are low-level automation (guarded by Esc/mouse watchdog).
ALWAYS_HIGH = {"delete_path", "run_shell", "kill_process", "send_email"}
AUTOMATION_TOOLS = {"click", "type_text", "press_keys", "scroll", "drag"}
SUBMIT_KEYS = re.compile(r"^(enter|return|ctrl\+enter|ctrl\+return|alt\+s|ctrl\+shift\+enter)$", re.I)


class Safety:
    def __init__(self, get_cfg, emit):
        self._get_cfg = get_cfg          # -> dict of [safety]
        self._emit = emit
        self.stop_event = threading.Event()
        self._approvals: dict[str, dict] = {}
        self._ids = itertools.count(1)
        self._armed = 0
        self._arm_lock = threading.Lock()
        self._esc_hook = None
        self._own_move = False
        self._grace_until = 0.0
        self._last_pos = None
        self.stop_reason = ""

    # ── stop handling ──
    def reset(self) -> None:
        self.stop_event.clear()
        self.stop_reason = ""

    def stop(self, reason: str = "Stopped") -> None:
        if not self.stop_event.is_set():
            self.stop_reason = reason
            self.stop_event.set()
            log.warning("STOP: %s", reason)
            self._emit("override", {"reason": reason})
        for pending in list(self._approvals.values()):
            pending["result"] = False
            pending["event"].set()

    def check(self) -> None:
        if self.stop_event.is_set():
            raise StopRequested(self.stop_reason or "Stopped")

    # ── risk classification ──
    def blocked_shell_reason(self, command: str) -> str | None:
        for pattern in self._get_cfg().get("blocked_shell_patterns", []):
            if re.search(pattern, command or "", re.I):
                return f"Blocked: matches a destructive-command pattern ({pattern})."
        return None

    def classify(self, tool: str, args: dict, active_window: str = "") -> tuple[str, str]:
        """Return ('low'|'medium'|'high', reason)."""
        cfg = self._get_cfg()
        keywords = [k.lower() for k in cfg.get("high_risk_keywords", [])]
        messaging = [w.lower() for w in cfg.get("messaging_windows", [])]
        in_messaging = any(w in (active_window or "").lower() for w in messaging)

        if tool in ALWAYS_HIGH:
            return "high", {
                "delete_path": "Deletes a file or folder",
                "run_shell": "Runs a shell command",
                "kill_process": "Force-closes a program (unsaved work is lost)",
                "send_email": "Sends an email",
            }[tool]

        text_blob = " ".join(str(v) for v in args.values()).lower()
        hit = next((k for k in keywords if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text_blob)), None)
        if tool in ("click", "type_text", "press_keys") and hit:
            return "high", f"Looks like a '{hit}' action (sending, paying or deleting)"
        if tool == "type_text" and args.get("press_enter") and in_messaging:
            return "high", f"Sends a message in {active_window}"
        if tool == "press_keys" and SUBMIT_KEYS.match(str(args.get("keys", "")).strip()) and in_messaging:
            return "high", f"Sends a message in {active_window}"
        if tool in AUTOMATION_TOOLS or tool in ("close_app", "window_action", "lock_screen"):
            return "medium", ""
        return "low", ""

    # ── approval gate ──
    def request_approval(self, tool: str, args: dict, reason: str) -> bool:
        self.check()
        approval_id = f"a{next(self._ids)}"
        timeout = float(self._get_cfg().get("approval_timeout_seconds", 90))
        entry = {"event": threading.Event(), "result": False}
        self._approvals[approval_id] = entry
        self._emit("approval", {"id": approval_id, "tool": tool, "args": args, "reason": reason, "timeout": timeout})
        entry["event"].wait(timeout)
        self._approvals.pop(approval_id, None)
        self._emit("approval_clear", {"id": approval_id})
        self.check()
        return bool(entry["result"])

    def resolve(self, approval_id: str, approved: bool) -> None:
        entry = self._approvals.get(approval_id)
        if entry:
            entry["result"] = approved
            entry["event"].set()

    # ── automation guard: Esc + mouse-move watchdog ──
    @contextlib.contextmanager
    def automation(self):
        self._arm()
        try:
            self.check()
            yield
        finally:
            self._disarm()

    @contextlib.contextmanager
    def own_mouse(self):
        """Wrap Jarvis' own mouse moves so the watchdog doesn't mistake them for the user."""
        self._own_move = True
        try:
            yield
        finally:
            self._own_move = False
            self._grace_until = time.time() + 0.3

    def _arm(self) -> None:
        with self._arm_lock:
            self._armed += 1
            if self._armed > 1:
                return
            cfg = self._get_cfg()
            if cfg.get("esc_stops_automation", True):
                try:
                    import keyboard

                    self._esc_hook = keyboard.add_hotkey("esc", lambda: self.stop("Esc pressed"))
                except Exception:
                    log.exception("could not hook Esc")
            if cfg.get("pause_on_mouse_move", True):
                self._last_pos = None
                threading.Thread(target=self._watch_mouse, name="mouse-watchdog", daemon=True).start()

    def _disarm(self) -> None:
        with self._arm_lock:
            self._armed = max(0, self._armed - 1)
            if self._armed:
                return
            if self._esc_hook is not None:
                try:
                    import keyboard

                    keyboard.remove_hotkey(self._esc_hook)
                except (KeyError, ValueError):
                    pass
                self._esc_hook = None

    def _watch_mouse(self) -> None:
        import win32api

        threshold = float(self._get_cfg().get("mouse_move_threshold_px", 25))
        while self._armed and not self.stop_event.is_set():
            pos = win32api.GetCursorPos()
            if self._own_move or time.time() < self._grace_until or self._last_pos is None:
                self._last_pos = pos
            elif math.dist(pos, self._last_pos) > threshold:
                self.stop("You moved the mouse — automation paused")
                return
            time.sleep(0.03)
