"""J.A.R.V.I.S — Windows desktop assistant (pywebview + WebView2 HUD).

Run from source:  python main.py [--debug]
Build:            build.bat
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import queue
import sys
import threading
import time
from logging.handlers import RotatingFileHandler

import webview

from backend import pc_control, secrets_store
from backend.brain import Brain
from backend.config import Config
from backend.hotkeys import Hotkeys
from backend.llm import TURBO_PROVIDERS
from backend.paths import LOG_DIR, WEBVIEW_DIR, ensure_dirs, resource_path
from backend.safety import Safety
from backend.vision import ActiveCapture
from backend.voice import VoiceEngine, list_input_devices

APP_TITLE = "Jarvis"
VERSION = "1.0.0"
log = logging.getLogger("jarvis")


# ───────────────────────────── Python → HUD event bridge ─────────────────────────────
class UIBridge:
    """Batches events to every open WebView (main HUD + floating orb), one evaluate_js per ~40 ms per window,
    so 20 Hz mic/speech levels never block worker threads."""

    ORB_EVENTS = {"state", "listening", "speaking", "vad", "mic_level", "tts_level", "reply", "transcript"}

    def __init__(self) -> None:
        self.windows: dict[str, webview.Window] = {}
        self._ready: set[str] = set()
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, name="ui-pump", daemon=True).start()

    def attach(self, name: str, window: webview.Window) -> None:
        with self._lock:
            self.windows[name] = window

    def detach(self, name: str) -> None:
        with self._lock:
            self.windows.pop(name, None)
            self._ready.discard(name)

    def mark_ready(self, name: str) -> None:
        with self._lock:
            self._ready.add(name)

    def emit(self, event: str, data: dict | None = None) -> None:
        self._queue.put((event, data or {}))

    def _pump(self) -> None:
        while True:
            batch = [self._queue.get()]
            time.sleep(0.04)
            while not self._queue.empty():
                batch.append(self._queue.get_nowait())
            # Only the latest level of each kind matters.
            for kind in ("mic_level", "tts_level"):
                latest = [b for b in batch if b[0] == kind][-1:]
                batch = [b for b in batch if b[0] != kind] + latest
            with self._lock:
                targets = [(n, w) for n, w in self.windows.items() if n in self._ready]
            for name, window in targets:
                items = batch if name == "main" else [b for b in batch if b[0] in self.ORB_EVENTS]
                if not items:
                    continue
                payload = json.dumps([{"event": e, "data": d} for e, d in items], ensure_ascii=False)
                try:
                    window.evaluate_js(f"window.J && J.recvMany({payload})")
                except Exception:
                    log.debug("UI emit to %s failed", name, exc_info=True)


# ───────────────────────────── orb → Python API ─────────────────────────────
class OrbApi:
    def __init__(self, app: "JarvisApp"):
        self._app = app

    def ready(self) -> dict:
        self._app.bridge.mark_ready("orb")
        return {"vad": self._app.voice.continuous}

    def toggle_talk(self) -> None:
        self._app._talk_toggle()

    def open_main(self) -> None:
        self._app.show_window()

    def hide_orb(self) -> None:
        self._app.set_orb(False)


# ───────────────────────────── HUD → Python API ─────────────────────────────
class Api:
    """Methods callable from JavaScript as `pywebview.api.<name>(...)`. Private attrs are not exposed."""

    def __init__(self, app: "JarvisApp"):
        self._app = app

    # lifecycle / state
    def ready(self) -> dict:
        self._app.bridge.mark_ready("main")
        return self._app.snapshot()

    def js_error(self, message: str) -> None:
        log.error("HUD: %s", message)

    # commands
    def send_text(self, text: str) -> bool:
        self._app.active_capture.touch()
        return self._app.brain.submit(text.strip()) if text and text.strip() else False

    def stop(self) -> None:
        self._app.safety.stop("Stopped from the HUD")
        self._app.voice.stop_speaking()

    def approve(self, approval_id: str, approved: bool) -> None:
        self._app.safety.resolve(approval_id, bool(approved))

    # voice
    def mic_down(self) -> bool:
        return self._app.voice.start_capture(auto_stop=False)

    def mic_up(self) -> None:
        self._app.voice.stop_capture()

    def mic_click(self) -> bool:
        if self._app.voice.recording:
            self._app.voice.stop_capture()
            return False
        return self._app.voice.start_capture(auto_stop=True)

    def toggle_vad(self, on: bool) -> bool:
        if bool(on) != self._app.voice.continuous:
            self._app._talk_toggle()
        return self._app.voice.continuous

    def tts_done(self) -> None:
        self._app.voice.tts_finished()

    def list_mics(self) -> list[dict]:
        return list_input_devices()

    def add_correction(self, heard: str, meant: str) -> dict:
        heard, meant = heard.strip().lower(), meant.strip()
        if heard and meant and heard != meant.lower():
            self._app.config.update({"voice": {"corrections": {heard: meant}}})
        return self._app.snapshot()

    # backend
    def set_mode(self, mode: str) -> dict:
        self._app.config.update({"brain": {"mode": "turbo" if mode == "turbo" else "local"}})
        self._app.brain.reset_client()
        self._app.brain.warmup()
        return self._app.snapshot()

    def test_backend(self) -> dict:
        try:
            ok, message = self._app.brain.client().health()
        except Exception as exc:
            ok, message = False, str(exc)
        return {"ok": ok, "message": message}

    def set_api_key(self, provider: str, key: str) -> dict:
        secrets_store.set_key(provider, (key or "").strip())
        self._app.brain.reset_client()
        return self._app.snapshot()

    def save_settings(self, partial: dict) -> dict:
        before = self._app.config.data
        corrections = (partial.get("voice") or {}).pop("corrections", None)
        if corrections is not None:
            # Replaced (not merged) so deleted corrections stay deleted.
            self._app.config.set("voice.corrections", corrections)
        self._app.config.update(partial)
        self._app.apply_settings(before)
        return self._app.snapshot()

    # vision
    def capture_now(self) -> bool:
        self._app.brain.capture_frame()
        return True

    def set_vision_active(self, on: bool) -> bool:
        self._app.config.update({"vision": {"active_mode": bool(on)}})
        self._app.active_capture.set_enabled(bool(on))
        return bool(on)

    # window
    def win_minimize(self) -> None:
        self._app.window.minimize()

    def win_toggle_max(self) -> None:
        self._app.toggle_maximize()

    def win_hide(self) -> None:
        self._app.hide_window()

    def win_close(self) -> None:
        if self._app.config.get("app.close_to_tray", True):
            self._app.hide_window()
        else:
            self._app.quit()

    def open_logs(self) -> None:
        os.startfile(str(LOG_DIR))


# ───────────────────────────── application ─────────────────────────────
class JarvisApp:
    def __init__(self) -> None:
        self.config = Config()
        self.bridge = UIBridge()
        emit = self.bridge.emit
        self.safety = Safety(lambda: {**self.config.section("safety"),
                                      "esc_stops_automation": self.config.get("hotkeys.esc_stops_automation", True)}, emit)
        pc_control.init(self.safety, APP_TITLE)
        self.voice = VoiceEngine(lambda: self.config.section("voice"), emit, self._on_transcript)
        self.brain = Brain(self.config, self.safety, emit, self.voice)
        self.active_capture = ActiveCapture(lambda: self.config.section("vision"),
                                            lambda f: emit("frame", {"thumb": f.thumb_b64, "w": f.screen_width, "h": f.screen_height, "ts": f.ts, "auto": True}))
        self.brain.on_activity = self.active_capture.touch
        self.voice.on_interrupt = self.safety.stop          # saying "stop" / "cancel" aborts the running task
        self.hotkeys = Hotkeys(lambda: self.config.section("hotkeys"), self.toggle_window, self.safety.stop,
                               self._ptt_start, self.voice.stop_capture, self._talk_toggle)
        self.window: webview.Window | None = None
        self.orb: webview.Window | None = None
        self._orb_save_timer: threading.Timer | None = None
        self.tray = None
        self._maximized = False
        self._quitting = False
        self._visible = not bool(self.config.get("app.start_hidden"))

    # ── wiring ──
    def _on_transcript(self, text: str, lang: str) -> None:
        self.active_capture.touch()
        self.brain.submit(text, lang)

    def _ptt_start(self) -> None:
        if self.config.get("voice.stt_enabled", True):
            self.voice.start_capture(auto_stop=False)

    def _talk_toggle(self) -> None:
        if not self.config.get("voice.stt_enabled", True):
            self.bridge.emit("toast", {"text": "Speech recognition is off — enable it in Settings → Voice.", "kind": "warn"})
            return
        if self.voice.continuous:
            self.voice.end_conversation(why="stopped")
        else:
            self.voice.stop_speaking()
            self.voice.set_continuous(True)

    def snapshot(self) -> dict:
        cfg = self.config.data
        mics = list_input_devices()
        return {
            "version": VERSION,
            "config": cfg,
            "providers": {k: {"label": v["label"], "model": v["model"], "key_url": v["key_url"],
                              "has_key": secrets_store.has_key(k, v.get("env"))} for k, v in TURBO_PROVIDERS.items()},
            "mics": mics,
            "has_mic": bool(mics),
            "stt_status": self.voice.stt_status,
            "stt_message": self.voice.stt_message,
            "vad": self.voice.continuous,
            "busy": self.brain.busy,
        }

    def apply_settings(self, before: dict) -> None:
        failed = self.hotkeys.apply()
        if failed:
            self.bridge.emit("toast", {"text": f"Hotkey unavailable: {', '.join(failed)}", "kind": "warn"})
        new = self.config.data
        if (before["voice"].get("whisper_model"), before["voice"].get("stt_enabled")) != (new["voice"].get("whisper_model"), new["voice"].get("stt_enabled")):
            self.voice.reload()
        if before["brain"] != new["brain"] or before["local"] != new["local"] or before["turbo"] != new["turbo"]:
            self.brain.reset_client()
            self.brain.warmup()
        self.active_capture.set_enabled(bool(new["vision"].get("active_mode")))
        if before["voice"].get("continuous_vad") != new["voice"].get("continuous_vad"):
            self.voice.set_continuous(bool(new["voice"].get("continuous_vad")))
        if before["app"].get("show_orb") != new["app"].get("show_orb"):
            self.set_orb(bool(new["app"].get("show_orb")))

    # ── floating orb (mini dock window) ──
    ORB_SIZE = (200, 236)

    def _default_orb_position(self) -> tuple[int, int]:
        import win32api

        scale = ctypes.windll.user32.GetDpiForSystem() / 96
        left, top, right, bottom = win32api.GetMonitorInfo(win32api.MonitorFromPoint((0, 0), 1))["Work"]
        return int(right / scale) - self.ORB_SIZE[0] - 24, int(bottom / scale) - self.ORB_SIZE[1] - 24

    def _visible_orb_position(self) -> tuple[int, int]:
        """Saved position if it's still on a connected monitor (screens change), else bottom-right."""
        import win32api

        x, y = self.config.get("app.orb_x"), self.config.get("app.orb_y")
        if isinstance(x, int) and isinstance(y, int):
            scale = ctypes.windll.user32.GetDpiForSystem() / 96
            try:
                win32api.MonitorFromPoint((int((x + 90) * scale), int((y + 90) * scale)), 0)   # 0 = MONITOR_DEFAULTTONULL
                return x, y
            except win32api.error:
                pass
        return self._default_orb_position()

    def set_orb(self, on: bool) -> None:
        if bool(self.config.get("app.show_orb")) != on:
            self.config.update({"app": {"show_orb": on}})
        if on and self.orb is None:
            x, y = self._visible_orb_position()
            self.orb = webview.create_window(
                "Jarvis Orb", url=str(resource_path("ui", "orb.html")), js_api=OrbApi(self),
                width=self.ORB_SIZE[0], height=self.ORB_SIZE[1], min_size=self.ORB_SIZE, x=x, y=y, resizable=False, frameless=True, easy_drag=True,
                on_top=True, shadow=False, focus=False, background_color="#02060d",
            )
            self.orb.events.moved += self._on_orb_moved
            self.orb.events.loaded += self._shape_orb
            self.orb.events.closed += lambda: self.bridge.detach("orb")
            self.bridge.attach("orb", self.orb)
        elif not on and self.orb is not None:
            orb, self.orb = self.orb, None
            self.bridge.detach("orb")
            orb.destroy()
        if self.tray:
            self.tray.update_menu()

    def _shape_orb(self) -> None:
        """Clip the orb window to a circle + caption pill (true per-pixel transparency is unreliable in WebView2)."""
        import win32con
        import win32gui

        hwnd = win32gui.FindWindow(None, "Jarvis Orb")
        if not hwnd:
            return
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
        w, h = right - left, bottom - top
        s = w / self.ORB_SIZE[0]                              # logical → physical pixels
        d = min(w - 8 * s, h - 46 * s)                        # orb circle diameter (fits above the caption pill)
        cx = w / 2
        circle = win32gui.CreateEllipticRgnIndirect((round(cx - d / 2), round(4 * s), round(cx + d / 2), round(4 * s + d)))
        pill = win32gui.CreateRoundRectRgn(round(12 * s), round(h - 40 * s), round(w - 12 * s), round(h - 4 * s), round(18 * s), round(18 * s))
        win32gui.CombineRgn(circle, circle, pill, win32con.RGN_OR)
        win32gui.SetWindowRgn(hwnd, circle, True)

    def _on_orb_moved(self, x: int, y: int) -> None:
        # Debounced save of the dragged position.
        if self._orb_save_timer:
            self._orb_save_timer.cancel()
        self._orb_save_timer = threading.Timer(0.6, lambda: self.config.update({"app": {"orb_x": int(x), "orb_y": int(y)}}))
        self._orb_save_timer.start()

    # ── window & tray ──
    def _foreground_is_us(self) -> bool:
        try:
            return pc_control.win32gui.GetWindowText(pc_control.win32gui.GetForegroundWindow()) == APP_TITLE
        except Exception:
            return False

    def show_window(self) -> None:
        self.window.show()
        self.window.restore()
        self._visible = True

    def hide_window(self) -> None:
        self.window.hide()
        self._visible = False

    def toggle_window(self) -> None:
        if not self.window:
            return
        if self._visible and self._foreground_is_us():
            self.hide_window()
        else:
            self.show_window()

    def toggle_maximize(self) -> None:
        if self._maximized:
            self.window.restore()
        else:
            self.window.maximize()
        self._maximized = not self._maximized

    def _start_tray(self) -> None:
        import pystray
        from PIL import Image

        icon_path = resource_path("assets", "jarvis.png")
        image = Image.open(icon_path) if icon_path.exists() else Image.new("RGB", (64, 64), (0, 229, 255))
        menu = pystray.Menu(
            pystray.MenuItem("Show / Hide Jarvis", lambda: self.toggle_window(), default=True),
            pystray.MenuItem(lambda _: "Stop conversation" if self.voice.continuous else "Start conversation",
                             lambda: self._talk_toggle()),
            pystray.MenuItem("Floating orb", lambda: self.set_orb(self.orb is None), checked=lambda _: self.orb is not None),
            pystray.MenuItem("Stop automation", lambda: self.safety.stop("Stopped from tray")),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit Jarvis", lambda: self.quit()),
        )
        self.tray = pystray.Icon("jarvis", image, "Jarvis — your desktop assistant", menu)
        self.tray.run_detached()

    def _on_closing(self):
        if self._quitting or not self.config.get("app.close_to_tray", True):
            return True
        self.hide_window()
        return False

    def quit(self) -> None:
        self._quitting = True
        self.safety.stop("Quitting")
        self.voice.set_continuous(False)
        self.hotkeys.clear()
        if self.tray:
            self.tray.stop()
        threading.Timer(1.5, lambda: os._exit(0)).start()   # audio/keyboard threads can linger
        if self.orb:
            self.orb.destroy()
        if self.window:
            self.window.destroy()

    def _on_started(self) -> None:
        self._start_tray()
        if self.config.get("app.show_orb", True):
            self.set_orb(True)
        if not self.config.get("app.start_hidden"):
            # Creating the always-on-top orb can push the main window to minimized — bring the HUD to the front.
            threading.Timer(1.5, self.show_window).start()
        failed = self.hotkeys.apply()
        if failed:
            self.bridge.emit("toast", {"text": f"Hotkey unavailable: {', '.join(failed)}", "kind": "warn"})
        self.voice.preload()                       # zero cold-start for the first voice command
        self.brain.warmup()                        # load the Ollama model into RAM / check the cloud key
        self.active_capture.set_enabled(bool(self.config.get("vision.active_mode")))
        if self.config.get("voice.continuous_vad"):
            self.voice.set_continuous(True)

    def run(self, debug: bool = False) -> None:
        self.window = webview.create_window(
            APP_TITLE,
            url=str(resource_path("ui", "index.html")),
            js_api=Api(self),
            width=1280,
            height=820,
            min_size=(980, 660),
            frameless=True,
            easy_drag=False,
            background_color="#02060d",
            hidden=bool(self.config.get("app.start_hidden")),
        )
        self.window.events.closing += self._on_closing
        self.bridge.attach("main", self.window)
        webview.start(self._on_started, gui="edgechromium", debug=debug, private_mode=False, storage_path=str(WEBVIEW_DIR))


# ───────────────────────────── bootstrap ─────────────────────────────
def _single_instance() -> bool:
    ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\JarvisDesktopAssistant")
    return ctypes.windll.kernel32.GetLastError() != 183   # ERROR_ALREADY_EXISTS


def _setup_logging() -> None:
    handler = RotatingFileHandler(LOG_DIR / "jarvis.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, handlers=[handler, logging.StreamHandler()],
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub", "urllib3", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main() -> None:
    ensure_dirs()
    _setup_logging()
    if not _single_instance():
        ctypes.windll.user32.MessageBoxW(None, "Jarvis is already running (check the system tray).", "Jarvis", 0x40)
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)   # crisp HUD + correct click coordinates on HiDPI
    except (AttributeError, OSError):
        pass
    # Spoken replies start without a click in the HUD, so allow audio autoplay in WebView2.
    extra = os.environ.get("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "")
    if "autoplay-policy" not in extra:
        os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = f"{extra} --autoplay-policy=no-user-gesture-required".strip()
    log.info("Jarvis %s starting (frozen=%s)", VERSION, getattr(sys, "frozen", False))
    JarvisApp().run(debug="--debug" in sys.argv)


if __name__ == "__main__":
    main()
