"""Screen capture (mss + Pillow): on-demand frames for the AI and a low-FPS, idle-pausing background mode."""
from __future__ import annotations

import base64
import io
import logging
import threading
import time
from dataclasses import dataclass

import mss
from PIL import Image

log = logging.getLogger(__name__)


@dataclass
class Frame:
    b64: str            # JPEG for the model (≤ max_width)
    thumb_b64: str      # small JPEG for the HUD log
    width: int          # size of the image sent to the model
    height: int
    screen_width: int   # real primary-monitor size
    screen_height: int
    ts: float


def _jpeg_b64(img: Image.Image, quality: int) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def capture(max_width: int = 1280, quality: int = 75, thumb_width: int = 300) -> Frame:
    """Grab the primary monitor, downscale for low latency / RAM."""
    with mss.mss() as sct:
        mon = sct.monitors[1]
        raw = sct.grab(mon)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
    sw, sh = img.size
    if sw > max_width:
        img = img.resize((max_width, round(sh * max_width / sw)), Image.Resampling.BILINEAR)
    thumb = img.copy()
    thumb.thumbnail((thumb_width, thumb_width), Image.Resampling.BILINEAR)
    frame = Frame(_jpeg_b64(img, quality), _jpeg_b64(thumb, 60), img.width, img.height, sw, sh, time.time())
    img.close()
    thumb.close()
    return frame


def save_screenshot(folder) -> str:
    """Full-resolution PNG to disk (for the 'take a screenshot' command)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / time.strftime("Screenshot-%Y%m%d-%H%M%S.png")
    with mss.mss() as sct:
        sct.shot(mon=1, output=str(path))
    return str(path)


class ActiveCapture:
    """Background low-FPS capture that pauses itself when there's no activity (saves CPU/RAM)."""

    def __init__(self, get_cfg, on_frame):
        self._get_cfg = get_cfg
        self._on_frame = on_frame
        self._enabled = False
        self._last_activity = time.time()
        self._wake = threading.Event()
        threading.Thread(target=self._loop, name="active-capture", daemon=True).start()

    def set_enabled(self, on: bool) -> None:
        self._enabled = on
        self.touch()

    def touch(self) -> None:
        self._last_activity = time.time()
        self._wake.set()

    @property
    def paused(self) -> bool:
        idle = float(self._get_cfg().get("idle_pause_seconds", 45))
        return time.time() - self._last_activity > idle

    def _loop(self) -> None:
        while True:
            cfg = self._get_cfg()
            if not self._enabled or self.paused:
                self._wake.wait(timeout=5)
                self._wake.clear()
                continue
            try:
                self._on_frame(capture(int(cfg.get("max_width", 1280)), int(cfg.get("jpeg_quality", 75)), int(cfg.get("thumbnail_width", 300))))
            except Exception:
                log.exception("active capture failed")
            time.sleep(1.0 / max(0.05, float(cfg.get("active_fps", 0.5))))
