"""Path resolution that works both from source and inside a PyInstaller bundle."""
from __future__ import annotations

import sys
from pathlib import Path

from platformdirs import user_cache_dir, user_config_dir, user_log_dir

APP_NAME = "Jarvis"

# Read-only bundled resources (ui/, config.toml, assets/) live in sys._MEIPASS when frozen.
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))

# Writable per-user locations.
CONFIG_DIR = Path(user_config_dir(APP_NAME, appauthor=False))
CACHE_DIR = Path(user_cache_dir(APP_NAME, appauthor=False))
LOG_DIR = Path(user_log_dir(APP_NAME, appauthor=False))
MODELS_DIR = CACHE_DIR / "models"          # faster-whisper downloads
WEBVIEW_DIR = CACHE_DIR / "webview"        # WebView2 profile
SCREENSHOTS_DIR = Path.home() / "Pictures" / "Jarvis"


def resource_path(*parts: str) -> Path:
    return BUNDLE_DIR.joinpath(*parts)


def ensure_dirs() -> None:
    for d in (CONFIG_DIR, CACHE_DIR, LOG_DIR, MODELS_DIR, WEBVIEW_DIR):
        d.mkdir(parents=True, exist_ok=True)
