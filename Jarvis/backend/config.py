"""Layered TOML config: bundled defaults ← user file (%LOCALAPPDATA%\\Jarvis\\config.toml)."""
from __future__ import annotations

import copy
import threading
import tomllib
from typing import Any

import tomli_w

from .paths import CONFIG_DIR, resource_path

DEFAULT_FILE = resource_path("config.toml")
USER_FILE = CONFIG_DIR / "config.toml"


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _strip_none(value: Any) -> Any:
    """TOML has no null — drop None values before writing."""
    if isinstance(value, dict):
        return {k: _strip_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_strip_none(v) for v in value if v is not None]
    return value


def _migrate(user: dict) -> dict:
    """Upgrade older user configs (the user file stores every value, so changed defaults must be migrated)."""
    user = copy.deepcopy(user)
    version = int(user.get("app", {}).get("config_version", 1))
    hotkeys = user.get("hotkeys", {})
    # v1.0 used Ctrl+Space hold-to-talk; it's now a press-once conversation toggle on Ctrl+Shift+Space.
    if "talk_toggle" not in hotkeys and hotkeys.get("push_to_talk") == "ctrl+space":
        hotkeys["push_to_talk"] = ""
    # The plain qwen3-vl tags are "thinking" models (slow on CPU); the instruct tags answer directly.
    local = user.get("local", {})
    if local.get("model") in ("qwen3-vl:2b", "qwen3-vl:4b"):
        local["model"] += "-instruct"
    voice = user.get("voice", {})
    if version < 2:
        # Measured on the user's own voice: the old long prompt + hotwords produced wrong commands and
        # `small` detected Tanglish as Malayalam; large-v3-turbo + one short Tanglish example got every phrase right.
        for key in ("initial_prompt", "whisper_beam_size", "whisper_model"):
            voice.pop(key, None)
        user.setdefault("app", {})["config_version"] = 2
    return user


class Config:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        with open(DEFAULT_FILE, "rb") as f:
            self._defaults = tomllib.load(f)
        user: dict = {}
        if USER_FILE.exists():
            try:
                with open(USER_FILE, "rb") as f:
                    user = tomllib.load(f)
            except (OSError, tomllib.TOMLDecodeError):
                user = {}
        self._data = deep_merge(self._defaults, _migrate(user))
        if not USER_FILE.exists() or user != _migrate(dict(user)):
            self.save()

    @property
    def data(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, name: str) -> dict:
        return copy.deepcopy(self._data.get(name, {}))

    def update(self, partial: dict) -> dict:
        with self._lock:
            self._data = deep_merge(self._data, partial)
            self.save()
            return self.data

    def set(self, dotted: str, value: Any) -> None:
        """Replace one value (e.g. a whole table) instead of merging into it."""
        with self._lock:
            *parents, leaf = dotted.split(".")
            node = self._data
            for part in parents:
                node = node.setdefault(part, {})
            node[leaf] = copy.deepcopy(value)
            self.save()

    def save(self) -> None:
        with self._lock:
            USER_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(USER_FILE, "wb") as f:
                tomli_w.dump(_strip_none(self._data), f)
