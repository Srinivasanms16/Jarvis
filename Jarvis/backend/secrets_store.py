"""API keys in Windows Credential Manager (via keyring), with environment-variable fallback."""
from __future__ import annotations

import logging
import os

import keyring

SERVICE = "Jarvis"
log = logging.getLogger(__name__)


def get_key(provider: str, env_var: str | None = None) -> str:
    try:
        value = keyring.get_password(SERVICE, provider)
    except Exception:  # keyring backend unavailable
        log.exception("keyring read failed")
        value = None
    return value or (os.environ.get(env_var, "") if env_var else "")


def set_key(provider: str, value: str) -> None:
    try:
        if value:
            keyring.set_password(SERVICE, provider, value)
        else:
            keyring.delete_password(SERVICE, provider)
    except keyring.errors.PasswordDeleteError:
        pass


def has_key(provider: str, env_var: str | None = None) -> bool:
    return bool(get_key(provider, env_var))
