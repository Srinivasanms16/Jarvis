"""Laptop control: apps, windows, mouse (0–1000 normalized coords), Unicode/Tamil typing, keys, media,
volume, browser, files, clipboard, processes, shell. Every tool returns {"ok": bool, "message": str, ...}."""
from __future__ import annotations

import ctypes
import difflib
import logging
import os
import re
import subprocess
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import quote_plus

import psutil
import pyautogui
import pyperclip
import win32con
import win32gui
import win32process
from platformdirs import user_desktop_dir, user_documents_dir, user_downloads_dir, user_music_dir, user_pictures_dir, user_videos_dir
from send2trash import send2trash

log = logging.getLogger(__name__)

pyautogui.FAILSAFE = True   # slam the mouse into a screen corner to abort pyautogui
pyautogui.PAUSE = 0.02

_safety = None              # set by init()
_own_title = "Jarvis"
_last_external_hwnd = 0


# ───────────────────────────── tool registry ─────────────────────────────
@dataclass
class Tool:
    name: str
    description: str
    params: dict
    required: list = field(default_factory=list)
    fn: Callable | None = None

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {"type": "object", "properties": self.params, "required": self.required},
            },
        }


TOOLS: dict[str, Tool] = {}


def tool(name: str, description: str, params: dict | None = None, required: list | None = None):
    def deco(fn):
        TOOLS[name] = Tool(name, description, params or {}, required or [], fn)
        return fn

    return deco


def init(safety, own_title: str = "Jarvis") -> None:
    global _safety, _own_title
    _safety, _own_title = safety, own_title
    threading.Thread(target=_track_foreground, name="fg-tracker", daemon=True).start()
    threading.Thread(target=_start_menu_index, name="start-menu-index", daemon=True).start()


def _check() -> None:
    if _safety:
        _safety.check()


def ok(message: str, **extra) -> dict:
    return {"ok": True, "message": message, **extra}


def fail(message: str, **extra) -> dict:
    return {"ok": False, "message": message, **extra}


# ───────────────────────────── windows helpers ─────────────────────────────
def _windows() -> list[dict]:
    out: list[dict] = []

    def cb(hwnd, _):
        if win32gui.IsWindowVisible(hwnd) and win32gui.GetWindowText(hwnd).strip():
            try:
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                exe = psutil.Process(pid).name()
            except (psutil.Error, OSError):
                exe = ""
            out.append({"hwnd": hwnd, "title": win32gui.GetWindowText(hwnd), "exe": exe.lower()})
        return True

    win32gui.EnumWindows(cb, None)
    return out


def _is_own(hwnd: int) -> bool:
    try:
        return win32gui.GetWindowText(hwnd) == _own_title
    except Exception:
        return False


def _track_foreground() -> None:
    """Remember the last non-Jarvis window so 'close this window' targets the user's app, not the HUD."""
    global _last_external_hwnd
    while True:
        hwnd = win32gui.GetForegroundWindow()
        if hwnd and not _is_own(hwnd) and win32gui.GetWindowText(hwnd):
            _last_external_hwnd = hwnd
        time.sleep(0.4)


def target_window() -> int:
    hwnd = win32gui.GetForegroundWindow()
    if not hwnd or _is_own(hwnd):
        hwnd = _last_external_hwnd
    return hwnd if hwnd and win32gui.IsWindow(hwnd) else 0


def active_window_title() -> str:
    hwnd = target_window()
    return win32gui.GetWindowText(hwnd) if hwnd else ""


def _focus(hwnd: int) -> bool:
    try:
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        # Windows only lets the foreground process steal focus; a synthetic Alt press unlocks it.
        ctypes.windll.user32.keybd_event(0x12, 0, 0, 0)
        ctypes.windll.user32.keybd_event(0x12, 0, 2, 0)
        win32gui.SetForegroundWindow(hwnd)
        return True
    except Exception:
        return False


def focus_target() -> None:
    hwnd = target_window()
    if hwnd and win32gui.GetForegroundWindow() != hwnd:
        _focus(hwnd)
        time.sleep(0.12)


# ───────────────────────────── apps ─────────────────────────────
APP_ALIASES: dict[str, tuple[str, list[str]]] = {
    # name: (launch target, process names used to find an existing window)
    "chrome": ("chrome", ["chrome.exe"]), "google chrome": ("chrome", ["chrome.exe"]),
    "edge": ("msedge", ["msedge.exe"]), "microsoft edge": ("msedge", ["msedge.exe"]), "browser": ("msedge", ["msedge.exe", "chrome.exe"]),
    "firefox": ("firefox", ["firefox.exe"]), "notepad": ("notepad", ["notepad.exe"]),
    "calculator": ("calc", ["calculatorapp.exe", "calc.exe"]), "calc": ("calc", ["calculatorapp.exe"]),
    "paint": ("mspaint", ["mspaint.exe"]), "word": ("winword", ["winword.exe"]), "excel": ("excel", ["excel.exe"]),
    "powerpoint": ("powerpnt", ["powerpnt.exe"]), "outlook": ("outlook", ["outlook.exe", "olk.exe"]),
    "teams": ("msteams:", ["ms-teams.exe", "teams.exe"]), "vs code": ("code", ["code.exe"]), "vscode": ("code", ["code.exe"]),
    "visual studio code": ("code", ["code.exe"]), "visual studio": ("devenv", ["devenv.exe"]),
    "explorer": ("explorer", ["explorer.exe"]), "file explorer": ("explorer", ["explorer.exe"]), "files": ("explorer", ["explorer.exe"]),
    "settings": ("ms-settings:", ["systemsettings.exe"]), "task manager": ("taskmgr", ["taskmgr.exe"]),
    "terminal": ("wt", ["windowsterminal.exe"]), "cmd": ("cmd", ["cmd.exe"]), "command prompt": ("cmd", ["cmd.exe"]),
    "powershell": ("powershell", ["powershell.exe"]), "spotify": ("spotify:", ["spotify.exe"]),
    "whatsapp": ("whatsapp:", ["whatsapp.exe"]), "camera": ("microsoft.windows.camera:", ["windowscamera.exe"]),
    "photos": ("ms-photos:", ["photos.exe"]), "store": ("ms-windows-store:", ["winstore.app.exe"]),
    "snipping tool": ("ms-screenclip:", ["snippingtool.exe"]), "control panel": ("control", ["control.exe"]),
}
_start_menu: dict[str, str] = {}


def _start_menu_index() -> None:
    roots = [Path(os.environ.get("ProgramData", r"C:\ProgramData")), Path(os.environ.get("APPDATA", ""))]
    for root in roots:
        folder = root / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        if folder.exists():
            for lnk in folder.rglob("*.lnk"):
                _start_menu.setdefault(lnk.stem.lower(), str(lnk))


def _find_shortcut(name: str) -> str | None:
    if name in _start_menu:
        return _start_menu[name]
    starts = [k for k in _start_menu if k.startswith(name)]
    contains = [k for k in _start_menu if name in k and "uninstall" not in k]
    best = sorted(starts, key=len) or sorted(contains, key=len)
    if not best:
        best = difflib.get_close_matches(name, list(_start_menu), n=1, cutoff=0.75)   # accent-tolerant
    return _start_menu[best[0]] if best else None


def _alias(key: str) -> tuple[str | None, list[str]]:
    """Exact alias, else the closest alias name (so 'crome' / 'note pad' / 'excell' still work)."""
    if key in APP_ALIASES:
        return APP_ALIASES[key]
    close = difflib.get_close_matches(key.replace(" ", ""), [k.replace(" ", "") for k in APP_ALIASES], n=1, cutoff=0.75)
    if close:
        name = next(k for k in APP_ALIASES if k.replace(" ", "") == close[0])
        return APP_ALIASES[name]
    return None, []


@tool("open_app", "Open or switch to an application (e.g. chrome, notepad, outlook, teams, vs code, excel, spotify).",
      {"name": {"type": "string"}}, ["name"])
def open_app(name: str) -> dict:
    key = re.sub(r"\s+(app|application)$", "", name.strip().lower())
    target, procs = _alias(key)
    # 1) Already running → focus it (fastest).
    for w in _windows():
        if (procs and w["exe"] in procs) or (not procs and key in w["title"].lower()):
            if _focus(w["hwnd"]):
                return ok(f"Switched to {name}.", switched=True)
    # 2) Launch via alias / App Paths / URI.
    if target:
        try:
            os.startfile(target)
            return ok(f"Opening {name}.")
        except OSError:
            pass
    # 3) Start-menu shortcut.
    shortcut = _find_shortcut(key)
    if shortcut:
        os.startfile(shortcut)
        return ok(f"Opening {Path(shortcut).stem}.")
    try:
        os.startfile(key)
        return ok(f"Opening {name}.")
    except OSError:
        return fail(f"I couldn't find an app called '{name}'.")


@tool("close_app", "Close an application's windows gracefully (it may ask to save).", {"name": {"type": "string"}}, ["name"])
def close_app(name: str) -> dict:
    key = name.strip().lower()
    _, procs = _alias(key)
    hits = [w for w in _windows() if not _is_own(w["hwnd"]) and ((procs and w["exe"] in procs) or key in w["title"].lower() or w["exe"].startswith(key))]
    for w in hits:
        win32gui.PostMessage(w["hwnd"], win32con.WM_CLOSE, 0, 0)
    return ok(f"Closing {name}.") if hits else fail(f"{name} doesn't seem to be open.")


@tool("list_windows", "List open windows (title and program).")
def list_windows() -> dict:
    wins = [w for w in _windows() if not _is_own(w["hwnd"])]
    return ok(f"{len(wins)} windows open.", data=[f"{w['title']} ({w['exe']})" for w in wins[:30]])


@tool("focus_window", "Bring a window to the front by (part of) its title.", {"title": {"type": "string"}}, ["title"])
def focus_window(title: str) -> dict:
    for w in _windows():
        if title.lower() in w["title"].lower() and not _is_own(w["hwnd"]):
            return ok(f"Switched to {w['title']}.") if _focus(w["hwnd"]) else fail("Windows blocked the focus change.")
    return fail(f"No window matching '{title}'.")


@tool("window_action", "Control the active window: minimize, maximize, restore, close, snap_left, snap_right, show_desktop, switch, new_tab, close_tab, refresh.",
      {"action": {"type": "string", "enum": ["minimize", "maximize", "restore", "close", "snap_left", "snap_right", "show_desktop", "switch", "new_tab", "close_tab", "refresh"]}},
      ["action"])
def window_action(action: str) -> dict:
    hwnd = target_window()
    shortcuts = {"snap_left": "win+left", "snap_right": "win+right", "show_desktop": "win+d", "switch": "alt+tab",
                 "new_tab": "ctrl+t", "close_tab": "ctrl+w", "refresh": "f5"}
    if action in shortcuts:
        if action not in ("show_desktop",):
            focus_target()
        pyautogui.hotkey(*shortcuts[action].split("+"))
        return ok(f"Done: {action.replace('_', ' ')}.")
    if not hwnd:
        return fail("No active window to control.")
    title = win32gui.GetWindowText(hwnd)
    if action == "close":
        win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
    else:
        win32gui.ShowWindow(hwnd, {"minimize": win32con.SW_MINIMIZE, "maximize": win32con.SW_MAXIMIZE, "restore": win32con.SW_RESTORE}[action])
    return ok(f"{action.capitalize()}d {title}.")


# ───────────────────────────── browser ─────────────────────────────
SEARCH_URLS = {
    "google": "https://www.google.com/search?q={}", "youtube": "https://www.youtube.com/results?search_query={}",
    "bing": "https://www.bing.com/search?q={}", "github": "https://github.com/search?q={}", "amazon": "https://www.amazon.in/s?k={}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={}", "maps": "https://www.google.com/maps/search/{}",
}


@tool("open_url", "Open a website in the default browser.", {"url": {"type": "string"}}, ["url"])
def open_url(url: str) -> dict:
    url = url.strip()
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    webbrowser.open(url)
    return ok(f"Opening {url}")


@tool("web_search", "Search the web. site: google, youtube, bing, github, amazon, wikipedia, maps.",
      {"query": {"type": "string"}, "site": {"type": "string", "enum": list(SEARCH_URLS)}}, ["query"])
def web_search(query: str, site: str = "google") -> dict:
    webbrowser.open(SEARCH_URLS.get(site, SEARCH_URLS["google"]).format(quote_plus(query)))
    return ok(f"Searching {site} for {query}.")


@tool("youtube_play", "Play the top YouTube result for a song or video.", {"query": {"type": "string"}}, ["query"])
def youtube_play(query: str) -> dict:
    import requests

    try:
        html = requests.get(SEARCH_URLS["youtube"].format(quote_plus(query)), timeout=5, headers={"Accept-Language": "en-US"}).text
        match = re.search(r'"videoId":"([\w-]{11})"', html)
    except requests.RequestException:
        match = None
    webbrowser.open(f"https://www.youtube.com/watch?v={match.group(1)}" if match else SEARCH_URLS["youtube"].format(quote_plus(query)))
    return ok(f"Playing {query} on YouTube.")


# ───────────────────────────── system ─────────────────────────────
@tool("volume", "Change speaker volume. action: up, down, mute, set (with level 0-100).",
      {"action": {"type": "string", "enum": ["up", "down", "mute", "set"]}, "level": {"type": "integer"}}, ["action"])
def volume(action: str, level: int | None = None) -> dict:
    if action == "up":
        pyautogui.press("volumeup", presses=5)
    elif action == "down":
        pyautogui.press("volumedown", presses=5)
    elif action == "mute":
        pyautogui.press("volumemute")
    elif action == "set" and level is not None:
        pyautogui.press("volumedown", presses=50, interval=0)
        pyautogui.press("volumeup", presses=max(0, min(100, int(level))) // 2, interval=0)
    else:
        return fail("Tell me up, down, mute or a level.")
    return ok(f"Volume {action}{f' {level}%' if action == 'set' else ''}.")


@tool("media", "Control media playback: play_pause, next, previous.",
      {"action": {"type": "string", "enum": ["play_pause", "next", "previous"]}}, ["action"])
def media(action: str) -> dict:
    pyautogui.press({"play_pause": "playpause", "next": "nexttrack", "previous": "prevtrack"}[action])
    return ok({"play_pause": "Play/pause.", "next": "Next track.", "previous": "Previous track."}[action])


@tool("lock_screen", "Lock the laptop.")
def lock_screen() -> dict:
    ctypes.windll.user32.LockWorkStation()
    return ok("Locked.")


@tool("get_time", "Current local time and date.")
def get_time() -> dict:
    now = time.localtime()
    return ok(time.strftime("It's %I:%M %p, %A %d %B %Y.", now).replace(" 0", " "), time=time.strftime("%I:%M %p", now).lstrip("0"),
              date=time.strftime("%A, %d %B %Y", now))


@tool("get_date", "Today's date.")
def get_date() -> dict:
    return get_time()


@tool("list_processes", "List running processes using the most memory (optional name filter).", {"filter": {"type": "string"}})
def list_processes(filter: str = "") -> dict:
    procs = []
    for p in psutil.process_iter(["name", "memory_info"]):
        name = p.info["name"] or ""
        if filter.lower() in name.lower() and p.info["memory_info"]:
            procs.append((p.info["memory_info"].rss, name, p.pid))
    procs.sort(reverse=True)
    return ok(f"{len(procs)} processes.", data=[f"{n} (pid {pid}) {rss // 2**20} MB" for rss, n, pid in procs[:20]])


@tool("kill_process", "Force-close a program by process name (unsaved work is lost).", {"name": {"type": "string"}}, ["name"])
def kill_process(name: str) -> dict:
    killed = 0
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower() in (name.lower(), f"{name.lower()}.exe"):
            p.kill()
            killed += 1
    return ok(f"Killed {killed} process(es).") if killed else fail(f"No process named {name}.")


@tool("run_shell", "Run a PowerShell command and return its output (for anything no other tool covers).",
      {"command": {"type": "string"}}, ["command"])
def run_shell(command: str) -> dict:
    if _safety and (reason := _safety.blocked_shell_reason(command)):
        return fail(reason)
    try:
        res = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command], capture_output=True, text=True,
                             timeout=60, creationflags=subprocess.CREATE_NO_WINDOW)
    except subprocess.TimeoutExpired:
        return fail("Command timed out after 60 seconds.")
    output = (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()[:4000]
    return {"ok": res.returncode == 0, "message": "Command finished." if res.returncode == 0 else f"Exit code {res.returncode}.", "output": output}


# ───────────────────────────── files & clipboard ─────────────────────────────
FOLDERS = {
    "downloads": user_downloads_dir, "download": user_downloads_dir, "documents": user_documents_dir, "document": user_documents_dir,
    "desktop": user_desktop_dir, "pictures": user_pictures_dir, "photos": user_pictures_dir, "music": user_music_dir,
    "videos": user_videos_dir, "home": lambda: str(Path.home()),
}


def resolve_path(path: str) -> Path:
    p = path.strip().strip('"')
    first, _, rest = p.replace("\\", "/").partition("/")
    if first.lower() in FOLDERS:
        return Path(FOLDERS[first.lower()]()) / rest
    return Path(os.path.expandvars(os.path.expanduser(p)))


@tool("open_folder", "Open a folder or file (downloads, documents, desktop, pictures, music, videos, or a path).",
      {"path": {"type": "string"}}, ["path"])
def open_folder(path: str) -> dict:
    target = resolve_path(path)
    if not target.exists():
        return fail(f"{target} doesn't exist.")
    os.startfile(str(target))
    return ok(f"Opening {target.name or target}.")


@tool("list_files", "List the newest files in a folder.", {"path": {"type": "string"}}, ["path"])
def list_files(path: str) -> dict:
    target = resolve_path(path)
    if not target.is_dir():
        return fail(f"{target} is not a folder.")
    entries = sorted(target.iterdir(), key=lambda e: e.stat().st_mtime if e.exists() else 0, reverse=True)[:25]
    return ok(f"{target} — newest first:", data=[("📁 " if e.is_dir() else "📄 ") + e.name for e in entries])


@tool("delete_path", "Move a file or folder to the Recycle Bin.", {"path": {"type": "string"}}, ["path"])
def delete_path(path: str) -> dict:
    target = resolve_path(path)
    if not target.exists():
        return fail(f"{target} doesn't exist.")
    send2trash(str(target))
    return ok(f"Moved {target.name} to the Recycle Bin.")


@tool("clipboard", "Read the clipboard (action=get) or copy text to it (action=set).",
      {"action": {"type": "string", "enum": ["get", "set"]}, "text": {"type": "string"}}, ["action"])
def clipboard(action: str, text: str = "") -> dict:
    if action == "set":
        pyperclip.copy(text)
        return ok("Copied to clipboard.")
    return ok("Clipboard contents:", output=pyperclip.paste()[:3000])


@tool("send_email", "Open a new email draft addressed to someone (opens your mail app).",
      {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, ["to"])
def send_email(to: str, subject: str = "", body: str = "") -> dict:
    os.startfile(f"mailto:{to}?subject={quote_plus(subject).replace('+', '%20')}&body={quote_plus(body).replace('+', '%20')}")
    return ok(f"Email draft to {to} opened — review and press Send.")


# ───────────────────────────── mouse & keyboard (automation) ─────────────────────────────
def to_pixels(x: float, y: float) -> tuple[int, int]:
    """Map 0–1000 normalized coordinates to primary-screen pixels."""
    sw, sh = pyautogui.size()
    return round(max(0, min(1000, x)) / 1000 * (sw - 1)), round(max(0, min(1000, y)) / 1000 * (sh - 1))


@tool("click", "Click on the screen at normalized coordinates x,y (0–1000, from the latest screenshot). Always describe the target in 'label'.",
      {"x": {"type": "number"}, "y": {"type": "number"}, "label": {"type": "string", "description": "What you are clicking, e.g. 'Search box'"},
       "button": {"type": "string", "enum": ["left", "right"]}, "double": {"type": "boolean"}}, ["x", "y", "label"])
def click(x: float, y: float, label: str = "", button: str = "left", double: bool = False) -> dict:
    _check()
    px, py = to_pixels(x, y)
    with _safety.own_mouse():
        pyautogui.moveTo(px, py, duration=0.12)
        _check()
        pyautogui.click(px, py, clicks=2 if double else 1, button=button)
    return ok(f"Clicked {label or 'target'} at ({px}, {py}).")


@tool("scroll", "Scroll the active window. Positive = up, negative = down (e.g. -5).", {"amount": {"type": "integer"}}, ["amount"])
def scroll(amount: int) -> dict:
    _check()
    focus_target()
    pyautogui.scroll(int(amount) * 120)
    return ok("Scrolled.")


@tool("type_text", "Type text into the active window (supports Tamil/Unicode). press_enter=true presses Enter afterwards.",
      {"text": {"type": "string"}, "press_enter": {"type": "boolean"}}, ["text"])
def type_text(text: str, press_enter: bool = False) -> dict:
    _check()
    focus_target()
    previous = pyperclip.paste()
    pyperclip.copy(text)                       # clipboard paste = reliable Unicode (தமிழ்) typing
    pyautogui.hotkey("ctrl", "v")
    time.sleep(0.08)
    pyperclip.copy(previous)
    if press_enter:
        _check()
        pyautogui.press("enter")
    return ok(f"Typed {len(text)} characters{' and pressed Enter' if press_enter else ''}.")


@tool("press_keys", "Press a key or shortcut in the active window, e.g. 'enter', 'ctrl+s', 'alt+f4', 'win+d', 'ctrl+shift+t'.",
      {"keys": {"type": "string"}}, ["keys"])
def press_keys(keys: str) -> dict:
    _check()
    focus_target()
    parts = [k.strip().lower().replace("control", "ctrl").replace("windows", "win").replace("escape", "esc") for k in keys.split("+")]
    pyautogui.hotkey(*parts)
    return ok(f"Pressed {keys}.")


@tool("wait", "Wait a moment for the screen to update (seconds, max 10).", {"seconds": {"type": "number"}}, ["seconds"])
def wait(seconds: float = 1.0) -> dict:
    end = time.time() + max(0.0, min(10.0, float(seconds)))
    while time.time() < end:
        _check()
        time.sleep(0.1)
    return ok(f"Waited {seconds}s.")


def schemas(include: set[str] | None = None) -> list[dict]:
    return [t.schema() for name, t in TOOLS.items() if include is None or name in include]
