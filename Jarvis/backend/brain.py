"""Speed-first hybrid brain.

1. Fast path (~0.1 s): a regex router understands common English / Tanglish / Tamil commands and runs an OS tool
   directly — no LLM, no screenshot.
2. Agent path: anything else goes to the active backend (local Ollama or cloud Turbo) with native tool-calling
   (JSON fallback). The model calls `screenshot` only when it must see the screen ("Skydive" vision mode), then
   clicks with 0–1000 normalized coordinates.
Every tool call passes the safety gate (approval card for risky actions, Esc / mouse-move override).
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from datetime import datetime

from . import pc_control, vision
from .language import badge, detect_language
from .llm import LLMError, ToolsUnsupported, build_client, parse_json_object
from .paths import SCREENSHOTS_DIR
from .safety import AUTOMATION_TOOLS, StopRequested

log = logging.getLogger(__name__)

# ════════════════════════════ fast-path router ════════════════════════════
PANNU = r"(?:pannu\w*|panu\w*|panni\w*|pannidu|pannu|பண்ணு\w*|பண்ணுங்க|செய்)"
OBJ_SUFFIX = re.compile(r"(?:[-\s]?(?:a|ai|ah|ya|vai|va|ஐ|யை|வை))$", re.I)
WAKE = re.compile(r"^(?:(?:hey|hi|ok|okay|vanakkam)\s+)?(?:jarvis|ஜார்விஸ்)[\s,]*|^(?:please|pls|can you|could you)\s+", re.I)
FOLDER_WORDS = {"downloads", "download", "documents", "document", "desktop", "pictures", "photos", "music", "videos"}
SITE_ALIASES = {
    "youtube": "https://www.youtube.com", "gmail": "https://mail.google.com", "google": "https://www.google.com",
    "github": "https://github.com", "linkedin": "https://www.linkedin.com", "chatgpt": "https://chatgpt.com",
    "azure portal": "https://portal.azure.com", "netflix": "https://www.netflix.com", "amazon": "https://www.amazon.in",
}
URL_LIKE = re.compile(r"^(https?://\S+|(?:www\.)?[\w-]+(?:\.[\w-]+)*\.(?:com|in|org|net|io|dev|ai|co|gov|edu|app)(?:/\S*)?)$", re.I)
SEARCH_VERB = r"(?:search|thedu|theduu|podu|play|போடு|தேடு|serch)"
SITE = r"(youtube|google|amazon|github|wikipedia|yt)"
LA = r"(?:[-\s]?(?:la|le|il|ல|இல்|-ல))"


def _clean(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"[.!?,।]+$", "", t)
    t = WAKE.sub("", t).strip()
    return re.sub(r"\s+", " ", t)


def _object(phrase: str) -> str:
    obj = OBJ_SUFFIX.sub("", phrase.strip()).strip(" -")
    return TAMIL_NAMES.get(obj, obj)


# Tamil-script spellings of common apps/sites → names the OS tools understand.
TAMIL_NAMES = {
    "குரோம்": "chrome", "கூகுள்": "google", "யூடியூப்": "youtube", "நோட்பேட்": "notepad", "எக்செல்": "excel",
    "வேர்ட்": "word", "அவுட்லுக்": "outlook", "டீம்ஸ்": "teams", "கால்குலேட்டர்": "calculator", "ஸ்பாட்டிஃபை": "spotify",
    "டவுன்லோட்ஸ்": "downloads", "டெஸ்க்டாப்": "desktop", "செட்டிங்ஸ்": "settings", "வாட்ஸ்அப்": "whatsapp",
}


def _open_target(obj: str) -> tuple[str, dict]:
    low = obj.lower().replace(" folder", "").strip()
    if URL_LIKE.match(low):
        return "open_url", {"url": obj}
    if low in SITE_ALIASES:
        return "open_url", {"url": SITE_ALIASES[low]}
    if low in FOLDER_WORDS:
        return "open_folder", {"path": low}
    return "open_app", {"name": obj}


def route(text: str) -> tuple[str, dict] | None:
    """Map a command to (tool, args) without an LLM, or None if it needs the agent."""
    t = _clean(text)
    low = t.lower()
    if not t:
        return None
    m = None

    # time / date (forgiving: Whisper often writes Tanglish half in Tamil script, e.g. "Timeனைக்கு", "time என்ன")
    if re.fullmatch(r"(what(?:'s| is) the )?time( now)?|what time is it( now)?|time enna|(ippo )?mani enna|time sollu|நேரம் என்ன|மணி என்ன|என்ன நேரம்", low) \
            or re.fullmatch(r"(ippo |இப்போ )?(time|டைம்|நேரம்|மணி)\s*(enna\w*|என்ன\w*|ennaku|என்னைக்கு|னைக்கு|ஆச்சு|aachu|sollu|சொல்லு)?", low):
        return "get_time", {}
    if re.fullmatch(r"(what(?:'s| is) )?(today'?s )?date( today)?|(inniki|innaiku) date enna|date enna|இன்று தேதி என்ன|தேதி என்ன", low):
        return "get_date", {}

    # screenshot
    if re.fullmatch(rf"(take (a )?)?screen ?shot( edu\w*| {PANNU})?|screenshot எடு", low):
        return "screenshot_file", {}

    # lock
    if re.fullmatch(rf"lock( the| my)?( screen| laptop| pc| computer)?|(laptop|pc|screen)[- ]?(a |ah )?lock {PANNU}|lock {PANNU}", low):
        return "lock_screen", {}

    # media
    if re.fullmatch(rf"(pause|resume|play|stop)( the)?( music| song| video)?|(paatu|song|music)[- ]?(a )?(pause|stop|nirutthu|niruthu) ?{PANNU}?|பாட்டை நிறுத்து", low):
        return "media", {"action": "play_pause"}
    if re.fullmatch(r"(next|skip)( song| track| video)?|play next( song)?|adutha (song|paatu|paattu)( podu)?|அடுத்த பாட்டு( போடு)?", low):
        return "media", {"action": "next"}
    if re.fullmatch(r"(previous|prev|last)( song| track)|munnadi (song|paatu)( podu)?|முந்தைய பாட்டு", low):
        return "media", {"action": "previous"}

    # volume
    vol = r"(?:volume|sound|saththam|satham|சத்தம்|ஒலி)"
    if (m := re.fullmatch(rf"(?:set )?{vol}(?: to| level)? (\d{{1,3}})(?:%| percent)?(?: {PANNU}| வை| vai)?", low)):
        return "volume", {"action": "set", "level": int(m.group(1))}
    if re.fullmatch(rf"mute|mute {PANNU}|{vol} mute( {PANNU})?|unmute", low):
        return "volume", {"action": "mute"}
    if re.fullmatch(rf"({vol} up|increase( the)? {vol}|louder|turn it up|{vol} (konjam )?(athigam|adhigam|jaasthi|jasthi|increase|up|yethu|ethu|yeathu)( {PANNU})?|{vol} (அதிகம்|அதிகமாக்கு|கூட்டு)( {PANNU})?)", low):
        return "volume", {"action": "up"}
    if re.fullmatch(rf"({vol} down|decrease( the)? {vol}|lower( the)? {vol}|quieter|turn it down|{vol} (konjam )?(kammi|korai|korachu|kuraichu|kuraiu|decrease|down|irakku)( {PANNU})?|{vol} (குறை|குறைச்சு|குறைவு)( {PANNU})?)", low):
        return "volume", {"action": "down"}

    # window control
    win = r"(?:this |intha |the )?(?:window|screen)?"
    if re.fullmatch(rf"close {win}|close (this|the current) (window|app)|(intha |this )?window[- ]?(a |ah )?(close|moodu|mudu) ?{PANNU}?|இந்த window[- ]?(ஐ )?மூடு|window மூடு", low):
        return "window_action", {"action": "close"}
    if re.fullmatch(rf"minimi[sz]e( this| the)?( window)?|(intha |this )?window[- ]?(a |ah )?minimi[sz]e( {PANNU})?|chinnatha {PANNU}", low):
        return "window_action", {"action": "minimize"}
    if re.fullmatch(rf"maximi[sz]e( this| the)?( window)?|full ?screen|(intha |this )?window[- ]?(a |ah )?(maximi[sz]e|perusa|perisa) {PANNU}|perusa {PANNU}", low):
        return "window_action", {"action": "maximize"}
    if re.fullmatch(r"(snap|move)( (this|the))?( window)? (to the )?left|left side( {0})?".format(PANNU), low):
        return "window_action", {"action": "snap_left"}
    if re.fullmatch(r"(snap|move)( (this|the))?( window)? (to the )?right|right side( {0})?".format(PANNU), low):
        return "window_action", {"action": "snap_right"}
    if re.fullmatch(rf"show( the)? desktop|desktop (kaattu|kattu|kaami|kamii)|desktop காட்டு|go to desktop|minimi[sz]e (all|everything)", low):
        return "window_action", {"action": "show_desktop"}
    if re.fullmatch(rf"(switch|next|change) window|alt tab|window (maathu|mathu) ?{PANNU}?", low):
        return "window_action", {"action": "switch"}
    if re.fullmatch(rf"new tab( {PANNU})?|pudhu tab( open {PANNU})?", low):
        return "window_action", {"action": "new_tab"}
    if re.fullmatch(rf"close( the| this)? tab|tab[- ]?(a |ah )?(close|moodu) ?{PANNU}?", low):
        return "window_action", {"action": "close_tab"}
    if re.fullmatch(rf"refresh|reload|refresh {PANNU}", low):
        return "window_action", {"action": "refresh"}

    # editing shortcuts
    for words, keys in (("copy", "ctrl+c"), ("paste", "ctrl+v"), ("undo", "ctrl+z"), ("redo", "ctrl+y"), ("select all", "ctrl+a"), ("save", "ctrl+s")):
        if re.fullmatch(rf"{words}( it| this| that)?( {PANNU})?", low):
            return "press_keys", {"keys": keys}
    if re.fullmatch(rf"scroll down|keela scroll( {PANNU})?|கீழே scroll( பண்ணு)?|scroll keela( {PANNU})?", low):
        return "scroll", {"amount": -6}
    if re.fullmatch(rf"scroll up|mela scroll( {PANNU})?|மேலே scroll( பண்ணு)?|scroll mela( {PANNU})?", low):
        return "scroll", {"amount": 6}

    # play on YouTube
    if (m := re.fullmatch(r"play (.+?) on (?:youtube|yt)", t, re.I)) or (m := re.fullmatch(rf"(?:youtube|yt){LA} (.+?) (?:play|podu|போடு) ?{PANNU}?", t, re.I)) \
            or (m := re.fullmatch(rf"(.+?) (?:youtube|yt){LA} (?:play|podu|போடு) ?{PANNU}?", t, re.I)):
        return "youtube_play", {"query": m.group(1).strip()}

    # web search ("google chrome open pannu" is an app, not a search — app verbs at the end win)
    ends_with_app_verb = re.search(rf"\b(open|close|start|launch|thira|moodu|திற|மூடு)( {PANNU})?$", low)
    if not ends_with_app_verb and (m := re.fullmatch(rf"(?:search|google|look up)(?: for)? (.+?)(?: on {SITE})?", t, re.I)):
        site = (m.group(2) or "google").lower()
        return "web_search", {"query": m.group(1), "site": "youtube" if site == "yt" else site}
    if (m := re.fullmatch(rf"{SITE}{LA} (?:search )?(?:for )?(.+?)(?: {SEARCH_VERB})?(?: {PANNU})?", t, re.I)) \
            or (m := re.fullmatch(rf"{SITE} search (?:for )?(.+)", t, re.I)):
        site = m.group(1).lower()
        return "web_search", {"query": m.group(2), "site": "youtube" if site == "yt" else site}
    if (m := re.fullmatch(rf"(.+?) {SITE}{LA} {SEARCH_VERB} ?{PANNU}?", t, re.I)):
        site = m.group(2).lower()
        return "web_search", {"query": m.group(1), "site": "youtube" if site == "yt" else site}
    if (m := re.fullmatch(r"(.+?) (?:தேடு|thedu)", t, re.I)):
        return "web_search", {"query": m.group(1), "site": "google"}

    # type text
    if (m := re.fullmatch(r"type (.+)", t, re.I)):
        return "type_text", {"text": m.group(1)}
    if (m := re.fullmatch(rf"(.+?)(?:\s*nu|\s*ன்னு|\s*என்று)? (?:type|டைப்) ?{PANNU}", t, re.I)):
        return "type_text", {"text": m.group(1).strip()}

    # close app
    if (m := re.fullmatch(r"(?:close|quit|exit) (.+)", t, re.I)):
        return "close_app", {"name": _object(m.group(1))}
    if (m := re.fullmatch(rf"(.+?) (?:close|moodu|mudu|மூடு) ?{PANNU}?", t, re.I)):
        return "close_app", {"name": _object(m.group(1))}

    # open app / site / folder
    if (m := re.fullmatch(r"(?:open|launch|start|run|go to|visit) (.+)", t, re.I)):
        return _open_target(_object(m.group(1)))
    if (m := re.fullmatch(rf"(.+?) (?:open|start|launch|thira|thiranthu|திற|ஓபன்) ?{PANNU}?", t, re.I)):
        return _open_target(_object(m.group(1)))
    return None


# Short spoken replies in the user's language for fast-path actions.
REPLIES = {
    "open_app": {"en": "Opening {name}.", "ta": "{name} திறக்கிறேன்.", "tanglish": "{name} open panren."},
    "open_url": {"en": "Opening it.", "ta": "திறக்கிறேன்.", "tanglish": "Open panren."},
    "open_folder": {"en": "Opening {path}.", "ta": "{path} திறக்கிறேன்.", "tanglish": "{path} open panren."},
    "close_app": {"en": "Closing {name}.", "ta": "{name} மூடுகிறேன்.", "tanglish": "{name} close panren."},
    "web_search": {"en": "Searching {site} for {query}.", "ta": "{site}-இல் {query} தேடுகிறேன்.", "tanglish": "{site}la {query} search panren."},
    "youtube_play": {"en": "Playing {query} on YouTube.", "ta": "YouTube-இல் {query} போடுகிறேன்.", "tanglish": "YouTube la {query} podren."},
    "get_time": {"en": "It's {time}.", "ta": "இப்போது நேரம் {time}.", "tanglish": "Ippo time {time}."},
    "get_date": {"en": "Today is {date}.", "ta": "இன்று {date}.", "tanglish": "Inniki {date}."},
    "screenshot_file": {"en": "Screenshot saved.", "ta": "Screenshot சேமித்தேன்.", "tanglish": "Screenshot save panniten."},
    "_default": {"en": "Done.", "ta": "சரி, முடிந்தது.", "tanglish": "Seri, panniten."},
    "_fail": {"en": "Sorry — {message}", "ta": "மன்னிக்கவும் — {message}", "tanglish": "Sorry — {message}"},
}


def fast_reply(tool: str, args: dict, result: dict, lang: str) -> str:
    if not result.get("ok"):
        return REPLIES["_fail"][lang].format(message=result.get("message", "that didn't work."))
    template = REPLIES.get(tool, REPLIES["_default"])[lang]
    try:
        return template.format(**{**args, **result})
    except (KeyError, IndexError):
        return REPLIES["_default"][lang]


# ════════════════════════════════ brain ════════════════════════════════
LANG_RULE = {
    "en": "The user wrote in English. Reply in English.",
    "ta": "The user wrote in Tamil (தமிழ்). Reply in clean, natural Tamil script.",
    "tanglish": "The user wrote in Tanglish (Tamil mixed with English, Latin letters). Reply naturally in Tanglish using Latin letters, mixing Tamil and English like they did.",
}
SCREENSHOT_TOOL = {
    "type": "function",
    "function": {"name": "screenshot", "description": "See the current screen (only when you must click or read something on it).",
                 "parameters": {"type": "object", "properties": {}, "required": []}},
}
# Small local models get only the most-used tools: ~half the prompt → ~2x faster on CPU.
COMPACT_TOOLS = {"open_app", "close_app", "open_url", "web_search", "youtube_play", "window_action", "volume", "media",
                 "get_time", "open_folder", "type_text", "press_keys", "click", "scroll", "run_shell", "send_email"}
DIRECT_REPLY_TOOLS = {"get_time", "get_date"}
SPOKEN_ERROR = {
    "en": "Sorry, I couldn't do that. The details are on screen.",
    "ta": "மன்னிக்கவும், அதைச் செய்ய முடியவில்லை. விவரம் திரையில் உள்ளது.",
    "tanglish": "Sorry, adha panna mudiyala. Details screen la irukku.",
}


class Brain:
    def __init__(self, config, safety, emit, voice):
        self.config = config
        self.safety = safety
        self.emit = emit
        self.voice = voice
        self.history: deque = deque(maxlen=2 * int(config.get("brain.history_turns", 6)))
        self._busy = threading.Lock()
        self._client = None
        self._json_mode_for: set[str] = set()
        self.on_activity = lambda: None

    # ── public ──
    @property
    def busy(self) -> bool:
        return self._busy.locked()

    def client(self):
        if self._client is None:
            self._client = build_client(self.config)
        return self._client

    def reset_client(self) -> None:
        self._client = None

    def warmup(self) -> None:
        def progress(pct: int, message: str) -> None:
            self.emit("backend_status", {"mode": self.config.get("brain.mode"), "ok": None, "message": message, "progress": pct})

        def run():
            try:
                self.emit("backend_status", {"mode": self.config.get("brain.mode"), "ok": None, "message": f"Warming up {self.client().label}…"})
                self.client().warmup(progress)
                ok, message = self.client().health()
                self.emit("backend_status", {"mode": self.config.get("brain.mode"), "ok": ok, "message": message})
            except Exception as exc:
                self.emit("backend_status", {"mode": self.config.get("brain.mode"), "ok": False, "message": str(exc)})

        threading.Thread(target=run, name="llm-warmup", daemon=True).start()

    def submit(self, text: str, lang: str | None = None) -> bool:
        if not self._busy.acquire(blocking=False):
            self.emit("toast", {"text": "Still working on the last request — press Stop to cancel it.", "kind": "warn"})
            return False
        threading.Thread(target=self._run, args=(text, lang), name="brain", daemon=True).start()
        return True

    # ── pipeline ──
    def _run(self, text: str, lang: str | None) -> None:
        started = time.perf_counter()
        self.voice.busy = True
        self.safety.reset()
        self.on_activity()
        lang = lang or detect_language(text)
        self.emit("lang", {"lang": lang, "badge": badge(lang)})
        self.emit("user", {"text": text, "lang": lang})
        reply = ""
        spoken = None                       # shorter text to say aloud (errors are shown in full but spoken briefly)
        try:
            routed = route(text)
            if routed:
                tool, args = routed
                self.emit("state", {"state": "acting", "detail": "Fast path"})
                result = self.run_tool(tool, args, path="fast")
                reply = fast_reply(tool, args, result, lang)
            else:
                reply = self._agent(text, lang)
        except StopRequested as exc:
            reply = {"en": f"Stopped. {exc}", "ta": "நிறுத்திவிட்டேன்.", "tanglish": "Stop panniten."}[lang]
            spoken = {"en": "Stopped.", "ta": "நிறுத்திவிட்டேன்.", "tanglish": "Stop panniten."}[lang]
        except LLMError as exc:
            reply = str(exc)
            spoken = SPOKEN_ERROR[lang]
            self.emit("toast", {"text": reply, "kind": "error"})
        except Exception as exc:
            log.exception("brain failure")
            reply = f"Something went wrong: {exc}"
            spoken = SPOKEN_ERROR[lang]
        finally:
            self.history.append({"role": "user", "content": text})
            self.history.append({"role": "assistant", "content": reply})
            self.emit("reply", {"text": reply, "lang": detect_language(reply), "ms": int((time.perf_counter() - started) * 1000)})
            self.emit("state", {"state": "idle"})
            self.voice.busy = False
            self._busy.release()
        self.voice.speak(spoken or reply)

    def run_tool(self, tool: str, args: dict, path: str = "agent") -> dict:
        """Execute one tool through the safety gate and log it to the HUD."""
        self.safety.check()
        step_id = f"s{time.time_ns()}"
        risk, reason = self.safety.classify(tool, args, pc_control.active_window_title())
        self.emit("step", {"id": step_id, "tool": tool, "args": args, "status": "running", "risk": risk, "path": path})
        if risk == "high":
            self.emit("state", {"state": "approval", "detail": reason})
            if not self.safety.request_approval(tool, args, reason):
                self.emit("step", {"id": step_id, "status": "denied", "message": "You declined."})
                self.emit("state", {"state": "thinking"})
                return {"ok": False, "message": "The user declined this action. Do not retry it; ask what to do instead."}
            self.emit("state", {"state": "acting"})
        started = time.perf_counter()
        try:
            if tool == "screenshot_file":
                result = {"ok": True, "message": "Saved.", "path": vision.save_screenshot(SCREENSHOTS_DIR)}
            elif tool in AUTOMATION_TOOLS:
                with self.safety.automation():
                    result = pc_control.TOOLS[tool].fn(**args)
            elif tool in pc_control.TOOLS:
                result = pc_control.TOOLS[tool].fn(**args)
            else:
                result = {"ok": False, "message": f"Unknown tool '{tool}'."}
        except StopRequested:
            self.emit("step", {"id": step_id, "status": "stopped", "message": self.safety.stop_reason})
            raise
        except TypeError as exc:
            result = {"ok": False, "message": f"Bad arguments for {tool}: {exc}"}
        except Exception as exc:
            log.exception("tool %s failed", tool)
            result = {"ok": False, "message": f"{tool} failed: {exc}"}
        result["ms"] = int((time.perf_counter() - started) * 1000)
        self.emit("step", {"id": step_id, "status": "done" if result.get("ok") else "failed", "message": result.get("message", ""),
                           "data": result.get("data"), "output": result.get("output"), "ms": result["ms"]})
        return result

    # ── agent (LLM + tools + vision) ──
    def _system_prompt(self, lang: str, json_mode: bool) -> str:
        user = self.config.get("app.user_name") or "the user"
        prompt = f"""You are Jarvis, a fast, friendly assistant that controls {user}'s Windows laptop.

LANGUAGE: You understand English, Tamil (தமிழ்) and Tanglish (Tamil written in English letters, mixed with English).
{LANG_RULE[lang]} Keep replies to 1–2 short sentences — they are spoken aloud.

CONTROL:
- Prefer direct tools (open_app, open_url, web_search, youtube_play, window_action, volume, media, type_text, press_keys,
  open_folder, clipboard) — they are instant.
- Call `screenshot` ONLY when you must look at the screen to click or read something.
- Screen coordinates are normalized 0–1000: (0,0) top-left, (1000,1000) bottom-right of the latest screenshot.
  Always give `label` describing what you click.
- After clicking/typing, take another screenshot only if you need to verify or continue.
- Risky actions (sending, paying, deleting, shell commands) trigger an approval card; if the user declines, stop.
- When the task is done, reply briefly with what you did.

Now: {datetime.now():%A %d %B %Y, %I:%M %p}. Active window: "{pc_control.active_window_title()}"."""
        if json_mode:
            tools = "\n".join(
                f"- {s['function']['name']}({', '.join(s['function']['parameters']['properties'])}): {s['function']['description']}"
                for s in self._tool_schemas())
            prompt += f"""

TOOLS:
{tools}

Respond with ONLY one JSON object, either
{{"tool": "<name>", "args": {{...}}}}   to use a tool, or
{{"reply": "<message to the user>"}}    when finished."""
        return prompt

    def _tool_schemas(self) -> list[dict]:
        client = self.client()
        include = COMPACT_TOOLS if getattr(client, "compact_tools", False) else None
        schemas = pc_control.schemas(include)
        if getattr(client, "vision", True):
            schemas.append(SCREENSHOT_TOOL)
        return schemas

    def _interruptible(self, fn):
        """Run a blocking call (LLM request) in a worker so Stop / Esc / "stop" by voice abort within 0.1 s."""
        box: dict = {}
        done = threading.Event()

        def work():
            try:
                box["result"] = fn()
            except BaseException as exc:          # re-raised on the brain thread
                box["error"] = exc
            finally:
                done.set()

        threading.Thread(target=work, name="llm-call", daemon=True).start()
        while not done.wait(0.1):
            self.safety.check()
        self.safety.check()
        if "error" in box:
            raise box["error"]
        return box["result"]

    def _agent(self, text: str, lang: str) -> str:
        client = self.client()
        mode = self.config.get("brain.tool_mode", "auto")
        json_mode = mode == "json" or client.label in self._json_mode_for
        messages = [{"role": "system", "content": self._system_prompt(lang, json_mode)}, *self.history, {"role": "user", "content": text}]
        max_steps = int(self.config.get("brain.max_steps", 15))

        for _ in range(max_steps):
            self.safety.check()
            self.emit("state", {"state": "thinking", "detail": client.label})
            try:
                tools = None if json_mode else self._tool_schemas()
                reply = self._interruptible(lambda: client.chat(messages, tools=tools, json_mode=json_mode))
            except ToolsUnsupported:
                if mode == "native":
                    raise
                json_mode = True
                self._json_mode_for.add(client.label)
                messages[0] = {"role": "system", "content": self._system_prompt(lang, True)}
                continue

            calls = reply.tool_calls
            if json_mode:
                obj = parse_json_object(reply.content)
                if obj.get("tool"):
                    calls = [{"id": f"json_{time.time_ns()}", "name": obj["tool"], "arguments": obj.get("args") or {}}]
                else:
                    return str(obj.get("reply") or reply.content).strip() or "Done."
            if not calls:
                return reply.content or "Done."

            if json_mode:
                messages.append({"role": "assistant", "content": reply.content})
            else:
                messages.append({"role": "assistant", "content": reply.content, "tool_calls": calls})

            image = None
            results = []
            for call in calls:
                self.emit("state", {"state": "acting", "detail": call["name"]})
                if call["name"] == "screenshot":
                    frame = self.capture_frame()
                    image = frame.b64
                    result = {"ok": True, "message": f"Screenshot attached ({frame.width}x{frame.height}). Use 0-1000 coordinates."}
                else:
                    result = self.run_tool(call["name"], call.get("arguments") or {})
                results.append((call, result))
                content = json.dumps({k: v for k, v in result.items() if k in ("ok", "message", "data", "output")}, ensure_ascii=False)[:3000]
                if json_mode:
                    messages.append({"role": "user", "content": f"Tool {call['name']} result: {content}"})
                else:
                    messages.append({"role": "tool", "tool_call_id": call["id"], "name": call["name"], "content": content})

            # Simple answers (time, date…) are complete after one tool — answer now instead of a second slow model round.
            if results and all(c["name"] in DIRECT_REPLY_TOOLS and r.get("ok") for c, r in results):
                call, result = results[-1]
                return fast_reply(call["name"], call.get("arguments") or {}, result, lang)

            if image:
                # Keep only the newest screenshot in context (latency + RAM).
                for m in messages:
                    m.pop("images", None)
                messages.append({"role": "user", "content": "Current screen:", "images": [image]})
        return "I stopped after the maximum number of steps. Tell me if I should continue."

    def capture_frame(self) -> vision.Frame:
        cfg = self.config.section("vision")
        frame = vision.capture(int(cfg.get("max_width", 1280)), int(cfg.get("jpeg_quality", 75)), int(cfg.get("thumbnail_width", 300)))
        self.emit("frame", {"thumb": frame.thumb_b64, "w": frame.screen_width, "h": frame.screen_height, "ts": frame.ts})
        return frame
