"""English / Tamil / Tanglish detection and script segmentation (pure, unit-tested)."""
from __future__ import annotations

import re

TAMIL_CHAR = re.compile(r"[\u0B80-\u0BFF]")
LATIN_CHAR = re.compile(r"[A-Za-z]")
WORD = re.compile(r"[A-Za-z]+")

# Common romanised-Tamil words that signal Tanglish when written in Latin script.
TANGLISH_WORDS = {
    "vanakkam", "enna", "ennu", "epdi", "eppadi", "eppo", "ippo", "inga", "anga", "enga", "yaaru", "yen", "edhu", "ethu",
    "pannu", "pannunga", "panna", "panni", "pannidu", "panniru", "panren", "panniten", "panu", "pannuga", "seyyi",
    "sollu", "sollunga", "solla", "iruku", "irukku", "irukka", "irukkaa", "illa", "illai", "illaya", "venum", "vendam",
    "venam", "theriyuma", "theriyum", "theriyala", "therla", "aama", "seri", "sari", "romba", "konjam", "nalla",
    "nallaa", "inniki", "innaiku", "innaikku", "naalaiki", "naalaikku", "nethu", "naan", "nee", "neenga", "avan", "aval",
    "avanga", "namma", "enoda", "ennoda", "unoda", "unnoda", "kammi", "korai", "korachu", "athigam", "adhigam", "jaasthi",
    "jasthi", "podu", "poda", "kudu", "kodu", "paaru", "paru", "vaa", "va", "po", "poi", "thira", "thiranthu", "moodu",
    "mudu", "thedu", "adutha", "munnadi", "paatu", "paattu", "padam", "keela", "mela", "anuppu", "anupu", "edu",
    "eduthu", "maathu", "maathiten", "machi", "macha", "da", "di", "dei", "ah", "la", "le", "nu", "um", "dhan", "than",
}
# Very short particles only count when another Tanglish word is present.
WEAK_WORDS = {"da", "di", "ah", "la", "le", "nu", "um", "va", "po", "edu"}

BADGES = {"en": "EN", "ta": "தமிழ்", "tanglish": "TANGLISH"}


def detect_language(text: str) -> str:
    """Return 'ta' (Tamil script), 'tanglish' (code-mixed) or 'en'."""
    tamil = len(TAMIL_CHAR.findall(text or ""))
    latin = len(LATIN_CHAR.findall(text or ""))
    if tamil and (latin == 0 or tamil / (tamil + latin) > 0.85):
        return "ta"
    if tamil and latin:
        return "tanglish"
    words = [w.lower() for w in WORD.findall(text or "")]
    if not words:
        return "en"
    strong = sum(1 for w in words if w in TANGLISH_WORDS and w not in WEAK_WORDS)
    weak = sum(1 for w in words if w in WEAK_WORDS)
    if strong >= 2 or (strong == 1 and (weak >= 1 or strong / len(words) >= 0.2)):
        return "tanglish"
    return "en"


def badge(lang: str) -> str:
    return BADGES.get(lang, "EN")


_STOP_RE = re.compile(
    r"^(stop|stop listening|stop conversation|end conversation|that'?s all|that is all|goodbye|bye|bye bye|ok bye|"
    r"go to sleep|be quiet|enough|pothum|podhum|pothum da|podhum da|seri bye|sari bye|stop pannu|niruthu|nirutthu|"
    r"போதும்|நிறுத்து|பை|சரி பை)$"
)
_CANCEL_RE = re.compile(r"^(cancel|cancel it|cancel that|wait|hold on|stop it|stop that|vendam|venam|வேண்டாம்|cancel pannu)$")


def _normalize_short(text: str) -> str:
    t = re.sub(r"[.,!?।]+", "", (text or "").strip().lower())
    return re.sub(r"^(hey |ok |okay )?(jarvis|ஜார்விஸ்)[ ,]*|[ ,]*(jarvis|ஜார்விஸ்)$", "", t).strip()


def is_stop_phrase(text: str) -> bool:
    """Did the user ask to end the hands-free conversation? (English / Tanglish / Tamil)"""
    return bool(_STOP_RE.match(_normalize_short(text)))


def is_cancel_phrase(text: str) -> bool:
    """Did the user ask to cancel the task in progress (but keep talking)?"""
    return bool(_CANCEL_RE.match(_normalize_short(text)))


def apply_corrections(text: str, corrections: dict[str, str]) -> str:
    """Fix the user's personal mis-hearings ("crome" → "chrome"), whole words/phrases, case-insensitive.

    Longer phrases are applied first so "note pad" wins over "note".
    """
    for heard in sorted(corrections, key=len, reverse=True):
        meant = corrections[heard]
        if heard.strip():
            text = re.sub(rf"(?<![\w\u0B80-\u0BFF]){re.escape(heard.strip())}(?![\w\u0B80-\u0BFF])", meant, text, flags=re.I)
    return text


def script_segments(text: str, min_len: int = 3) -> list[tuple[str, str]]:
    """Split text into runs of ('ta', chunk) and ('en', chunk) for dual-voice TTS.

    Spaces, digits and punctuation stay attached to the current run; tiny runs merge into neighbours.
    """
    runs: list[list] = []
    for ch in text or "":
        if TAMIL_CHAR.match(ch):
            script = "ta"
        elif LATIN_CHAR.match(ch):
            script = "en"
        else:
            script = None
        if not runs:
            runs.append([script or "en", ch])
        elif script is None or script == runs[-1][0]:
            runs[-1][1] += ch
        else:
            runs.append([script, ch])

    merged: list[list] = []
    for script, chunk in runs:
        if merged and (len(chunk.strip()) < min_len or merged[-1][0] == script):
            merged[-1][1] += chunk
        else:
            merged.append([script, chunk])
    return [(s, c.strip()) for s, c in merged if c.strip()]
