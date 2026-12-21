"""English / Tamil / Tanglish voice pipeline.

STT : faster-whisper (multilingual `small`, int8 on CPU, preloaded at startup), language=None + bilingual
      initial_prompt; push-to-talk, click-to-talk (auto-stop on silence) and continuous VAD modes.
TTS : edge-tts neural voices with script detection — Tamil script → ta-IN voice, English/Tanglish → en-IN voice;
      mixed replies are split per script and stitched. pyttsx3 offline fallback.
Audio is played by the HUD (WebView2 <audio>) so its visualizer can react to speech.
"""
from __future__ import annotations

import os

# Must be set before huggingface_hub is imported (it's pulled in lazily by faster-whisper):
# the "xet" downloader can stall after an interrupted download, plain HTTP is reliable and resumable.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import asyncio
import logging
import queue
import threading
import time
from typing import Callable

import numpy as np

from .language import apply_corrections, detect_language, is_cancel_phrase, is_stop_phrase, script_segments
from .paths import MODELS_DIR

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
BLOCK = 800  # 50 ms
MODEL_SIZES_MB = {"tiny": 75, "base": 145, "small": 484, "large-v3-turbo": 1620}
MODEL_REPOS = {
    "tiny": "Systran/faster-whisper-tiny", "base": "Systran/faster-whisper-base", "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium", "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}


def direct_model_dir(name: str):
    return MODELS_DIR / "direct" / name


def download_model_direct(name: str, progress=None) -> str:
    """Plain resumable HTTP download of a faster-whisper model into a local folder.

    huggingface_hub's downloader stalls on some networks; plain HTTPS streaming is reliable and resumes after interruptions.
    """
    import requests

    repo = MODEL_REPOS.get(name)
    if not repo:
        raise RuntimeError(f"Unknown Whisper model '{name}'.")
    target = direct_model_dir(name)
    target.mkdir(parents=True, exist_ok=True)
    files = [s["rfilename"] for s in requests.get(f"https://huggingface.co/api/models/{repo}", timeout=20).json()["siblings"]
             if s["rfilename"].endswith((".json", ".txt", ".bin")) and s["rfilename"] != "README.md"]
    sizes = {}
    for f in files:
        head = requests.head(f"https://huggingface.co/{repo}/resolve/main/{f}", allow_redirects=True, timeout=20)
        sizes[f] = int(head.headers.get("content-length", 0))
    total = sum(sizes.values()) or 1
    done_before = 0
    for f in sorted(files, key=lambda x: sizes[x]):
        path, part = target / f, target / f"{f}.part"
        if path.exists() and path.stat().st_size == sizes[f]:
            done_before += sizes[f]
            continue
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        with requests.get(f"https://huggingface.co/{repo}/resolve/main/{f}", headers=headers, stream=True, timeout=(10, 60)) as r:
            if r.status_code not in (200, 206):
                raise RuntimeError(f"Download of {f} failed (HTTP {r.status_code}).")
            if r.status_code == 200:
                have = 0
            with open(part, "ab" if have else "wb") as out:
                for chunk in r.iter_content(1 << 20):
                    out.write(chunk)
                    have += len(chunk)
                    if progress:
                        progress((done_before + have) / total, (done_before + have) / 2**20, total / 2**20)
        part.replace(path)
        done_before += sizes[f]
    (target / ".complete").write_text("ok")
    return str(target)
HALLUCINATIONS = {"thank you.", "thanks for watching!", "thank you for watching.", "you", "bye.", "subtitles by the amara.org community"}


def normalize_audio(audio: np.ndarray, target_peak: float = 0.9) -> np.ndarray:
    """Boost quiet microphones (Whisper guesses on faint audio). Gain is capped so silence isn't amplified into noise."""
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-4:
        return audio
    return (audio * min(target_peak / peak, 20.0)).astype(np.float32)


def confidence_of(segments) -> float:
    """0–1 confidence from Whisper's average log-probability, discounted by its 'no speech' probability."""
    if not segments:
        return 0.0
    total = sum(max(1, len(s.text)) for s in segments)
    logprob = sum(s.avg_logprob * max(1, len(s.text)) for s in segments) / total
    no_speech = max(s.no_speech_prob for s in segments)
    return float(max(0.0, min(1.0, np.exp(logprob) * (1 - no_speech * 0.5))))


def list_input_devices() -> list[dict]:
    import sounddevice as sd

    try:
        devices = sd.query_devices()
        default_in = sd.default.device[0] if sd.default.device else -1
    except Exception:
        return []
    out, seen = [], set()
    for idx, d in enumerate(devices):
        if d.get("max_input_channels", 0) > 0:
            name = d["name"].strip()
            if name in seen:               # same mic appears once per host API
                continue
            seen.add(name)
            out.append({"index": idx, "name": name, "default": idx == default_in})
    return out


class VoiceEngine:
    def __init__(self, get_cfg: Callable[[], dict], emit: Callable[[str, dict], None], on_transcript: Callable[[str, str], None]):
        self._get_cfg = get_cfg
        self._emit = emit
        self._on_transcript = on_transcript
        self._model = None
        self._model_lock = threading.Lock()
        self.stt_status = "off"
        self.stt_message = ""
        self._rec_lock = threading.Lock()
        self._recording = False
        self._frames: list[np.ndarray] = []
        self._stop_flag = threading.Event()
        self._continuous = False
        self._last_heard = 0.0
        self._tts_active = False
        self.busy = False                 # set by the brain while it works (continuous mode waits)
        self.on_interrupt: Callable[[str], None] = lambda reason: None   # wired to safety.stop by the app
        self._tts_cancel = threading.Event()
        self._tts_queue: queue.Queue = queue.Queue()
        threading.Thread(target=self._tts_worker, name="tts", daemon=True).start()

    # ═════════════════════════════ STT ═════════════════════════════
    def preload(self) -> None:
        """Load Whisper in the background so the first command has no cold start."""
        threading.Thread(target=self._load_model, name="whisper-load", daemon=True).start()

    def _load_model(self) -> None:
        cfg = self._get_cfg()
        if not cfg.get("stt_enabled", True):
            self._set_stt("off", "Speech recognition is off.")
            return
        with self._model_lock:
            if self._model is not None:
                return
            name = cfg.get("whisper_model", "small")
            self._set_stt("loading", f"Loading speech model '{name}'…")
            try:
                from faster_whisper import WhisperModel

                kwargs = dict(device="cpu", compute_type=cfg.get("whisper_compute_type", "int8"),
                              cpu_threads=max(2, (os.cpu_count() or 4) // 2))
                local = direct_model_dir(name)
                if (local / ".complete").exists():
                    self._model = WhisperModel(str(local), **kwargs)
                else:
                    try:
                        self._model = WhisperModel(name, local_files_only=True, download_root=str(MODELS_DIR), **kwargs)  # older cache
                    except Exception:
                        last = [-1]

                        def progress(frac, done_mb, total_mb):
                            pct = int(frac * 100)
                            if pct != last[0]:
                                last[0] = pct
                                self._set_stt("loading", f"Downloading speech model '{name}' {pct}% ({done_mb:.0f} of {total_mb:.0f} MB, first run only)…")

                        self._model = WhisperModel(download_model_direct(name, progress), **kwargs)
                self._set_stt("loading", f"Warming up speech model '{name}'…")
                list(self._model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")[0])  # warm-up
                self._set_stt("ready", f"Speech model '{name}' ready — English, தமிழ், Tanglish.")
            except Exception as exc:
                log.exception("whisper load failed")
                self._model = None
                self._set_stt("error", f"Speech model failed to load: {exc}. Check your internet connection for the first download.")

    def _set_stt(self, status: str, message: str) -> None:
        self.stt_status = status
        self.stt_message = message
        self._emit("voice_status", {"stt": status, "message": message, "mic": bool(list_input_devices())})

    def reload(self) -> None:
        with self._model_lock:
            self._model = None
        self.preload()

    def transcribe(self, audio: np.ndarray) -> tuple[str, str, float]:
        """Return (text, whisper_language, confidence 0–1). Auto-detects en/ta; re-runs pinned if Whisper guesses another language."""
        if self._model is None:
            raise RuntimeError("Speech model is still loading…" if self.stt_status == "loading" else "Speech recognition is unavailable.")
        cfg = self._get_cfg()
        audio = normalize_audio(audio)
        words = [w for w in cfg.get("custom_words", []) if w.strip()]
        # A short, neutral prompt: long command-style prompts / hotwords bias Whisper into "hearing" commands.
        prompt = " ".join(filter(None, [cfg.get("initial_prompt", ""), ", ".join(words)])) or None
        opts = dict(task="transcribe", beam_size=int(cfg.get("whisper_beam_size", 5)), initial_prompt=prompt,
                    vad_filter=True, vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 300},
                    condition_on_previous_text=False, without_timestamps=True, temperature=[0.0, 0.2, 0.4])

        def run(language):
            segs, info = self._model.transcribe(audio, language=language, **opts)
            segs = list(segs)
            return "".join(s.text for s in segs).strip(), info, confidence_of(segs)

        lang = self._pick_language(audio, cfg)
        text, _, conf = run(lang)
        log.info("heard %r lang=%s conf=%.2f rms=%.3f", text, lang, conf, float(np.sqrt(np.mean(audio * audio))) if audio.size else 0)
        return text, lang, conf

    def _pick_language(self, audio: np.ndarray, cfg: dict) -> str:
        """English or Tamil only. Whisper's free auto-detect hears Tamil/Tanglish accents as Malayalam/Telugu
        (measured on real speech: ml 0.55, en 0.13, ta 0.05), so it must never be allowed to pick other languages."""
        pinned = cfg.get("stt_language", "auto")
        if pinned in ("en", "ta"):
            return pinned
        try:
            _, _, probs = self._model.detect_language(audio)
            p = dict(probs)
        except Exception:
            return "en"
        # Tamil script output only when Tamil clearly dominates; Tanglish transcribes best as romanised English.
        return "ta" if p.get("ta", 0) > 2.5 * p.get("en", 0) else "en"

    # ═════════════════════════ microphone capture ═════════════════════════
    def has_microphone(self) -> bool:
        return bool(list_input_devices())

    def _device_index(self):
        wanted = (self._get_cfg().get("input_device") or "").strip()
        if not wanted:
            return None
        for d in list_input_devices():
            if d["name"] == wanted:
                return d["index"]
        return None

    @property
    def recording(self) -> bool:
        return self._recording

    def start_capture(self, auto_stop: bool = False) -> bool:
        """Push-to-talk (auto_stop=False: stops on stop_capture) or click-to-talk (auto_stop=True: stops on silence)."""
        with self._rec_lock:
            if self._recording:
                return False
            if not self.has_microphone():
                self._emit("toast", {"text": "No microphone found — use the text box.", "kind": "warn"})
                return False
            self.stop_speaking()
            self._recording = True
            self._stop_flag.clear()
        threading.Thread(target=self._record_once, args=(auto_stop,), name="record", daemon=True).start()
        return True

    def stop_capture(self) -> None:
        self._stop_flag.set()

    def _record_once(self, auto_stop: bool) -> None:
        cfg = self._get_cfg()
        self._emit("listening", {"on": True})
        try:
            audio = self._capture(auto_stop, float(cfg.get("silence_seconds", 0.9)), float(cfg.get("max_record_seconds", 20)))
        except Exception as exc:
            log.exception("recording failed")
            self._emit("toast", {"text": f"Microphone error: {exc}", "kind": "error"})
            audio = None
        finally:
            self._recording = False
            self._emit("listening", {"on": False})
        if audio is not None:
            self._process_audio(audio)

    def _capture(self, auto_stop: bool, silence_s: float, max_s: float, wait_for_speech_s: float = 6.0):
        import sounddevice as sd

        frames: list[np.ndarray] = []
        noise_floor, speech, silent_blocks, started = 0.0, False, 0, time.time()
        level_at = 0.0
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=BLOCK, device=self._device_index()) as stream:
            while not self._stop_flag.is_set():
                block, _ = stream.read(BLOCK)
                block = block[:, 0].copy()
                frames.append(block)
                rms = float(np.sqrt(np.mean(block * block)))
                now = time.time()
                if now - level_at > 0.05:
                    self._emit("mic_level", {"level": min(1.0, rms * 12)})
                    level_at = now
                elapsed = now - started
                if elapsed < 0.3:
                    noise_floor = max(noise_floor, rms)
                    continue
                if auto_stop:
                    threshold = max(0.012, noise_floor * 2.5)
                    if rms > threshold:
                        speech, silent_blocks = True, 0
                    elif speech:
                        silent_blocks += 1
                    if speech and silent_blocks * BLOCK / SAMPLE_RATE >= silence_s:
                        break
                    if not speech and elapsed > wait_for_speech_s:
                        return None
                if elapsed > max_s:
                    break
        self._emit("mic_level", {"level": 0})
        audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        return audio if audio.size > SAMPLE_RATE * 0.35 else None

    def _process_audio(self, audio: np.ndarray) -> None:
        self._emit("state", {"state": "thinking", "detail": "Transcribing…"})
        try:
            started = time.perf_counter()
            text, whisper_lang, conf = self.transcribe(audio)
            ms = int((time.perf_counter() - started) * 1000)
        except Exception as exc:
            self._emit("toast", {"text": str(exc), "kind": "warn"})
            self._emit("state", {"state": "idle"})
            return
        if not text or text.lower() in HALLUCINATIONS:
            self._emit("transcript", {"text": "", "final": True})
            self._emit("state", {"state": "idle", "detail": "Didn't catch that"})
            return
        heard = text
        text = apply_corrections(text, self._get_cfg().get("corrections", {}) or {})
        lang = detect_language(text)
        if whisper_lang == "ta" and lang == "en":
            lang = "tanglish"            # Tamil speech that Whisper wrote in Latin letters
        min_conf = float(self._get_cfg().get("min_confidence", 0.45))
        self._emit("transcript", {"text": text, "heard": heard, "lang": lang, "final": True, "ms": ms, "conf": round(conf, 2),
                                  "low": conf < min_conf})
        if conf < min_conf and not (is_stop_phrase(text) or is_cancel_phrase(text)):
            # Don't act on a guess — ask again (and show what was heard so it can be fixed with ✎).
            self._emit("state", {"state": "idle", "detail": "Not sure what I heard"})
            self.speak({"en": f"Sorry, I'm not sure I heard that right. Did you say: {text}? Please say it again.",
                        "ta": "மன்னிக்கவும், சரியாகக் கேட்கவில்லை. மீண்டும் சொல்லுங்கள்.",
                        "tanglish": "Sorry, sariya kekkala. Innoru vaati sollunga."}[lang])
            self._last_heard = time.time()
            return
        if self.busy:
            # Jarvis is still working: only "stop" / "cancel" are acted on (barge-in), everything else waits.
            if is_stop_phrase(text) or is_cancel_phrase(text):
                self.on_interrupt(f"You said “{text}”")
                if is_stop_phrase(text):
                    self.end_conversation(lang, "stopped")
            else:
                self._emit("toast", {"text": "Still working on your last request — say “stop” or “cancel” to abort it.", "kind": "warn"})
            return
        if self._continuous and is_stop_phrase(text):
            self.end_conversation(lang, "stopped")
            return
        self._last_heard = time.time()
        self._on_transcript(text, lang)

    # ── hands-free conversation: listen → act → reply → listen … until stopped ──
    def set_continuous(self, on: bool) -> None:
        if on == self._continuous:
            return
        if on and not self.has_microphone():
            self._emit("toast", {"text": "No microphone found — use the text box.", "kind": "warn"})
            return
        self._continuous = on
        self._emit("vad", {"on": on})
        if on:
            self._last_heard = time.time()
            if self._model is None:
                self._emit("toast", {"text": f"I'll start listening as soon as the speech model is ready. {self.stt_message}", "kind": "warn"})
            threading.Thread(target=self._continuous_loop, name="conversation", daemon=True).start()
        else:
            self._stop_flag.set()            # end any capture in progress

    def toggle_conversation(self) -> bool:
        self.set_continuous(not self._continuous)
        return self._continuous

    def end_conversation(self, lang: str = "en", why: str = "stopped") -> None:
        self.set_continuous(False)
        replies = {
            "stopped": {"en": "Okay, going quiet.", "ta": "சரி, நிறுத்துகிறேன்.", "tanglish": "Seri, stop panren."},
            "idle": {"en": "I'll go quiet now. Press the shortcut when you need me.",
                     "ta": "இப்போது அமைதியாகிறேன். தேவைப்படும்போது shortcut-ஐ அழுத்துங்கள்.",
                     "tanglish": "Ippo quiet aagiren. Venumna shortcut press pannunga."},
        }
        self.speak(replies[why].get(lang, replies[why]["en"]))

    @property
    def continuous(self) -> bool:
        return self._continuous

    def _continuous_loop(self) -> None:
        while self._continuous:
            cfg = self._get_cfg()
            if self.speaking or self._recording or self._model is None:
                if self.speaking or self.busy:
                    self._last_heard = time.time()   # replies / actions don't count as silence
                time.sleep(0.15)
                continue
            if self.busy:
                self._last_heard = time.time()
            idle_limit = float(cfg.get("conversation_idle_seconds", 60) or 0)
            if idle_limit and time.time() - self._last_heard > idle_limit:
                self.end_conversation(why="idle")
                return
            time.sleep(0.25)                 # let the speaker's echo die down after a reply
            if self.speaking:
                continue
            with self._rec_lock:
                if not self._continuous:
                    return
                self._recording = True
                self._stop_flag.clear()
            self._emit("listening", {"on": True})
            try:
                audio = self._capture(True, float(cfg.get("silence_seconds", 0.9)), float(cfg.get("max_record_seconds", 20)), wait_for_speech_s=8.0)
            except Exception as exc:
                log.exception("conversation capture failed")
                self._emit("toast", {"text": f"Microphone error: {exc}", "kind": "error"})
                self._continuous = False
                self._emit("vad", {"on": False})
                audio = None
            finally:
                self._recording = False
                self._emit("listening", {"on": False})
            if audio is not None and self._continuous:
                self._process_audio(audio)

    # ═════════════════════════════ TTS ═════════════════════════════
    def speak(self, text: str) -> None:
        cfg = self._get_cfg()
        if not cfg.get("tts_enabled", True) or not (text or "").strip():
            return
        self._tts_queue.put(text)

    def stop_speaking(self) -> None:
        while not self._tts_queue.empty():
            try:
                self._tts_queue.get_nowait()
            except queue.Empty:
                break
        self._tts_cancel.set()

    def tts_finished(self) -> None:
        """Kept for HUD compatibility (audio is now played natively)."""

    @property
    def speaking(self) -> bool:
        # Queued replies count too, so the conversation loop never records Jarvis' own voice.
        return self._tts_active or not self._tts_queue.empty()

    def _tts_worker(self) -> None:
        while True:
            text = self._tts_queue.get()
            self._tts_active = True
            self._tts_cancel.clear()
            cfg = self._get_cfg()
            try:
                audio = self._edge_tts(text, cfg) if cfg.get("tts_engine", "edge") == "edge" else None
                if audio and not self._tts_cancel.is_set():
                    self._play_mp3(audio)
                elif not self._tts_cancel.is_set():
                    self._pyttsx3(text, cfg)
            except Exception:
                log.exception("tts failed")
            finally:
                self._tts_active = False
                self._emit("speaking", {"on": False})

    def _play_mp3(self, data: bytes) -> None:
        """Decode with PyAV and play through the default speaker (no browser autoplay rules), streaming levels to the HUD."""
        import io

        import av
        import sounddevice as sd

        rate = 24000
        pcm_parts = []
        with av.open(io.BytesIO(data), format="mp3") as container:
            resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
            for frame in container.decode(audio=0):
                pcm_parts += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
            pcm_parts += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
        if not pcm_parts:
            return
        pcm = np.concatenate(pcm_parts).astype(np.float32)
        block = rate // 20                      # 50 ms
        self._emit("speaking", {"on": True})
        with sd.OutputStream(samplerate=rate, channels=1, dtype="float32") as out:
            for i in range(0, len(pcm), block):
                if self._tts_cancel.is_set():
                    break
                chunk = pcm[i : i + block]
                out.write(chunk.reshape(-1, 1))   # blocks in real time
                self._emit("tts_level", {"level": min(1.0, float(np.sqrt(np.mean(chunk * chunk))) * 6)})
        self._emit("tts_level", {"level": 0})

    @staticmethod
    def _edge_tts(text: str, cfg: dict) -> bytes | None:
        try:
            import edge_tts
        except ImportError:
            return None
        en_voice = cfg.get("english_voice", "en-IN-PrabhatNeural")
        ta_voice = cfg.get("tamil_voice", "ta-IN-ValluvarNeural")
        rate = cfg.get("tts_rate", "+0%")

        async def synth() -> bytes:
            out = bytearray()
            for script, chunk in script_segments(text):
                voice = ta_voice if script == "ta" else en_voice
                async for part in edge_tts.Communicate(chunk, voice, rate=rate).stream():
                    if part["type"] == "audio":
                        out += part["data"]
            return bytes(out)

        try:
            return asyncio.run(asyncio.wait_for(synth(), timeout=20)) or None
        except Exception as exc:          # offline / blocked → fallback
            log.warning("edge-tts unavailable (%s) — using offline voice", exc)
            return None

    def _pyttsx3(self, text: str, cfg: dict) -> None:
        import pyttsx3

        self._emit("speaking", {"on": True, "simulated": True})
        engine = pyttsx3.init()
        engine.setProperty("rate", int(cfg.get("pyttsx3_rate", 185)))
        if detect_language(text) == "ta":
            tamil = next((v for v in engine.getProperty("voices") if "tamil" in (v.name or "").lower()), None)
            if tamil:
                engine.setProperty("voice", tamil.id)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
