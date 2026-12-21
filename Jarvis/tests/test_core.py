import unittest

from backend.brain import fast_reply, route
from backend.language import apply_corrections, detect_language, is_cancel_phrase, is_stop_phrase, script_segments
from backend.llm import parse_json_object
from backend.safety import Safety, StopRequested

SAFETY_CFG = {
    "high_risk_keywords": ["send", "buy", "pay", "delete", "checkout", "anuppu"],
    "messaging_windows": ["Teams", "WhatsApp", "Outlook"],
    "blocked_shell_patterns": [r"format\s+[a-z]:", "diskpart"],
}


class RouterTests(unittest.TestCase):
    CASES = [
        # English
        ("open chrome", "open_app", {"name": "chrome"}),
        ("Jarvis, launch VS Code.", "open_app", {"name": "VS Code"}),
        ("open youtube", "open_url", {"url": "https://www.youtube.com"}),
        ("go to github.com/microsoft", "open_url", {"url": "github.com/microsoft"}),
        ("open downloads", "open_folder", {"path": "downloads"}),
        ("close this window", "window_action", {"action": "close"}),
        ("close notepad", "close_app", {"name": "notepad"}),
        ("search for react hooks", "web_search", {"query": "react hooks", "site": "google"}),
        ("search lofi beats on youtube", "web_search", {"query": "lofi beats", "site": "youtube"}),
        ("play arijit singh songs on youtube", "youtube_play", {"query": "arijit singh songs"}),
        ("volume 40", "volume", {"action": "set", "level": 40}),
        ("mute", "volume", {"action": "mute"}),
        ("next song", "media", {"action": "next"}),
        ("pause", "media", {"action": "play_pause"}),
        ("take a screenshot", "screenshot_file", {}),
        ("what time is it", "get_time", {}),
        ("snap left", "window_action", {"action": "snap_left"}),
        ("show desktop", "window_action", {"action": "show_desktop"}),
        ("type Hello world", "type_text", {"text": "Hello world"}),
        ("copy", "press_keys", {"keys": "ctrl+c"}),
        ("scroll down", "scroll", {"amount": -6}),
        # Tanglish
        ("Chrome open pannu", "open_app", {"name": "Chrome"}),
        ("file explorer-a open pannu", "open_app", {"name": "file explorer"}),
        ("downloads folder open pannu", "open_folder", {"path": "downloads"}),
        ("google chrome open pannu", "open_app", {"name": "google chrome"}),
        ("intha window close pannu", "window_action", {"action": "close"}),
        ("notepad-a close pannu", "close_app", {"name": "notepad"}),
        ("youtube la lofi music search pannu", "web_search", {"query": "lofi music", "site": "youtube"}),
        ("ilayaraja songs youtube la podu", "youtube_play", {"query": "ilayaraja songs"}),
        ("volume konjam kammi pannu", "volume", {"action": "down"}),
        ("volume athigam pannu", "volume", {"action": "up"}),
        ("adutha song", "media", {"action": "next"}),
        ("time enna", "get_time", {}),
        ("inniki date enna", "get_date", {}),
        ("hello world nu type pannu", "type_text", {"text": "hello world"}),
        ("screenshot edu", "screenshot_file", {}),
        ("laptop lock pannu", "lock_screen", {}),
        # Tamil
        ("குரோம் திற", "open_app", {"name": "chrome"}),
        ("நேரம் என்ன", "get_time", {}),
        ("Timeனைக்கு", "get_time", {}),
        ("time என்ன", "get_time", {}),
        ("சத்தம் குறை", "volume", {"action": "down"}),
        ("அடுத்த பாட்டு போடு", "media", {"action": "next"}),
        ("இந்த window மூடு", "window_action", {"action": "close"}),
    ]

    def test_fast_path_commands(self):
        for text, tool, args in self.CASES:
            with self.subTest(text=text):
                self.assertEqual(route(text), (tool, args))

    def test_complex_requests_go_to_the_agent(self):
        for text in ["reply to the latest email from priya saying I'll join at 5",
                     "find the cheapest flight to Chennai next friday",
                     "intha page-la irukura form fill pannu",
                     "என் கடைசி email-ஐ படி"]:
            with self.subTest(text=text):
                self.assertIsNone(route(text))

    def test_fast_replies_follow_the_users_language(self):
        result = {"ok": True, "message": "Opening chrome."}
        self.assertEqual(fast_reply("open_app", {"name": "Chrome"}, result, "en"), "Opening Chrome.")
        self.assertEqual(fast_reply("open_app", {"name": "Chrome"}, result, "ta"), "Chrome திறக்கிறேன்.")
        self.assertEqual(fast_reply("open_app", {"name": "Chrome"}, result, "tanglish"), "Chrome open panren.")
        self.assertIn("couldn't", fast_reply("open_app", {"name": "x"}, {"ok": False, "message": "couldn't find x"}, "en"))


class LanguageTests(unittest.TestCase):
    def test_detection(self):
        self.assertEqual(detect_language("Open Chrome and check my downloads"), "en")
        self.assertEqual(detect_language("இன்று வானிலை எப்படி இருக்கு?"), "ta")
        self.assertEqual(detect_language("Today schedule enna nu sollu"), "tanglish")
        self.assertEqual(detect_language("Chrome open pannu"), "tanglish")
        self.assertEqual(detect_language("இன்னைக்கு meeting இருக்கா?"), "tanglish")
        self.assertEqual(detect_language("la la land movie"), "en")

    def test_script_segments_for_dual_voice(self):
        self.assertEqual(script_segments("Chrome திறக்கிறேன், please wait."),
                         [("en", "Chrome"), ("ta", "திறக்கிறேன்,"), ("en", "please wait.")])
        self.assertEqual(script_segments("Hello there!"), [("en", "Hello there!")])
        self.assertEqual(script_segments("வணக்கம்!"), [("ta", "வணக்கம்!")])

    def test_pronunciation_corrections(self):
        fixes = {"crome": "chrome", "note pad": "notepad", "panu": "pannu"}
        self.assertEqual(apply_corrections("Crome open panu", fixes), "chrome open pannu")
        self.assertEqual(apply_corrections("open note pad", fixes), "open notepad")
        self.assertEqual(apply_corrections("chromecast", fixes), "chromecast")
        self.assertEqual(route(apply_corrections("Crome open panu", fixes)), ("open_app", {"name": "chrome"}))

    def test_stop_phrases_end_the_conversation(self):
        for t in ["Stop listening.", "Goodbye, Jarvis!", "that's all", "podhum", "போதும்", "stop pannu", "Jarvis, bye"]:
            self.assertTrue(is_stop_phrase(t), t)
        for t in ["stop the music", "close this window", "pothum nu type pannu"]:
            self.assertFalse(is_stop_phrase(t), t)
        for t in ["cancel", "Wait!", "vendam", "வேண்டாம்"]:
            self.assertTrue(is_cancel_phrase(t), t)
        self.assertFalse(is_cancel_phrase("cancel my meeting at 5"))


class BrainInterruptTests(unittest.TestCase):
    def test_stop_aborts_a_slow_llm_call_immediately(self):
        import threading
        import time as _time

        from backend.brain import Brain

        brain = Brain.__new__(Brain)
        brain.safety = Safety(lambda: SAFETY_CFG, lambda e, d: None)
        threading.Timer(0.2, lambda: brain.safety.stop("You said stop")).start()
        started = _time.perf_counter()
        with self.assertRaises(StopRequested):
            brain._interruptible(lambda: _time.sleep(5))
        self.assertLess(_time.perf_counter() - started, 1.0)


class FuzzyAppTests(unittest.TestCase):
    def test_close_spellings_resolve_to_known_apps(self):
        from backend.pc_control import APP_ALIASES, _alias

        self.assertEqual(_alias("crome"), APP_ALIASES["chrome"])
        self.assertEqual(_alias("note pad"), APP_ALIASES["notepad"])
        self.assertEqual(_alias("excell"), APP_ALIASES["excel"])
        self.assertEqual(_alias("zzzz"), (None, []))


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.safety = Safety(lambda: SAFETY_CFG, lambda e, d: self.events.append((e, d)))

    def test_risk_levels(self):
        c = self.safety.classify
        self.assertEqual(c("delete_path", {"path": "x"})[0], "high")
        self.assertEqual(c("run_shell", {"command": "dir"})[0], "high")
        self.assertEqual(c("click", {"x": 1, "y": 1, "label": "Send button"})[0], "high")
        self.assertEqual(c("click", {"x": 1, "y": 1, "label": "Buy now"})[0], "high")
        self.assertEqual(c("click", {"x": 1, "y": 1, "label": "Search box"})[0], "medium")
        self.assertEqual(c("type_text", {"text": "hi", "press_enter": True}, "Chat | Microsoft Teams")[0], "high")
        self.assertEqual(c("type_text", {"text": "hi", "press_enter": True}, "Google - Chrome")[0], "medium")
        self.assertEqual(c("press_keys", {"keys": "enter"}, "WhatsApp")[0], "high")
        self.assertEqual(c("open_app", {"name": "chrome"})[0], "low")

    def test_blocked_shell(self):
        self.assertIsNotNone(self.safety.blocked_shell_reason("format c:"))
        self.assertIsNone(self.safety.blocked_shell_reason("Get-ChildItem"))

    def test_stop_aborts_and_denies_pending_approval(self):
        import threading

        result = {}
        t = threading.Thread(target=lambda: result.setdefault("r", self._approve_or_stop()))
        t.start()
        while not any(e == "approval" for e, _ in self.events):
            pass
        self.safety.stop("Esc pressed")
        t.join(2)
        self.assertEqual(result["r"], "stopped")
        with self.assertRaises(StopRequested):
            self.safety.check()

    def _approve_or_stop(self):
        try:
            return self.safety.request_approval("delete_path", {"path": "x"}, "Deletes a file")
        except StopRequested:
            return "stopped"

    def test_approval_resolution(self):
        import threading

        out = {}
        t = threading.Thread(target=lambda: out.setdefault("r", self.safety.request_approval("run_shell", {"command": "dir"}, "shell")))
        t.start()
        while not any(e == "approval" for e, _ in self.events):
            pass
        approval_id = next(d["id"] for e, d in self.events if e == "approval")
        self.safety.resolve(approval_id, True)
        t.join(2)
        self.assertTrue(out["r"])


class ConfigMigrationTests(unittest.TestCase):
    def test_v1_voice_settings_are_upgraded_once(self):
        from backend.config import _migrate

        old = {"voice": {"whisper_model": "small", "initial_prompt": "Vanakkam Jarvis, open Chrome…", "whisper_beam_size": 2, "tts_rate": "+5%"},
               "hotkeys": {"push_to_talk": "ctrl+space"}, "local": {"model": "qwen3-vl:2b"}}
        new = _migrate(old)
        self.assertNotIn("whisper_model", new["voice"])        # falls back to the new default (large-v3-turbo)
        self.assertNotIn("initial_prompt", new["voice"])
        self.assertEqual(new["voice"]["tts_rate"], "+5%")        # the user's other choices are kept
        self.assertEqual(new["hotkeys"]["push_to_talk"], "")
        self.assertEqual(new["local"]["model"], "qwen3-vl:2b-instruct")
        self.assertEqual(new["app"]["config_version"], 2)
        # A user who later picks 'small' on purpose keeps it.
        chosen = _migrate({"app": {"config_version": 2}, "voice": {"whisper_model": "small"}})
        self.assertEqual(chosen["voice"]["whisper_model"], "small")


class JsonModeTests(unittest.TestCase):
    def test_parse_json_object(self):
        self.assertEqual(parse_json_object('{"tool": "open_app", "args": {"name": "x"}}')["tool"], "open_app")
        self.assertEqual(parse_json_object('Sure! {"reply": "Done"} hope that helps')["reply"], "Done")
        self.assertEqual(parse_json_object("plain text"), {"reply": "plain text"})


if __name__ == "__main__":
    unittest.main()
