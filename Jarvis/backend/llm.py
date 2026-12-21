"""AI backends: local Ollama (native /api/chat) and cloud "Turbo" APIs (OpenAI-compatible).

Internal message format (shared by both clients):
    {"role": "system"|"user"|"assistant"|"tool", "content": str,
     "images": [base64 jpeg, ...],                       # optional, user messages
     "tool_calls": [{"id", "name", "arguments": dict}],  # optional, assistant messages
     "tool_call_id": str, "name": str}                   # tool messages
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

import requests

from . import secrets_store

log = logging.getLogger(__name__)

TURBO_PROVIDERS: dict[str, dict] = {
    "gemini": {"label": "Google Gemini", "base": "https://generativelanguage.googleapis.com/v1beta/openai",
               "model": "gemini-2.5-flash", "env": "GEMINI_API_KEY", "key_url": "https://aistudio.google.com/app/apikey"},
    "openai": {"label": "OpenAI", "base": "https://api.openai.com/v1", "model": "gpt-4.1-mini",
               "env": "OPENAI_API_KEY", "key_url": "https://platform.openai.com/api-keys"},
    "xai": {"label": "xAI Grok", "base": "https://api.x.ai/v1", "model": "grok-4-fast",
            "env": "XAI_API_KEY", "key_url": "https://console.x.ai"},
    "anthropic": {"label": "Anthropic Claude", "base": "https://api.anthropic.com/v1", "model": "claude-sonnet-4-5",
                  "env": "ANTHROPIC_API_KEY", "key_url": "https://console.anthropic.com/settings/keys"},
    "groq": {"label": "Groq", "base": "https://api.groq.com/openai/v1", "model": "meta-llama/llama-4-scout-17b-16e-instruct",
             "env": "GROQ_API_KEY", "key_url": "https://console.groq.com/keys"},
    "openrouter": {"label": "OpenRouter", "base": "https://openrouter.ai/api/v1", "model": "google/gemini-2.5-flash",
                   "env": "OPENROUTER_API_KEY", "key_url": "https://openrouter.ai/keys",
                   "headers": {"HTTP-Referer": "https://github.com/jarvis-desktop", "X-Title": "Jarvis"}},
    "deepseek": {"label": "DeepSeek (no vision)", "base": "https://api.deepseek.com/v1", "model": "deepseek-chat",
                 "env": "DEEPSEEK_API_KEY", "key_url": "https://platform.deepseek.com/api_keys", "vision": False},
    "mistral": {"label": "Mistral AI", "base": "https://api.mistral.ai/v1", "model": "mistral-medium-latest",
                "env": "MISTRAL_API_KEY", "key_url": "https://console.mistral.ai/api-keys"},
    "custom": {"label": "Custom (OpenAI-compatible)", "base": "", "model": "", "env": "CUSTOM_API_KEY", "key_url": ""},
}

TOOLS_UNSUPPORTED = re.compile(r"does not support tools|tools? (are|is) not supported|tool use is not supported|no tool support", re.I)


class LLMError(Exception):
    pass


class ToolsUnsupported(LLMError):
    pass


@dataclass
class LLMReply:
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    latency_ms: int = 0


def _error_text(resp: requests.Response) -> str:
    try:
        body = resp.json()
        err = body.get("error", body)
        return err.get("message", str(err)) if isinstance(err, dict) else str(err)
    except ValueError:
        return resp.text[:300]


# ─────────────────────────────── Ollama ────────────────────────────────
class OllamaClient:
    vision = True

    def __init__(self, cfg: dict, temperature: float, timeout: int):
        self.host = cfg.get("host", "http://localhost:11434").rstrip("/")
        self.model = cfg.get("model", "qwen3-vl:2b-instruct")
        self.keep_alive = cfg.get("keep_alive", "10m")
        self.num_ctx = int(cfg.get("num_ctx", 4096))
        self.max_tokens = int(cfg.get("max_tokens", 400))
        self.compact_tools = bool(cfg.get("compact_tools", True))
        self.auto_pull = bool(cfg.get("auto_pull", True))
        self.think = cfg.get("think", False)
        self.temperature = temperature
        self.timeout = timeout
        self.label = f"Ollama · {self.model}"

    @staticmethod
    def _to_ollama(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            msg = {"role": m["role"], "content": m.get("content") or ""}
            if m.get("images"):
                msg["images"] = m["images"]
            if m.get("tool_calls"):
                msg["tool_calls"] = [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in m["tool_calls"]]
            if m["role"] == "tool" and m.get("name"):
                msg["tool_name"] = m["name"]
            out.append(msg)
        return out

    def chat(self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False) -> LLMReply:
        body: dict = {
            "model": self.model,
            "messages": self._to_ollama(messages),
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": self.max_tokens},
        }
        if tools:
            body["tools"] = tools
        if json_mode:
            body["format"] = "json"
        if self.think is False and self.model.lower().startswith("qwen3"):
            body["think"] = False
        started = time.perf_counter()
        try:
            resp = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
            if resp.status_code == 400 and "think" in body and "think" in _error_text(resp).lower():
                body.pop("think")
                resp = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
        except requests.ConnectionError as exc:
            raise LLMError(f"Ollama isn't running at {self.host}. Start Ollama, then: ollama pull {self.model}") from exc
        except requests.Timeout as exc:
            raise LLMError(f"The local model took longer than {self.timeout}s. Try a smaller/instruct model, or switch to TURBO API for speed.") from exc
        if resp.status_code != 200:
            text = _error_text(resp)
            if TOOLS_UNSUPPORTED.search(text):
                raise ToolsUnsupported(text)
            if resp.status_code == 404:
                raise LLMError(f"Model '{self.model}' not found. Run: ollama pull {self.model}")
            raise LLMError(f"Ollama error {resp.status_code}: {text}")
        msg = resp.json().get("message", {})
        calls = [
            {"id": f"call_{i}", "name": c["function"]["name"], "arguments": _as_dict(c["function"].get("arguments"))}
            for i, c in enumerate(msg.get("tool_calls") or [])
        ]
        return LLMReply(_strip_think(msg.get("content", "")), calls, int((time.perf_counter() - started) * 1000))

    def has_model(self) -> bool:
        tags = requests.get(f"{self.host}/api/tags", timeout=3).json()
        names = {m["name"] for m in tags.get("models", [])}
        return self.model in names or f"{self.model}:latest" in names

    def pull(self, progress) -> None:
        """Download the model, reporting progress(percent, message)."""
        with requests.post(f"{self.host}/api/pull", json={"model": self.model, "stream": True}, stream=True, timeout=(5, 3600)) as resp:
            if resp.status_code != 200:
                raise LLMError(f"Couldn't download {self.model}: {_error_text(resp)}")
            last = -1
            for line in resp.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                if event.get("error"):
                    raise LLMError(f"Couldn't download {self.model}: {event['error']}")
                total, done = event.get("total"), event.get("completed")
                if total and done is not None:
                    pct = int(done * 100 / total)
                    if pct != last:
                        last = pct
                        progress(pct, f"Downloading AI model {self.model}: {pct}% of {total / 2**30:.1f} GB (first run only)…")

    def warmup(self, progress=None) -> None:
        """Make sure the model exists, then load it into RAM so the first command is fast."""
        if self.auto_pull and progress and not self.has_model():
            self.pull(progress)
        requests.post(f"{self.host}/api/generate", json={"model": self.model, "keep_alive": self.keep_alive}, timeout=max(self.timeout, 300))

    def health(self) -> tuple[bool, str]:
        try:
            tags = requests.get(f"{self.host}/api/tags", timeout=3).json()
        except requests.RequestException:
            return False, "Ollama is not running — install from ollama.com and start it."
        names = [m["name"] for m in tags.get("models", [])]
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if wanted not in names and self.model not in names:
            return False, f"Model not downloaded. Run: ollama pull {self.model}"
        return True, f"Ollama ready · {self.model}"


# ───────────────────────── Cloud (OpenAI-compatible) ─────────────────────────
class OpenAICompatClient:
    def __init__(self, provider: str, cfg: dict, temperature: float, timeout: int):
        meta = TURBO_PROVIDERS.get(provider, TURBO_PROVIDERS["custom"])
        self.provider = provider
        self.base = (cfg.get("base_url") if provider == "custom" else meta["base"]) or meta["base"]
        self.model = (cfg.get("models", {}) or {}).get(provider) or meta["model"]
        self.key = secrets_store.get_key(provider, meta.get("env"))
        self.headers = {"Content-Type": "application/json", **meta.get("headers", {})}
        if self.key:
            self.headers["Authorization"] = f"Bearer {self.key}"
        self.vision = meta.get("vision", True)
        self.temperature = temperature
        self.timeout = timeout
        self.label = f"{meta['label']} · {self.model}"

    @staticmethod
    def _to_openai(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m.get("tool_call_id", ""), "content": m.get("content", "")})
                continue
            if m.get("images"):
                parts = [{"type": "text", "text": m.get("content") or ""}]
                parts += [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}} for img in m["images"]]
                out.append({"role": m["role"], "content": parts})
                continue
            msg = {"role": m["role"], "content": m.get("content") or ("" if not m.get("tool_calls") else None)}
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                    for c in m["tool_calls"]
                ]
            out.append(msg)
        return out

    def chat(self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False) -> LLMReply:
        if not self.key and self.provider != "custom":
            raise LLMError(f"Add your {TURBO_PROVIDERS[self.provider]['label']} API key in Settings → Turbo API.")
        if not self.base:
            raise LLMError("Set the base URL for the custom provider in Settings.")
        body: dict = {"model": self.model, "messages": self._to_openai(messages), "temperature": self.temperature}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        try:
            resp = requests.post(f"{self.base.rstrip('/')}/chat/completions", json=body, headers=self.headers, timeout=self.timeout)
        except requests.RequestException as exc:
            raise LLMError(f"Couldn't reach {self.label}: {exc}") from exc
        if resp.status_code != 200:
            text = _error_text(resp)
            if TOOLS_UNSUPPORTED.search(text):
                raise ToolsUnsupported(text)
            hint = " — check the API key." if resp.status_code in (401, 403) or "api key" in text.lower() else ""
            raise LLMError(f"{self.label} error {resp.status_code}: {text[:250]}{hint}")
        msg = resp.json()["choices"][0]["message"]
        calls = [
            {"id": c.get("id") or f"call_{i}", "name": c["function"]["name"], "arguments": _as_dict(c["function"].get("arguments"))}
            for i, c in enumerate(msg.get("tool_calls") or [])
        ]
        return LLMReply(_strip_think(msg.get("content") or ""), calls, int((time.perf_counter() - started) * 1000))

    def warmup(self, progress=None) -> None:
        return None

    def health(self) -> tuple[bool, str]:
        try:
            reply = self.chat([{"role": "user", "content": "Reply with: OK"}])
        except LLMError as exc:
            return False, str(exc)
        return True, f"{self.label} ready ({reply.latency_ms} ms)"


# ─────────────────────────────── helpers ────────────────────────────────
def _as_dict(arguments) -> dict:
    if isinstance(arguments, dict):
        return arguments
    if not arguments:
        return {}
    try:
        value = json.loads(arguments)
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError):
        return {}


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def parse_json_object(text: str) -> dict:
    """Leniently pull the first JSON object out of a model reply (for JSON tool mode)."""
    text = (text or "").strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            value = json.loads(text[start : end + 1])
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    return {"reply": text}


def build_client(config) -> OllamaClient | OpenAICompatClient:
    brain = config.section("brain")
    temperature = float(brain.get("temperature", 0.2))
    timeout = int(brain.get("request_timeout", 90))
    if brain.get("mode") == "turbo":
        turbo = config.section("turbo")
        return OpenAICompatClient(turbo.get("provider", "gemini"), turbo, temperature, timeout)
    return OllamaClient(config.section("local"), temperature, timeout)
