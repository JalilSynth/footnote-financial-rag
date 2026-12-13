"""Provider-agnostic chat client (OpenAI-compatible) with a record/replay cache.

Works with any server that speaks the OpenAI chat-completions API, which today covers local
Ollama, Groq, OpenRouter, Gemini's OpenAI endpoint, vLLM and llama.cpp. Pick one with
FOOTNOTE_PROVIDER, or set FOOTNOTE_LLM_BASE_URL / FOOTNOTE_LLM_MODEL / FOOTNOTE_LLM_API_KEY.

Replay: every request is hashed (model + messages + tools) and its response stored in a JSON
cache. With FOOTNOTE_LLM_MODE=replay no network call is made, so evals, CI and the public demo
are reproducible and free. Record a cache once with a real model, commit it, replay forever.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

PROVIDERS = {
    "ollama": ("http://localhost:11434/v1", "qwen3:8b", None),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "meta-llama/llama-3.3-70b-instruct:free", "OPENROUTER_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash", "GEMINI_API_KEY"),
}


class ReplayMiss(RuntimeError):
    """Raised in replay mode when a request is not in the cache."""


@dataclass
class ChatResponse:
    content: str | None
    tool_calls: list[dict] = field(default_factory=list)  # [{"id", "name", "arguments": dict}]
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False
    raw: dict | None = None


class LLM:
    def __init__(self, provider: str | None = None, model: str | None = None,
                 base_url: str | None = None, api_key: str | None = None,
                 mode: str | None = None, cache_path: str | Path | None = None,
                 temperature: float = 0.0, timeout: float = 120.0):
        provider = provider or os.environ.get("FOOTNOTE_PROVIDER", "ollama")
        d_url, d_model, key_env = PROVIDERS.get(provider, (None, None, None))
        self.provider = provider
        self.base_url = (base_url or os.environ.get("FOOTNOTE_LLM_BASE_URL") or d_url or "").rstrip("/")
        self.model = model or os.environ.get("FOOTNOTE_LLM_MODEL") or d_model
        self.api_key = api_key or os.environ.get("FOOTNOTE_LLM_API_KEY") or (os.environ.get(key_env) if key_env else None)
        self.mode = mode or os.environ.get("FOOTNOTE_LLM_MODE", "record")  # live | record | replay
        self.temperature, self.timeout = temperature, timeout
        from . import config

        self.cache_path = Path(cache_path or os.environ.get("FOOTNOTE_LLM_CACHE", config.RUNS_DIR / "llm_cache.json"))
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        if self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text())

    @property
    def label(self) -> str:
        return f"{self.provider}/{self.model}"

    def _key(self, messages: list[dict], tools: list[dict] | None, json_mode: bool) -> str:
        blob = json.dumps({"m": self.model, "msg": messages, "t": tools, "j": json_mode, "T": self.temperature}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False) -> ChatResponse:
        key = self._key(messages, tools, json_mode)
        if self.mode in ("record", "replay") and key in self._cache:
            return self._parse(self._cache[key], latency=0.0, cached=True)
        if self.mode == "replay":
            raise ReplayMiss(f"no cached response for request {key[:12]} (model {self.model})")
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            body["tools"] = tools
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        t0 = time.time()
        for attempt in range(5):
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            r.raise_for_status()
            break
        else:
            r.raise_for_status()
        data = r.json()
        latency = time.time() - t0
        if self.mode == "record":
            with self._lock:
                self._cache[key] = data
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self._cache))
        return self._parse(data, latency=latency, cached=False)

    @staticmethod
    def _parse(data: dict, latency: float, cached: bool) -> ChatResponse:
        msg = data["choices"][0]["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            args = tc["function"].get("arguments") or "{}"
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                args = {"_raw": args}
            calls.append({"id": tc.get("id", ""), "name": tc["function"]["name"], "arguments": args})
        usage = data.get("usage") or {}
        return ChatResponse(
            content=msg.get("content"), tool_calls=calls,
            input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0),
            latency_s=latency, cached=cached, raw=data,
        )
