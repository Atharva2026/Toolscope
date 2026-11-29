"""Native Ollama backend (/api/chat).

Why not Ollama's OpenAI-compatible /v1 endpoint: it cannot set the context window, and Ollama's
default window can be smaller than a 60-tool catalog. A truncated prompt silently drops tools,
which would look exactly like "interference". This backend sets ``num_ctx`` explicitly (env
``TOOLSCOPE_OLLAMA_NUM_CTX``, default 16384) and marks any call whose prompt filled the window.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from . import Selection


class OllamaBackend:
    def __init__(self, spec: str, model: str, host: str | None = None, num_ctx: int | None = None,
                 timeout: float = 900.0):
        self.spec = spec
        self.model = model
        host = host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        self.host = (host if host.startswith("http") else "http://" + host).rstrip("/")
        self.num_ctx = num_ctx or int(os.environ.get("TOOLSCOPE_OLLAMA_NUM_CTX", "16384"))
        self._client = httpx.Client(timeout=timeout)

    def _chat(self, body: dict[str, Any]) -> dict[str, Any]:
        delay = 2.0
        for attempt in range(5):
            try:
                r = self._client.post(f"{self.host}/api/chat", json=body)
                if r.status_code == 200:
                    return r.json()
                err = RuntimeError(f"ollama HTTP {r.status_code}: {r.text[:300]}")
            except httpx.TransportError as e:
                err = e
            if attempt < 4:
                time.sleep(delay)
                delay *= 2
        raise RuntimeError(f"ollama: giving up: {err}")

    def select(self, system: str, query: str, tools: list[dict[str, Any]], *, seed: int,
               temperature: float) -> Selection:
        data = self._chat({
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": query}],
            "tools": tools,
            "options": {"temperature": temperature, "seed": seed, "num_ctx": self.num_ctx, "num_predict": 512},
        })
        ptoks = data.get("prompt_eval_count")
        extra: dict[str, Any] = {}
        if ptoks and ptoks >= self.num_ctx - 8:
            extra["error"] = f"prompt filled the context window ({ptoks}/{self.num_ctx}); tools may be truncated"
        calls = (data.get("message") or {}).get("tool_calls") or []
        if not calls:
            return Selection(tool=None, prompt_tokens=ptoks, extra=extra)
        fn = calls[0]["function"]
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = None
        return Selection(tool=fn["name"], arguments=args, prompt_tokens=ptoks, extra={**extra, "n_calls": len(calls)})

    def complete(self, prompt: str, *, seed: int = 0, temperature: float = 0.0, max_tokens: int = 800) -> str:
        data = self._chat({
            "model": self.model, "stream": False, "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": temperature, "seed": seed, "num_ctx": self.num_ctx, "num_predict": max_tokens},
        })
        return (data.get("message") or {}).get("content") or ""
