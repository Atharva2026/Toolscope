"""OpenAI-compatible chat-completions backend: Groq, Ollama (/v1) and OpenAI all speak it."""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from typing import Any

import httpx

from . import Selection

PROVIDERS: dict[str, dict[str, str]] = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "openai": {"base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "key_env": "GEMINI_API_KEY"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": ""},
}


class BackendError(RuntimeError):
    pass


class DailyLimitError(BackendError):
    pass


_DUR = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def _parse_duration(text: str) -> float:
    """'1m26.4s' -> 86.4, '39.015s' -> 39.015, '1ms' -> 0.001."""
    scale = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(v) * scale[u] for v, u in _DUR.findall(text))


class OpenAICompatBackend:
    def __init__(self, spec: str, base_url: str, model: str, api_key: str | None, timeout: float = 120.0,
                 max_retries: int = 10, send_seed: bool = True):
        self.spec = spec
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.send_seed = send_seed  # Gemini's OpenAI-compatible endpoint rejects `seed`
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(timeout=timeout, headers=headers)
        self._rl_lock = threading.Lock()
        self._remaining: int | None = None
        self._reset_at = 0.0
        self._last_cost = 0

    @classmethod
    def from_spec(cls, spec: str) -> OpenAICompatBackend:
        provider, _, model = spec.partition(":")
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}; use one of {sorted(PROVIDERS)} or mock")
        conf = PROVIDERS[provider]
        base_url = conf["base_url"]
        if provider == "ollama":
            host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
            if not host.startswith("http"):
                host = "http://" + host
            base_url = host.rstrip("/") + "/v1"
        if provider == "openai" and os.environ.get("OPENAI_BASE_URL"):
            base_url = os.environ["OPENAI_BASE_URL"]
        api_key = os.environ.get(conf["key_env"]) if conf["key_env"] else None
        if conf["key_env"] and not api_key:
            raise BackendError(f"{conf['key_env']} is not set (needed for {spec})")
        return cls(spec, base_url, model, api_key, send_seed=provider != "gemini")

    # -- rate limiting ---------------------------------------------------------------------------
    def _throttle(self) -> None:
        """Wait before sending if the provider's per-minute token budget can't fit another call.

        Uses the ``x-ratelimit-remaining-tokens`` / ``x-ratelimit-reset-tokens`` headers from the
        previous response (Groq and OpenAI both send them), so parallel workers slow down instead of
        bouncing off 429s.
        """
        with self._rl_lock:
            wait = 0.0
            now = time.monotonic()
            if self._remaining is not None and self._remaining < self._last_cost and now < self._reset_at:
                wait = self._reset_at - now + 0.25
                self._remaining = None  # let one request through after the wait
        if wait > 0:
            time.sleep(wait)

    def _record_limits(self, r: httpx.Response, cost: int | None) -> None:
        rem = r.headers.get("x-ratelimit-remaining-tokens")
        reset = r.headers.get("x-ratelimit-reset-tokens")
        with self._rl_lock:
            if cost:
                self._last_cost = max(self._last_cost, int(cost * 1.05))
            if rem is not None and rem.isdigit():
                self._remaining = int(rem)
            if reset:
                self._reset_at = time.monotonic() + _parse_duration(reset)

    # -- transport -----------------------------------------------------------------------------
    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        delay = 2.0
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                r = self._client.post(f"{self.base_url}/chat/completions", json=payload)
            except httpx.TransportError as e:  # connection reset, timeout…
                last = e
            else:
                usage = (r.json().get("usage") or {}) if r.status_code == 200 else {}
                self._record_limits(r, usage.get("total_tokens"))
                if r.status_code == 200:
                    return r.json()
                if r.status_code == 429 and any(s in r.text for s in ("per day", "(TPD)", "(RPD)", "PerDay")):
                    # Daily quota: retrying for hours helps nobody. Failed samples are not cached,
                    # so re-running the same command later resumes where this one stopped.
                    raise DailyLimitError(f"daily quota reached for {self.spec}: {r.text[:200]}")
                if r.status_code in (429, 500, 502, 503, 504):
                    retry_after = r.headers.get("retry-after")
                    wait = float(retry_after) if retry_after and retry_after.replace(".", "").isdigit() else delay
                    if m := re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', r.text):  # Gemini puts it in the body
                        wait = float(m.group(1))
                    last = BackendError(f"HTTP {r.status_code}: {r.text[:200]}")
                    if attempt < self.max_retries:
                        time.sleep(wait + random.random())
                        delay = min(delay * 2, 60)
                        continue
                # 400s for a bad tool call are part of the measurement, not a crash
                if r.status_code == 400 and "tool_use_failed" in r.text:
                    return {"_tool_error": r.text[:500]}
                raise BackendError(f"HTTP {r.status_code}: {r.text[:300]}")
            if attempt < self.max_retries:
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise BackendError(f"giving up after retries: {last}")

    # -- API -------------------------------------------------------------------------------------
    def select(self, system: str, query: str, tools: list[dict[str, Any]], *, seed: int,
               temperature: float) -> Selection:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": query}],
            "tools": tools,
            "tool_choice": "auto",
            "temperature": temperature,
            **({"seed": seed} if self.send_seed else {}),
            "max_tokens": 512,
        }
        data = self._post(payload)
        if "_tool_error" in data:
            # Groq rejects calls to tools that are not in the list ("tool_use_failed"); that is a
            # wrong selection, so record it as an invalid choice instead of failing the run.
            return Selection(tool="__invalid__", extra={"error": data["_tool_error"]})
        msg = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        calls = msg.get("tool_calls") or []
        if not calls:
            return Selection(tool=None, prompt_tokens=usage.get("prompt_tokens"))
        fn = calls[0]["function"]
        raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            args = None
        return Selection(tool=fn["name"], arguments=args, raw_arguments=raw if isinstance(raw, str) else None,
                         prompt_tokens=usage.get("prompt_tokens"), extra={"n_calls": len(calls)})

    def complete(self, prompt: str, *, seed: int = 0, temperature: float = 0.0, max_tokens: int = 800) -> str:
        data = self._post({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            **({"seed": seed} if self.send_seed else {}),
            "max_tokens": max_tokens,
        })
        return data["choices"][0]["message"].get("content") or ""
