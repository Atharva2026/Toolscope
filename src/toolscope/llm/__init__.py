"""Model backends.

A backend does two things:

* ``select`` — given a system prompt, a user query and a list of tools in OpenAI function format,
  return which tool (if any) the model called and with what arguments. One call, no execution.
* ``complete`` — plain text completion, used by the fixer and the task generator.

Model specs look like ``provider:model``:

    groq:llama-3.1-8b-instant      (GROQ_API_KEY)
    groq:llama-3.3-70b-versatile
    ollama:llama3.1:8b             (native API; OLLAMA_HOST, TOOLSCOPE_OLLAMA_NUM_CTX=16384)
    openai:gpt-4o-mini             (OPENAI_API_KEY, optional OPENAI_BASE_URL)
    gemini:gemini-2.5-flash        (GEMINI_API_KEY; Google's OpenAI-compatible endpoint)
    mock:lexical                   (offline, deterministic, simulated — for CI and tests)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Selection:
    tool: str | None  # the function name the model called, or None for "answered without a tool"
    arguments: dict[str, Any] | None = None
    raw_arguments: str | None = None
    prompt_tokens: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    spec: str

    def select(self, system: str, query: str, tools: list[dict[str, Any]], *, seed: int,
               temperature: float) -> Selection: ...

    def complete(self, prompt: str, *, seed: int = 0, temperature: float = 0.0,
                 max_tokens: int = 800) -> str: ...


def get_backend(spec: str) -> Backend:
    provider, _, model = spec.partition(":")
    if not model:
        raise ValueError(f"model spec must look like provider:model, got {spec!r}")
    if provider == "mock":
        from .mock import MockBackend

        return MockBackend(spec)
    if provider == "ollama":
        from .ollama import OllamaBackend

        return OllamaBackend(spec, model)
    from .openai_compat import OpenAICompatBackend

    return OpenAICompatBackend.from_spec(spec)
