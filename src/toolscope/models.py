"""Core data models shared by every pipeline stage."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, Field

NONE_TOOL = "none"
"""Sentinel in an accept-set meaning "the right answer is to call no tool"."""


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Tool(BaseModel):
    """One tool as returned by an MCP server's tools/list, plus the server it came from."""

    server: str
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})

    @property
    def id(self) -> str:
        """Globally unique id: ``server/name``."""
        return f"{self.server}/{self.name}"

    @property
    def hash(self) -> str:
        return sha256(canonical_json({"name": self.name, "description": self.description,
                                      "inputSchema": self.input_schema}))[:16]


class Catalog(BaseModel):
    """Every tool an agent can see at once (all servers combined)."""

    tools: list[Tool]

    @property
    def hash(self) -> str:
        return sha256(canonical_json(sorted(t.id + ":" + t.hash for t in self.tools)))[:16]

    def by_id(self) -> dict[str, Tool]:
        return {t.id: t for t in self.tools}

    def ids(self) -> set[str]:
        return {t.id for t in self.tools}

    def servers(self) -> list[str]:
        return sorted({t.server for t in self.tools})

    def with_overrides(self, overrides: dict[str, str]) -> Catalog:
        """Return a copy with some descriptions replaced (``tool_id -> description``)."""
        return Catalog(tools=[
            t.model_copy(update={"description": overrides[t.id]}) if t.id in overrides else t
            for t in self.tools
        ])


class Task(BaseModel):
    """One single-turn selection task.

    ``accept`` is the accept-set: any tool id in it counts as correct. ``"none"`` in the
    accept-set means answering without a tool is correct.
    """

    id: str
    query: str
    accept: list[str]
    args: dict[str, Any] = Field(default_factory=dict)
    kind: str = "direct"  # direct | paraphrase | contrastive | none | generated
    source: str = "handwritten"
    checked: bool = False

    @property
    def primary(self) -> str:
        """The tool this task is mainly about (used to group results per tool)."""
        return self.accept[0]

    @property
    def hash(self) -> str:
        return sha256(canonical_json({"q": self.query, "a": sorted(self.accept), "args": self.args}))[:16]

    def eligible(self, catalog_ids: set[str]) -> bool:
        """A task is scored on a catalog only if at least one accepted answer exists in it."""
        return NONE_TOOL in self.accept or any(a in catalog_ids for a in self.accept)


class Sample(BaseModel):
    """One model call for one task."""

    task_id: str
    sample: int
    seed: int
    chosen: str  # tool id or "none" or "invalid:<name>"
    arguments: dict[str, Any] | None = None
    correct_tool: bool
    args_valid: bool
    args_match: bool = True
    correct: bool  # right tool AND valid arguments (AND expected args match, when given)
    target_position: int | None = None  # index of the primary tool in the shuffled list
    n_tools: int = 0
    prompt_tokens: int | None = None
    latency_ms: float | None = None
    cached: bool = False
    error: str | None = None


class EvalRun(BaseModel):
    """Everything produced by one ``toolscope eval`` invocation."""

    model: str
    catalog_hash: str
    catalog_tools: list[str]
    k: int
    seed: int
    prompt_version: str
    tasks: list[Task]
    samples: list[Sample]
    description_tokens: int = 0
    meta: dict[str, Any] = Field(default_factory=dict)

    def samples_by_task(self) -> dict[str, list[Sample]]:
        out: dict[str, list[Sample]] = {}
        for s in self.samples:
            out.setdefault(s.task_id, []).append(s)
        for v in out.values():
            v.sort(key=lambda s: s.sample)
        return out
