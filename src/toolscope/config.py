"""``toolscope.yaml`` configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator


class ServerSpec(BaseModel):
    """How to get one server's tools/list.

    Exactly one of ``command`` (stdio), ``url`` (streamable HTTP) or ``fixture`` (a saved
    tools/list JSON response, replayed without starting anything) must be set.
    """

    command: list[str] | None = None
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    fixture: str | None = None

    @model_validator(mode="after")
    def _one_source(self) -> ServerSpec:
        n = sum(x is not None for x in (self.command, self.url, self.fixture))
        if n != 1:
            raise ValueError("each server needs exactly one of: command, url, fixture")
        return self


class GateSpec(BaseModel):
    alpha: float = 0.05
    min_drop: float = 0.10
    correction: str = "bh"  # bh (false discovery rate) | holm (family-wise) | none
    min_tasks: int = 5


class Config(BaseModel):
    servers: dict[str, ServerSpec] = Field(default_factory=dict)
    tasks: list[str] = Field(default_factory=lambda: ["tasks"])
    lockfile: str = "toolscope.lock.json"
    overrides: str | None = "toolscope.overrides.yaml"
    models: list[str] = Field(default_factory=lambda: ["mock:lexical"])
    k: int = 5
    seed: int = 0
    collide_threshold: float | None = None  # None = embedder default
    embedder: str = "auto"  # auto | tfidf | sentence-transformers/<model>
    gate: GateSpec = Field(default_factory=GateSpec)
    cache: str = ".toolscope/cache.sqlite"

    base_dir: Path = Field(default=Path("."), exclude=True)

    def resolve(self, p: str | None) -> Path | None:
        if p is None:
            return None
        path = Path(p)
        return path if path.is_absolute() else (self.base_dir / path)


def load_config(path: str | Path) -> Config:
    path = Path(path)
    data: dict[str, Any] = yaml.safe_load(path.read_text()) or {}
    cfg = Config.model_validate(data)
    cfg.base_dir = path.parent.resolve()
    return cfg


def load_overrides(path: Path | None) -> dict[str, str]:
    """Description overrides: ``{tool_id: description}``. Clients can override what the model sees
    without waiting for an upstream server release, so fixes land here."""
    if path is None or not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    return {str(k): str(v) for k, v in (data.get("descriptions") or {}).items()}
