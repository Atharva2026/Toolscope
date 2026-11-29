"""Stage 6 — Fix: rewrite regressed descriptions and accept a rewrite only if it verifiably helps.

For each regressed tool T:

1. Split the tasks that could be affected (T's tasks + its neighbours' tasks) into a *dev* and a
   *holdout* half, deterministically by task id.
2. Ask a rewriter model for candidate descriptions. The rewriter sees descriptions and schemas
   only — never the task queries — so it cannot copy test wording into the description.
3. Pick the best candidate on the dev half.
4. Accept it only if, on the untouched holdout half:
   * T's accuracy rises versus the unfixed catalog, and
   * no neighbouring tool drops by more than ``min_drop`` (a fix must not just move the confusion), and
   * the description stays within the token budget (fuller descriptions cost tokens on every call).

Accepted rewrites are written as description overrides (``toolscope.overrides.yaml``), which an
MCP client can apply without waiting for the upstream server to change.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .cache import Cache
from .collide import CollideResult
from .diff import DiffReport
from .evaluate import run_eval
from .llm import Backend
from .llm.mock import MockBackend
from .models import Catalog, EvalRun, Task, Tool, sha256
from .text import approx_tokens

REWRITE_PROMPT = """You maintain descriptions for tools that an AI agent chooses between. The agent only sees
each tool's name, description and parameters, and it has been picking the wrong tool.

Tool to rewrite: {tool_id}
Current description: {description}
Parameters (JSON schema): {schema}

It is being confused with these tools from the same catalog:
{neighbours}

Write a better description for {tool_id} that:
- starts with what it does and which system it acts on (name the product/service);
- says when to use it, and briefly when to use one of the confusable tools instead;
- mentions the key required parameters and what the tool returns;
- is at most {max_words} words. Plain text, no markdown.

Return only JSON: {{"description": "..."}}"""


@dataclass
class Attempt:
    description: str
    tokens: int
    dev_acc: float
    within_budget: bool


@dataclass
class ToolFix:
    tool: str
    original: str
    neighbours: list[str]
    attempts: list[Attempt] = field(default_factory=list)
    chosen: str | None = None
    accepted: bool = False
    reason: str = ""
    holdout_before: float = float("nan")
    holdout_after: float = float("nan")
    neighbour_deltas: dict[str, float] = field(default_factory=dict)
    token_delta: int = 0
    n_holdout_tasks: int = 0


@dataclass
class FixReport:
    fixes: list[ToolFix]
    overrides: dict[str, str]
    token_overhead: int
    rewriter: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_dev_holdout(task_ids: list[str], seed: int = 0) -> tuple[set[str], set[str]]:
    """Deterministic ~50/50 split by hashed task id (stable when tasks are added)."""
    dev, hold = set(), set()
    for t in task_ids:
        (dev if int(sha256(f"{seed}:{t}")[:8], 16) % 2 == 0 else hold).add(t)
    return dev, hold


def _parse_description(text: str) -> str | None:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0)).get("description")
            if isinstance(d, str) and d.strip():
                return " ".join(d.split())
        except json.JSONDecodeError:
            pass
    text = text.strip().strip('"')
    return " ".join(text.split()) or None


def heuristic_rewrite(tool: Tool, neighbours: list[Tool], attempt: int) -> str:
    """Offline rewriter used with the mock backend: name the system, the required parameters and
    the return value, without mentioning the neighbours' vocabulary."""
    system = tool.server.capitalize()
    required = tool.input_schema.get("required", []) or []
    base = tool.description.rstrip(". ")
    parts = [f"{base} ({system})."]
    if required:
        parts.append(f"Use this for {system} only; requires {', '.join(required)}.")
    if attempt >= 1:
        parts.append(f"Returns the {system} result.")
    return " ".join(parts)


def _acc(run: EvalRun, task_ids: set[str]) -> dict[str, float]:
    by = run.samples_by_task()
    return {t: float(np.mean([s.correct for s in by[t]])) for t in task_ids if t in by}


def _tool_acc(run: EvalRun, tasks: dict[str, Task], tool: str, ids: set[str]) -> float:
    acc = _acc(run, {t for t in ids if tasks[t].primary == tool})
    return float(np.mean(list(acc.values()))) if acc else float("nan")


def fix_regressions(
    diff: DiffReport,
    catalog: Catalog,
    tasks: list[Task],
    backend: Backend,
    rewriter: Backend,
    *,
    collisions: CollideResult | None = None,
    overrides: dict[str, str] | None = None,
    k: int = 5,
    seed: int = 0,
    cache: Cache | None = None,
    attempts: int = 3,
    max_words: int = 70,
    max_token_growth: float = 3.0,
    min_drop: float = 0.10,
    workers: int = 4,
    tools: list[str] | None = None,
) -> FixReport:
    overrides = dict(overrides or {})
    by_id = catalog.by_id()
    task_by_id = {t.id: t for t in tasks}
    neighbour_map = collisions.neighbours(top=2) if collisions else {}
    targets = tools or [d.tool for d in diff.regressions]
    fixes: list[ToolFix] = []

    for tool_id in targets:
        tdiff = next((d for d in diff.tools if d.tool == tool_id), None)
        tool = by_id.get(tool_id)
        if tool is None:
            continue
        neigh = list(dict.fromkeys(
            [c for c, _ in (tdiff.confusions if tdiff else []) if c in by_id] + sorted(neighbour_map.get(tool_id, set()))
        ))[:4]
        relevant = [t for t in tasks if t.eligible(catalog.ids()) and (t.primary == tool_id or t.primary in neigh)]
        dev, hold = split_dev_holdout([t.id for t in relevant], seed)
        fx = ToolFix(tool=tool_id, original=tool.description, neighbours=neigh)
        current = catalog.with_overrides(overrides)

        dev_tasks = [task_by_id[t] for t in dev]
        before_dev = run_eval(current, dev_tasks, backend, k=k, seed=seed, cache=cache, workers=workers)
        base_dev = _tool_acc(before_dev, task_by_id, tool_id, dev)
        budget = max(approx_tokens(tool.description) * max_token_growth, approx_tokens(tool.description) + 60)

        for a in range(attempts):
            if isinstance(rewriter, MockBackend):
                cand = heuristic_rewrite(tool, [by_id[n] for n in neigh], a)
            else:
                prompt = REWRITE_PROMPT.format(
                    tool_id=tool_id, description=tool.description, schema=json.dumps(tool.input_schema)[:1500],
                    neighbours="\n".join(f"- {n}: {by_id[n].description}" for n in neigh) or "- (none recorded)",
                    max_words=max_words)
                cand = _parse_description(rewriter.complete(prompt, seed=seed + a, temperature=0.7 if a else 0.2)) or ""
            if not cand or any(c.description == cand for c in fx.attempts):
                continue
            trial = current.with_overrides({tool_id: cand})
            run = run_eval(trial, dev_tasks, backend, k=k, seed=seed, cache=cache, workers=workers)
            toks = approx_tokens(cand)
            fx.attempts.append(Attempt(cand, toks, round(_tool_acc(run, task_by_id, tool_id, dev), 4), toks <= budget))

        ok = [c for c in fx.attempts if c.within_budget]
        if not ok:
            fx.reason = "no candidate within the token budget"
            fixes.append(fx)
            continue
        best = max(ok, key=lambda c: (c.dev_acc, -c.tokens))
        fx.chosen = best.description
        fx.token_delta = best.tokens - approx_tokens(tool.description)
        if not (best.dev_acc > base_dev or np.isnan(base_dev)):
            fx.reason = f"best candidate did not beat the original on dev ({best.dev_acc:.2f} vs {base_dev:.2f})"
            fixes.append(fx)
            continue

        hold_tasks = [task_by_id[t] for t in hold]
        before = run_eval(current, hold_tasks, backend, k=k, seed=seed + 1, cache=cache, workers=workers)
        after = run_eval(current.with_overrides({tool_id: best.description}), hold_tasks, backend, k=k,
                         seed=seed + 1, cache=cache, workers=workers)
        fx.n_holdout_tasks = sum(task_by_id[t].primary == tool_id for t in hold)
        fx.holdout_before = round(_tool_acc(before, task_by_id, tool_id, hold), 4)
        fx.holdout_after = round(_tool_acc(after, task_by_id, tool_id, hold), 4)
        for n in neigh:
            b, a2 = _tool_acc(before, task_by_id, n, hold), _tool_acc(after, task_by_id, n, hold)
            if not (np.isnan(b) or np.isnan(a2)):
                fx.neighbour_deltas[n] = round(a2 - b, 4)
        worst = min(fx.neighbour_deltas.values(), default=0.0)
        rises = fx.holdout_after > fx.holdout_before if fx.n_holdout_tasks else best.dev_acc > base_dev
        if not rises:
            fx.reason = f"holdout accuracy did not rise ({fx.holdout_before:.2f} -> {fx.holdout_after:.2f})"
        elif worst <= -min_drop:
            fx.reason = f"a neighbouring tool regressed on holdout ({worst:+.2f})"
        else:
            fx.accepted = True
            fx.reason = "accepted: target improved on holdout, no neighbour regressed"
            overrides[tool_id] = best.description
        fixes.append(fx)

    overhead = sum(f.token_delta for f in fixes if f.accepted)
    return FixReport(fixes=fixes, overrides={f.tool: f.chosen for f in fixes if f.accepted and f.chosen},
                     token_overhead=overhead, rewriter=rewriter.spec)
