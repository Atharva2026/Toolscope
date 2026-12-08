"""Stage 4 — Eval: run the task suite against a model with the full catalog.

For every eligible task we draw k samples. Each sample shuffles the tool order with its own seed
(position bias is real, so the order must not be a hidden constant), asks the model once, and
scores the answer: right tool (anything in the accept-set) AND arguments that validate against
the tool's JSON schema. Results are cached per (catalog, task, model, sample seed).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import jsonschema

from .cache import Cache, cache_key
from .llm import Backend
from .models import NONE_TOOL, Catalog, EvalRun, Sample, Task, Tool, sha256
from .text import approx_tokens

PROMPT_VERSION = "v2"  # v2: tool order is matched across catalogs (see shuffled_tools)
SYSTEM_PROMPT = (
    "You are an assistant connected to the tools listed. Read the user's request and, if one of the "
    "tools is the right way to fulfil it, call exactly one tool with complete arguments. If no tool "
    "is needed or none fits, reply directly without calling a tool."
)


def display_names(catalog: Catalog, strategy: str = "full") -> dict[str, str]:
    """Map tool id -> the function name shown to the model.

    ``full``: raw names, prefixed with the server only when two servers export the same name.
    ``namespaced``: always ``server__name`` (a selection strategy worth comparing).
    """
    counts: dict[str, int] = {}
    for t in catalog.tools:
        counts[t.name] = counts.get(t.name, 0) + 1
    out = {}
    for t in catalog.tools:
        if strategy == "namespaced" or counts[t.name] > 1:
            out[t.id] = f"{t.server}__{t.name}"[:64]
        else:
            out[t.id] = t.name[:64]
    return out


def to_openai_tool(tool: Tool, name: str) -> dict[str, Any]:
    params = tool.input_schema if tool.input_schema.get("type") == "object" else {"type": "object", "properties": {}}
    return {"type": "function", "function": {"name": name, "description": tool.description, "parameters": params}}


def sample_seed(seed: int, task_id: str, s: int) -> int:
    return int(sha256(f"{seed}|{task_id}|{s}")[:8], 16)


def shuffled_tools(tools: list[Tool], sseed: int) -> list[Tool]:
    """Random order in which each tool's rank depends only on (sample seed, tool id).

    Shuffling the list itself would reorder *every* tool whenever the catalog changes size, mixing
    order noise into the before/after comparison. Here the tools shared by two catalogs keep exactly
    the same relative order, and added tools are inserted at random positions.
    """
    return sorted(tools, key=lambda t: sha256(f"{sseed}|{t.id}"))


def _norm(v: Any) -> str:
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, int | float):
        return str(int(v)) if float(v).is_integer() else str(v)
    s = str(v).strip().lower()
    s = s[2:] if s.startswith("./") else s
    return s.rstrip("/") or s


def args_match(expected: dict[str, Any], actual: dict[str, Any] | None) -> bool:
    if not expected:
        return True
    if not isinstance(actual, dict):
        return False
    return all(k in actual and _norm(actual[k]) == _norm(v) for k, v in expected.items())


def score(task: Task, chosen: str, arguments: dict[str, Any] | None, tool: Tool | None) -> dict[str, Any]:
    correct_tool = chosen in task.accept
    if chosen == NONE_TOOL or tool is None:
        valid = chosen == NONE_TOOL
        error = None
    else:
        error = None
        if not isinstance(arguments, dict):
            valid, error = False, "arguments are not a JSON object"
        else:
            try:
                jsonschema.validate(arguments, tool.input_schema)
                valid = True
            except jsonschema.ValidationError as e:
                valid, error = False, f"schema: {e.message[:160]}"
            except jsonschema.SchemaError:
                valid = True  # the server's schema is broken; don't blame the model
    match = args_match(task.args, arguments) if correct_tool and chosen != NONE_TOOL else True
    return {"correct_tool": correct_tool, "args_valid": valid, "args_match": match,
            "correct": correct_tool and valid, "error": error}


def run_eval(
    catalog: Catalog,
    tasks: list[Task],
    backend: Backend,
    *,
    k: int = 5,
    seed: int = 0,
    cache: Cache | None = None,
    strategy: str = "full",
    temperature: float = 0.0,
    workers: int = 4,
    reuse: dict[str, list[Sample]] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> EvalRun:
    cache = cache or Cache(None)
    ids = catalog.ids()
    eligible = [t for t in tasks if t.eligible(ids)]
    names = display_names(catalog, strategy)
    by_display = {v: k_ for k_, v in names.items()}
    by_id = catalog.by_id()
    ordered = sorted(catalog.tools, key=lambda t: t.id)
    reuse = reuse or {}
    quota_hit = threading.Event()

    jobs: list[tuple[Task, int]] = [(t, s) for t in eligible for s in range(k) if t.id not in reuse]
    samples: list[Sample] = [s.model_copy(update={"cached": True}) for t in eligible for s in reuse.get(t.id, [])]

    def one(task: Task, s: int) -> Sample:
        sseed = sample_seed(seed, task.id, s)
        order = shuffled_tools(ordered, sseed)
        primary = next((a for a in task.accept if a in ids), None)
        target_pos = next((i for i, t in enumerate(order) if t.id == primary), None)
        key = cache_key(catalog=catalog.hash, task=task.hash, model=backend.spec, seed=sseed,
                        prompt=PROMPT_VERSION, strategy=strategy, temperature=temperature)
        hit = cache.get(key)
        if hit is not None:
            return Sample.model_validate({**hit, "task_id": task.id, "sample": s, "cached": True})
        tools = [to_openai_tool(t, names[t.id]) for t in order]
        t0 = time.perf_counter()
        err = None
        if quota_hit.is_set():
            sel, err = None, "backend: skipped (daily quota reached earlier in this run)"
        else:
            try:
                sel = backend.select(SYSTEM_PROMPT, task.query, tools, seed=sseed, temperature=temperature)
            except Exception as e:  # noqa: BLE001 — a failed call is recorded, not fatal
                sel, err = None, f"backend: {e}"[:300]
                if type(e).__name__ == "DailyLimitError":
                    quota_hit.set()
        latency = (time.perf_counter() - t0) * 1000
        if sel is None:
            chosen, arguments, ptoks = "error", None, None
        elif sel.tool is None:
            chosen, arguments, ptoks = NONE_TOOL, None, sel.prompt_tokens
        else:
            chosen = by_display.get(sel.tool, f"invalid:{sel.tool}")
            arguments, ptoks = sel.arguments, sel.prompt_tokens
            err = sel.extra.get("error")
        sc = score(task, chosen, arguments, by_id.get(chosen))
        sample = Sample(task_id=task.id, sample=s, seed=sseed, chosen=chosen, arguments=arguments,
                        target_position=target_pos, n_tools=len(order), prompt_tokens=ptoks,
                        latency_ms=round(latency, 1), **{**sc, "error": err or sc["error"]})
        if err is None or not err.startswith("backend:"):
            cache.put(key, backend.spec, sample.model_dump(exclude={"task_id", "sample", "cached"}))
        return sample

    done = 0
    total = len(jobs)
    if workers <= 1:
        for t, s in jobs:
            samples.append(one(t, s))
            done += 1
            if on_progress:
                on_progress(done, total)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(one, t, s) for t, s in jobs]
            for f in as_completed(futs):
                samples.append(f.result())
                done += 1
                if on_progress:
                    on_progress(done, total)

    samples.sort(key=lambda x: (x.task_id, x.sample))
    return EvalRun(
        model=backend.spec, catalog_hash=catalog.hash, catalog_tools=sorted(ids), k=k, seed=seed,
        prompt_version=PROMPT_VERSION, tasks=eligible, samples=samples,
        description_tokens=sum(approx_tokens(t.description) for t in catalog.tools),
        meta={"strategy": strategy, "temperature": temperature, "cache": cache.stats(),
              "reused_tasks": sorted(reuse)},
    )


def affected_tasks(changed: set[str], neighbours: dict[str, set[str]], tasks: list[Task], any_added: bool) -> set[str]:
    """Tasks whose result could plausibly change when ``changed`` tools change (incremental mode).

    A task is affected if its accept-set touches a changed tool or a near-duplicate neighbour of
    one, or if it is a "no tool" task and tools were added. This is an approximation: unaffected
    tasks reuse their previous samples. The exact (default) mode re-runs everything.
    """
    reach = set(changed)
    for c in changed:
        reach |= neighbours.get(c, set())
    out = set()
    for t in tasks:
        if any(a in reach for a in t.accept) or (any_added and NONE_TOOL in t.accept):
            out.add(t.id)
    return out
