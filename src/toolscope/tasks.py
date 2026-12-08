"""Task suite: loading, validation, human review, and LLM-assisted generation."""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from .models import NONE_TOOL, Catalog, Task, Tool

REVIEWS_FILE = "reviews.yaml"


def _task_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files += sorted(f for f in p.rglob("*.y*ml") if f.name != REVIEWS_FILE)
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files


def load_reviews(paths: list[Path]) -> dict[str, dict[str, Any]]:
    """Human checks live beside the tasks, keyed by id and pinned to the task hash, so editing a
    task's query or accept-set automatically un-checks it."""
    out: dict[str, dict[str, Any]] = {}
    for p in paths:
        f = (p if p.is_dir() else p.parent) / REVIEWS_FILE
        if f.exists():
            out.update((yaml.safe_load(f.read_text()) or {}).get("reviews", {}))
    return out


def load_tasks(paths: list[str | Path]) -> list[Task]:
    ps = [Path(p) for p in paths]
    tasks: list[Task] = []
    for f in _task_files(ps):
        data = yaml.safe_load(f.read_text()) or {}
        for raw in data.get("tasks", []):
            tasks.append(Task.model_validate(raw))
    reviews = load_reviews(ps)
    for t in tasks:
        r = reviews.get(t.id)
        t.checked = bool(r and r.get("hash") == t.hash and r.get("verdict") == "ok")
    ids = Counter(t.id for t in tasks)
    dup = [i for i, c in ids.items() if c > 1]
    if dup:
        raise ValueError(f"duplicate task ids: {dup}")
    return tasks


def validate_tasks(tasks: list[Task], catalog: Catalog) -> dict[str, Any]:
    """Check accept-sets reference real tools and summarise coverage per tool."""
    ids = catalog.ids()
    servers = set(catalog.servers())
    refs = {a for t in tasks for a in t.accept if a != NONE_TOOL and a not in ids}
    # A tool missing from a server that IS in the catalog is a typo; a server that isn't connected
    # just means those tasks are not scored on this catalog.
    unknown = sorted(a for a in refs if a.split("/", 1)[0] in servers)
    other_servers = sorted({a.split("/", 1)[0] for a in refs} - servers)
    per_tool: dict[str, int] = defaultdict(int)
    for t in tasks:
        if t.eligible(ids):
            per_tool[t.primary] += 1
    uncovered = sorted(i for i in ids if per_tool.get(i, 0) == 0)
    eligible = [t for t in tasks if t.eligible(ids)]
    return {
        "n_tasks": len(tasks),
        "n_eligible": len(eligible),
        "unknown_tools": unknown,
        "unanswerable": unanswerable(tasks, catalog),
        "other_servers": other_servers,
        "uncovered_tools": uncovered,
        "per_tool": dict(sorted(per_tool.items(), key=lambda kv: -kv[1])),
        "checked_fraction": (sum(t.checked for t in tasks) / len(tasks)) if tasks else 0.0,
        "multi_accept": sum(len([a for a in t.accept if a != NONE_TOOL]) > 1 for t in tasks),
        "kinds": dict(Counter(t.kind for t in tasks)),
    }


def review_sample(tasks: list[Task], fraction: float, seed: int) -> list[Task]:
    """A reproducible random sample of not-yet-checked tasks for hand review."""
    rng = random.Random(seed)
    target = max(1, round(len(tasks) * fraction)) - sum(t.checked for t in tasks)
    pool = [t for t in tasks if not t.checked]
    rng.shuffle(pool)
    return pool[: max(0, target)]


def save_review(dir_: Path, task: Task, verdict: str, note: str = "") -> None:
    f = dir_ / REVIEWS_FILE
    data = (yaml.safe_load(f.read_text()) or {}) if f.exists() else {}
    data.setdefault("reviews", {})[task.id] = {"hash": task.hash, "verdict": verdict, **({"note": note} if note else {})}
    f.write_text(yaml.safe_dump(data, sort_keys=True, allow_unicode=True))


# Required parameters that identify something. A single-turn eval cannot look these up, so the request
# has to state them; otherwise "search for the id first" is a sensible move that would score as wrong.
_UUID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
_ID_PARAMS: dict[str, str] = {
    "owner": r"\b[\w.-]+/[\w.-]+|\bowned by \w+", "repo": r"\b[\w.-]+/[\w.-]+|\brepo\b",
    "issue_number": r"\d+", "pull_number": r"\d+", "branch": r"\bbranch\b|\bon main\b|\boff main\b|\bfrom develop\b",
    "teamId": _UUID, "id": _UUID, "issueId": _UUID, "block_id": _UUID, "page_id": _UUID, "database_id": _UUID,
    "channel_id": r"\bC[0-9A-Z]{6,}\b", "user_id": r"\bU[0-9A-Z]{6,}\b", "thread_ts": r"\b\d{10}\.\d{6}\b",
    "timestamp": r"\b\d{10}\.\d{6}\b", "project_key": r"\b[A-Z]{2,}\b", "issue_key": r"\b[A-Z]{2,}-\d+\b",
    "path": r"[./~]", "source": r"[./~]", "destination": r"[./~]",
}


def unanswerable(tasks: list[Task], catalog: Catalog) -> dict[str, list[str]]:
    """Task id -> required identifiers of an accepted tool that the request never states."""
    by_id = catalog.by_id()
    out: dict[str, list[str]] = {}
    for t in tasks:
        for a in t.accept:
            if a not in by_id:
                continue
            for param in by_id[a].input_schema.get("required", []):
                pat = _ID_PARAMS.get(param)
                if pat and not re.search(pat, t.query):
                    out.setdefault(t.id, []).append(f"{a}:{param}")
        for value in t.args.values():
            bare = str(value).removeprefix("./")
            if bare not in t.query:
                out.setdefault(t.id, []).append(f"expected {value!r} is not in the request")
    return out


# -- generation ------------------------------------------------------------------------------------
GEN_PROMPT = """You write test queries for an AI agent that must choose tools.

Write {n} different, realistic requests a user might type where the correct tool is:
  {tool_id}: {description}
{contrast}
Rules:
- Do NOT copy wording from the description; write the way a busy engineer talks.
- Include concrete details (names, ids, repos, paths) the tool's parameters would need.
- Vary length and phrasing; at least one should be indirect.
Return only a JSON list of strings."""

CONTRAST = """It is easily confused with:
  {other_id}: {other_desc}
Make every query clearly need {tool_id}, NOT {other_id}, the way a real user would signal it."""


def _parse_json_list(text: str) -> list[str]:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [str(x).strip() for x in data if str(x).strip()]


def generate_tasks(backend, tool: Tool, n: int, seed: int, contrast_with: Tool | None = None) -> list[Task]:
    """Generate candidate tasks with a model (ideally a *different* model from the one under test,
    to limit contamination). Output is marked ``source: generated`` and unchecked."""
    contrast = ""
    if contrast_with is not None:
        contrast = CONTRAST.format(other_id=contrast_with.id, other_desc=contrast_with.description, tool_id=tool.id)
    prompt = GEN_PROMPT.format(n=n, tool_id=tool.id, description=tool.description, contrast=contrast)
    queries = _parse_json_list(backend.complete(prompt, seed=seed, temperature=0.8))
    kind = "contrastive" if contrast_with else "generated"
    slug = re.sub(r"[^a-z0-9]+", "-", tool.id.lower()).strip("-")
    return [Task(id=f"gen-{slug}-{seed}-{i:02d}", query=q, accept=[tool.id], kind=kind, source=f"generated:{backend.spec}")
            for i, q in enumerate(queries[:n])]


def dump_tasks(tasks: list[Task], path: Path) -> None:
    rows = [t.model_dump(exclude={"checked"}, exclude_defaults=True) | {"id": t.id, "query": t.query, "accept": t.accept}
            for t in tasks]
    path.write_text(yaml.safe_dump({"tasks": rows}, sort_keys=False, allow_unicode=True, width=120))
