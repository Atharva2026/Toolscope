"""Stage 2 — Lint: score each tool description against a six-part rubric.

Rubric (weights sum to 100), following the description "smells" catalogued by Hasan et al. 2026:

    purpose     25  says what the tool does, in more words than its name
    usage       20  says when to use it (or when not to / what to use instead)
    parameters  20  parameters are explained (in the schema or the text)
    returns     15  says what comes back
    limits      10  states constraints: scope, size limits, defaults, failure modes
    examples    10  gives an example input or use

The checks are deliberately simple, transparent regexes: the lint score is a cheap prior, and the
eval is what actually decides whether a description is good enough.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .models import Catalog, Tool
from .text import split_identifier, tokens

WEIGHTS = {"purpose": 25, "usage": 20, "parameters": 20, "returns": 15, "limits": 10, "examples": 10}

_USAGE = re.compile(r"\b(use (this|it|when|for|to)|useful (for|when)|when you (need|want)|instead of|do not use|"
                    r"don't use|prefer|perfect for|great for|essential for|use with)\b", re.I)
_RETURNS = re.compile(r"\b(returns?|returning|outputs?|responds? with|yields|result(s)? (include|contain))\b", re.I)
_LIMITS = re.compile(r"\b(only|max(imum)?|at most|limit(ed|s)?|cannot|must|requires?|required|fails?|errors?|"
                     r"default|paginat\w*|within|caution|overwrite)\b", re.I)
_EXAMPLES = re.compile(r"(e\.g\.|for example|for instance|such as|example|like '|like \")", re.I)

SMELL_TEXT = {
    "purpose": "purpose unclear — description barely restates the tool name",
    "usage": "no usage guidance — doesn't say when (not) to use it",
    "parameters": "parameters unexplained",
    "returns": "return value not described",
    "limits": "no limits/constraints stated",
    "examples": "no examples",
}


@dataclass
class LintResult:
    tool_id: str
    score: int
    parts: dict[str, float]
    smells: list[str] = field(default_factory=list)
    words: int = 0


def lint_tool(tool: Tool) -> LintResult:
    desc = tool.description or ""
    words = len(desc.split())
    name_toks = set(split_identifier(tool.name))
    novel = [t for t in tokens(desc) if t not in name_toks]
    props: dict = tool.input_schema.get("properties", {}) or {}

    parts: dict[str, float] = {}
    parts["purpose"] = 1.0 if (words >= 8 and len(set(novel)) >= 4) else (0.5 if words >= 5 and len(set(novel)) >= 2 else 0.0)
    parts["usage"] = 1.0 if _USAGE.search(desc) else 0.0
    if props:
        described = sum(1 for p in props.values() if isinstance(p, dict) and p.get("description"))
        mentioned = sum(1 for p in props if re.search(rf"\b{re.escape(p)}\b", desc))
        parts["parameters"] = round(min(1.0, max(described, mentioned) / len(props)), 2)
    else:
        parts["parameters"] = 1.0
    parts["returns"] = 1.0 if _RETURNS.search(desc) else 0.0
    parts["limits"] = 1.0 if _LIMITS.search(desc) else 0.0
    parts["examples"] = 1.0 if _EXAMPLES.search(desc) else 0.0

    total = round(sum(WEIGHTS[k] * v for k, v in parts.items()))
    smells = [SMELL_TEXT[k] for k, v in parts.items() if v < 0.5]
    if words > 120:
        smells.append("very long — costs tokens on every request")
    return LintResult(tool.id, total, parts, smells, words)


def lint_catalog(catalog: Catalog) -> list[LintResult]:
    return sorted((lint_tool(t) for t in catalog.tools), key=lambda r: (r.score, r.tool_id))


def summary(results: list[LintResult]) -> dict[str, float]:
    if not results:
        return {}
    n = len(results)
    return {
        "mean_score": round(sum(r.score for r in results) / n, 1),
        "with_any_smell": round(sum(bool(r.smells) for r in results) / n, 3),
        "purpose_unclear": round(sum(r.parts["purpose"] < 0.5 for r in results) / n, 3),
    }
