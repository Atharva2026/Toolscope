"""Stage 5 — Diff: compare a baseline run with a candidate run, per tool, with a significance test.

This is the CI gate. A tool *regresses* only when all of these hold:

* at least ``min_tasks`` paired tasks target it;
* its accuracy dropped by at least ``min_drop`` (practical significance);
* the exact McNemar test on the paired task outcomes is significant after correcting for the
  number of tools tested (statistical significance).

A task's binary outcome is "majority of its k samples correct" (``outcome="majority"``) or
"all k correct" (``outcome="all"``, i.e. pass^k).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .collide import CollideResult
from .config import GateSpec
from .models import EvalRun, Sample
from .stats import adjust_pvalues, bootstrap_ci, mcnemar_exact, pass_hat_k


@dataclass
class ToolDiff:
    tool: str
    n_tasks: int
    base_acc: float
    new_acc: float
    delta: float
    ci_low: float
    ci_high: float
    losses: int
    gains: int
    p_value: float
    p_adj: float = 1.0
    base_pass_k: float = float("nan")
    new_pass_k: float = float("nan")
    confusions: list[tuple[str, int]] = field(default_factory=list)  # what was picked instead (new run)
    flagged_pairs: list[str] = field(default_factory=list)  # confusions collide had flagged at risk
    status: str = "ok"  # ok | regressed | improved | underpowered

    @property
    def top_confusion(self) -> str | None:
        return self.confusions[0][0] if self.confusions else None


@dataclass
class DiffReport:
    base_model: str
    new_model: str
    base_catalog: str
    new_catalog: str
    added: list[str]
    removed: list[str]
    k: int
    gate: dict[str, Any]
    overall: dict[str, Any]
    tools: list[ToolDiff]
    position: dict[str, Any]
    tokens: dict[str, int]

    @property
    def regressions(self) -> list[ToolDiff]:
        return [t for t in self.tools if t.status == "regressed"]

    @property
    def improvements(self) -> list[ToolDiff]:
        return [t for t in self.tools if t.status == "improved"]

    @property
    def passed(self) -> bool:
        """No regression AND enough data to have looked. A run where most model calls failed must not
        pass just because there was nothing left to compare."""
        return not self.regressions and not self.incomplete_reason

    @property
    def incomplete_reason(self) -> str | None:
        o = self.overall
        if o["n_tasks"] == 0:
            return "no paired tasks — every model call failed or the runs share no tasks"
        if o.get("failed_fraction", 0.0) > 0.05:
            return (f"{o['failed_fraction']:.0%} of model calls failed (quota or network); "
                    "re-run the eval to resume from cache before trusting the gate")
        return None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["passed"] = self.passed
        d["incomplete_reason"] = self.incomplete_reason
        return d


def _task_rates(run: EvalRun) -> dict[str, tuple[float, int, int]]:
    """task id -> (accuracy over samples, n correct, n samples).

    Samples whose model call failed (network, quota) are not answers, so they are left out rather
    than counted as wrong; a task with no successful samples is dropped from the comparison.
    """
    out = {}
    for tid, ss in run.samples_by_task().items():
        ss = [s for s in ss if not (s.error and s.error.startswith("backend:"))]
        if not ss:
            continue
        c = sum(s.correct for s in ss)
        out[tid] = (c / len(ss), c, len(ss))
    return out


def _failed_fraction(*runs: EvalRun) -> float:
    total = sum(len(r.samples) for r in runs)
    failed = sum(1 for r in runs for s in r.samples if s.error and s.error.startswith("backend:"))
    return failed / total if total else 1.0


def _outcome(rate: float, n_correct: int, n: int, mode: str) -> bool:
    return n_correct == n if mode == "all" else rate >= 0.5


def position_sensitivity(run: EvalRun, buckets: int = 3) -> dict[str, Any]:
    """Accuracy by where the target tool sat in the shuffled list (first / middle / last third)."""
    acc: dict[int, list[bool]] = defaultdict(list)
    for s in run.samples:
        if s.target_position is None or not s.n_tools:
            continue
        b = min(buckets - 1, s.target_position * buckets // s.n_tools)
        acc[b].append(s.correct)
    by = {f"third_{b + 1}": (round(float(np.mean(v)), 4) if v else None) for b, v in sorted(acc.items())}
    vals = [v for v in by.values() if v is not None]
    # Disagreement: share of tasks whose k samples (same query, different order) did not all agree.
    disagree = [len({s.chosen for s in ss}) > 1 for ss in run.samples_by_task().values() if len(ss) > 1]
    return {"accuracy_by_position": by, "spread": round(max(vals) - min(vals), 4) if vals else 0.0,
            "order_disagreement": round(float(np.mean(disagree)), 4) if disagree else 0.0}


def diff_runs(base: EvalRun, new: EvalRun, gate: GateSpec | None = None, collisions: CollideResult | None = None,
              outcome: str = "majority", seed: int = 0) -> DiffReport:
    gate = gate or GateSpec()
    br, nr = _task_rates(base), _task_rates(new)
    tasks = {t.id: t for t in new.tasks}
    common = sorted(set(br) & set(nr) & set(tasks))
    at_risk = {frozenset((p.a, p.b)) for p in collisions.at_risk} if collisions else set()
    new_by_task: dict[str, list[Sample]] = new.samples_by_task()

    groups: dict[str, list[str]] = defaultdict(list)
    for tid in common:
        groups[tasks[tid].primary].append(tid)

    diffs: list[ToolDiff] = []
    for tool, tids in sorted(groups.items()):
        b = [br[t] for t in tids]
        n = [nr[t] for t in tids]
        bo = [_outcome(*x, outcome) for x in b]
        no = [_outcome(*x, outcome) for x in n]
        losses = sum(x and not y for x, y in zip(bo, no, strict=True))
        gains = sum(y and not x for x, y in zip(bo, no, strict=True))
        per_task = [y[0] - x[0] for x, y in zip(b, n, strict=True)]
        lo, hi = bootstrap_ci(per_task, seed=seed)
        wrong = Counter(s.chosen for t in tids for s in new_by_task[t] if not s.correct_tool)
        conf = wrong.most_common(3)
        flagged = [c for c, _ in conf if frozenset((tool, c)) in at_risk]
        diffs.append(ToolDiff(
            tool=tool, n_tasks=len(tids), base_acc=round(float(np.mean([x[0] for x in b])), 4),
            new_acc=round(float(np.mean([x[0] for x in n])), 4), delta=round(float(np.mean(per_task)), 4),
            ci_low=round(lo, 4), ci_high=round(hi, 4), losses=losses, gains=gains,
            p_value=mcnemar_exact(losses, gains),
            base_pass_k=round(pass_hat_k([x[1] for x in b], base.k, base.k), 4) if all(x[2] == base.k for x in b) else float("nan"),
            new_pass_k=round(pass_hat_k([x[1] for x in n], new.k, new.k), 4) if all(x[2] == new.k for x in n) else float("nan"),
            confusions=conf, flagged_pairs=flagged,
        ))

    # The correction family is the tools that are actually tested: an underpowered tool can never
    # reach significance, so counting it would only make the gate blinder for everyone else.
    tested = [d for d in diffs if d.n_tasks >= gate.min_tasks]
    for d, p in zip(tested, adjust_pvalues([d.p_value for d in tested], gate.correction), strict=True):
        d.p_adj = round(p, 6)
    for d in diffs:
        if d.n_tasks < gate.min_tasks:
            d.status = "underpowered"
        elif d.p_adj < gate.alpha and d.delta <= -gate.min_drop:
            d.status = "regressed"
        elif d.p_adj < gate.alpha and d.delta >= gate.min_drop:
            d.status = "improved"
    order = {"regressed": 0, "improved": 1, "ok": 2, "underpowered": 3}
    diffs.sort(key=lambda d: (order[d.status], d.delta))

    per_task_all = [nr[t][0] - br[t][0] for t in common]
    bo_all = [_outcome(*br[t], outcome) for t in common]
    no_all = [_outcome(*nr[t], outcome) for t in common]
    l_all = sum(x and not y for x, y in zip(bo_all, no_all, strict=True))
    g_all = sum(y and not x for x, y in zip(bo_all, no_all, strict=True))
    lo, hi = bootstrap_ci(per_task_all, seed=seed)
    overall = {
        "n_tasks": len(common),
        "base_acc": round(float(np.mean([br[t][0] for t in common])), 4) if common else 0.0,
        "new_acc": round(float(np.mean([nr[t][0] for t in common])), 4) if common else 0.0,
        "delta": round(float(np.mean(per_task_all)), 4) if common else 0.0,
        "ci": [round(lo, 4), round(hi, 4)],
        "losses": l_all, "gains": g_all, "p_value": mcnemar_exact(l_all, g_all),
        "new_only_tasks": len(set(nr) - set(br)),
        "failed_fraction": round(_failed_fraction(base, new), 4),
    }
    base_ids, new_ids = set(base.catalog_tools), set(new.catalog_tools)
    return DiffReport(
        base_model=base.model, new_model=new.model, base_catalog=base.catalog_hash, new_catalog=new.catalog_hash,
        added=sorted(new_ids - base_ids), removed=sorted(base_ids - new_ids), k=new.k,
        gate={**gate.model_dump(), "outcome": outcome}, overall=overall, tools=diffs,
        position=position_sensitivity(new),
        tokens={"base_description_tokens": base.description_tokens, "new_description_tokens": new.description_tokens},
    )
