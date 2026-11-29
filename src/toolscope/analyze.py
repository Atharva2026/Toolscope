"""The written finding: does description similarity predict regression?

Two views:

* **pairs** (one run): for every ordered pair (target tool T, other tool U), x = cosine similarity of
  their descriptions, y = how often T's tasks were answered with U. Spearman rank correlation, and
  ROC AUC of similarity for "U steals at least 10% of T's samples".
* **diff** (baseline vs candidate): for every pre-existing tool, x = its maximum similarity to any
  added or changed tool, y = its accuracy drop. Spearman, and AUC for "dropped by >= min_drop".

If similarity predicts both, the cheap Collide stage is a useful early warning; if it does not, the
eval is doing work an embedding cannot.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .collide import CollideResult
from .diff import DiffReport
from .models import EvalRun
from .stats import auc, spearman


def pair_points(run: EvalRun, col: CollideResult) -> list[dict[str, Any]]:
    tasks = {t.id: t for t in run.tasks}
    picked: dict[str, Counter] = defaultdict(Counter)
    total: Counter = Counter()
    for s in run.samples:
        t = tasks[s.task_id]
        if t.primary not in col.ids:
            continue
        total[t.primary] += 1
        picked[t.primary][s.chosen] += 1
    pts = []
    for a in total:
        for b in col.ids:
            if a == b:
                continue
            pts.append({"target": a, "other": b, "similarity": round(col.similarity(a, b), 4),
                        "confusion": round(picked[a][b] / total[a], 4), "n": total[a]})
    return pts


def analyze(run: EvalRun, col: CollideResult, diff: DiffReport | None = None, min_drop: float = 0.10,
            confusion_threshold: float = 0.10) -> dict[str, Any]:
    pts = pair_points(run, col)
    xs = [p["similarity"] for p in pts]
    ys = [p["confusion"] for p in pts]
    rho, p = spearman(xs, ys)
    out: dict[str, Any] = {
        "model": run.model, "embedder": col.embedder,
        "pairs": {"n": len(pts), "spearman_rho": rho, "spearman_p": p,
                  "auc_confused": auc(xs, [y >= confusion_threshold for y in ys]),
                  "n_confused": sum(y >= confusion_threshold for y in ys),
                  "top": sorted(pts, key=lambda q: -q["confusion"])[:15],
                  "points": pts},
    }
    if diff is not None:
        changed = set(diff.added)
        rows = []
        for d in diff.tools:
            if d.tool not in col.ids or d.tool in changed or d.tool == "none" or not changed:
                continue
            sims = [(col.similarity(d.tool, c), c) for c in changed if c in col.ids]
            if not sims:
                continue
            s, c = max(sims)
            rows.append({"tool": d.tool, "max_similarity": round(s, 4), "nearest_new": c, "drop": round(-d.delta, 4),
                         "regressed": d.status == "regressed", "dropped": d.delta <= -min_drop})
        dx = [r["max_similarity"] for r in rows]
        dy = [r["drop"] for r in rows]
        r2, p2 = spearman(dx, dy)
        out["diff"] = {"n": len(rows), "spearman_rho": r2, "spearman_p": p2,
                       "auc_dropped": auc(dx, [r["dropped"] for r in rows]),
                       "n_dropped": sum(r["dropped"] for r in rows), "rows": sorted(rows, key=lambda r: -r["drop"])}
    return out


def finding_markdown(a: dict[str, Any]) -> str:
    def f(x: float) -> str:
        return "n/a" if x != x else f"{x:.3f}"  # NaN check

    pr = a["pairs"]
    lines = [
        f"# Finding: does description similarity predict confusion? ({a['model']}, {a['embedder']} embeddings)",
        "",
        f"**Pairs.** Across {pr['n']} ordered tool pairs, Spearman ρ between description similarity and the rate "
        f"at which one tool's tasks were answered with the other = **{f(pr['spearman_rho'])}** (p = {f(pr['spearman_p'])}). "
        f"Similarity separates pairs with ≥10% confusion ({pr['n_confused']} pairs) from the rest with ROC AUC "
        f"**{f(pr['auc_confused'])}** (0.5 = chance).",
    ]
    if "diff" in a:
        d = a["diff"]
        lines += ["",
                  f"**Regression.** For {d['n']} pre-existing tools, Spearman ρ between a tool's maximum similarity to "
                  f"any newly added tool and its accuracy drop = **{f(d['spearman_rho'])}** (p = {f(d['spearman_p'])}); "
                  f"AUC for predicting a drop ≥ the gate's minimum = **{f(d['auc_dropped'])}** "
                  f"({d['n_dropped']} tools dropped)."]
    lines += ["", "| target | picked instead | similarity | confusion |", "|---|---|---:|---:|"]
    lines += [f"| `{p['target']}` | `{p['other']}` | {p['similarity']:.2f} | {p['confusion']:.0%} |" for p in pr["top"][:10]]
    if a["model"].startswith("mock:"):
        lines += ["", "> ⚠️ Produced with the offline `mock:lexical` simulator — this exercises the pipeline only and "
                      "is **not** a finding about real models. Re-run with a real model (e.g. `groq:llama-3.1-8b-instant`)."]
    return "\n".join(lines) + "\n"
