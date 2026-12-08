"""ToolScope command-line interface."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from . import __version__
from .cache import Cache
from .config import Config, load_config, load_overrides
from .models import Catalog, EvalRun

app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode="rich",
                  help="Catch tool-selection regressions in MCP agents, with statistics.")
tasks_app = typer.Typer(no_args_is_help=True, help="Inspect, review and generate the task suite.")
app.add_typer(tasks_app, name="tasks")
def _load_dotenv(path: Path = Path(".env")) -> None:
    """Read KEY=value lines from ./.env into the environment (never overrides what is already set)."""
    import os

    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()
_WIDTH = None if sys.stdout.isatty() else 140  # CI logs: don't truncate tables at 80 columns
con = Console(stderr=True, width=_WIDTH)
out = Console(width=_WIDTH)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="Path to toolscope.yaml")]


# -- helpers -----------------------------------------------------------------------------------------
def _cfg(path: Path) -> Config:
    if path.exists():
        return load_config(path)
    cfg = Config(servers={})
    cfg.base_dir = Path.cwd()
    return cfg


def _catalog(cfg: Config, lock: Path | None, overrides: Path | None = None, use_overrides: bool = True) -> Catalog:
    from .snapshot import load_lock

    lock = lock or cfg.resolve(cfg.lockfile)
    if not lock or not lock.exists():
        con.print(f"[red]lockfile not found: {lock}[/] — run [bold]toolscope snapshot[/] first")
        raise typer.Exit(2)
    cat = load_lock(lock)
    if use_overrides:
        ov = load_overrides(overrides or cfg.resolve(cfg.overrides))
        if ov:
            con.print(f"[dim]applying {len(ov)} description override(s)[/]")
            cat = cat.with_overrides(ov)
    return cat


def _tasks(cfg: Config, paths: list[Path] | None):
    from .tasks import load_tasks

    return load_tasks(paths or [cfg.resolve(p) for p in cfg.tasks])


def _load_run(path: Path) -> EvalRun:
    return EvalRun.model_validate_json(path.read_text())


def _progress(label: str):
    return Progress(TextColumn(f"[bold]{label}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), console=con,
                    transient=True)


def _run_eval(cat: Catalog, tasks, model: str, k: int, seed: int, cache: Cache, strategy: str, temperature: float,
              workers: int, label: str, reuse=None) -> EvalRun:
    from .evaluate import run_eval
    from .llm import get_backend

    backend = get_backend(model)
    with _progress(label) as prog:
        tid = prog.add_task(label, total=None)
        run = run_eval(cat, tasks, backend, k=k, seed=seed, cache=cache, strategy=strategy, temperature=temperature,
                       workers=workers, reuse=reuse,
                       on_progress=lambda d, t: prog.update(tid, completed=d, total=t))
    ok = [s for s in run.samples if not (s.error and s.error.startswith("backend:"))]
    acc = sum(s.correct for s in ok) / max(len(ok), 1)  # failed calls are not answers
    errs = sum(1 for s in run.samples if s.error and s.error.startswith("backend:"))
    trunc = sum(1 for s in run.samples if s.error and "context window" in s.error)
    if trunc:
        con.print(f"[red bold]{trunc} sample(s) filled the model's context window — raise TOOLSCOPE_OLLAMA_NUM_CTX; "
                  "those results are not trustworthy[/]")
    con.print(f"[green]✓[/] {label}: {len(run.tasks)} tasks × k={k} · accuracy {acc:.1%} · "
              f"cache {run.meta['cache']['hits']} hits / {run.meta['cache']['misses']} misses"
              + (f" · [red]{errs} failed calls (excluded; re-run the same command to resume from cache)[/]"
                 if errs else ""))
    return run


def _collide(cat: Catalog, embedder: str, threshold: float | None):
    from .collide import collide, get_embedder

    return collide(cat, get_embedder(embedder), threshold)


def _dump(path: Path | None, data: Any) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str, ensure_ascii=False) + "\n")
    con.print(f"[dim]wrote {path}[/]")


# -- commands ----------------------------------------------------------------------------------------
@app.command()
def version() -> None:
    """Print the version."""
    out.print(__version__)


@app.command()
def snapshot(
    config: ConfigOpt = Path("toolscope.yaml"),
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Lockfile to write")] = None,
    only: Annotated[list[str] | None, typer.Option(help="Only these servers")] = None,
    check: Annotated[bool, typer.Option(help="Don't write; exit 1 if the lockfile is out of date")] = False,
) -> None:
    """[1] Pull tools/list from every server and write a lockfile with a hash per tool."""
    from .snapshot import diff_catalogs, load_lock, write_lock
    from .snapshot import snapshot as do_snapshot

    cfg = _cfg(config)
    if not cfg.servers:
        con.print("[red]no servers configured[/]")
        raise typer.Exit(2)
    cat, lock = do_snapshot(cfg, only)
    path = output or cfg.resolve(cfg.lockfile)
    t = Table("server", "tools", "source", box=None)
    for name, entry in lock["servers"].items():
        t.add_row(name, str(len(entry["tools"])), entry["source"])
    con.print(t)
    if path.exists():
        d = diff_catalogs(load_lock(path), cat)
        con.print(f"vs {path.name}: +{len(d['added'])} added, −{len(d['removed'])} removed, ~{len(d['changed'])} changed")
        for kind in ("added", "removed", "changed"):
            for tid in d[kind]:
                con.print(f"  [dim]{kind:8}[/] {tid}")
        if check:
            raise typer.Exit(1 if any(d.values()) else 0)
    elif check:
        raise typer.Exit(1)
    write_lock(lock, path)
    con.print(f"[green]✓[/] {len(cat.tools)} tools from {len(lock['servers'])} servers · catalog {lock['catalog_hash']} → {path}")


@app.command()
def lint(
    config: ConfigOpt = Path("toolscope.yaml"),
    lock: Annotated[Path | None, typer.Option(help="Lockfile (default from config)")] = None,
    min_score: Annotated[int, typer.Option(help="Exit 1 if any tool scores below this")] = 0,
    json_out: Annotated[Path | None, typer.Option("--json", help="Write results as JSON")] = None,
    limit: Annotated[int, typer.Option(help="Rows to print")] = 20,
) -> None:
    """[2] Score every description against the rubric: purpose, usage, parameters, returns, limits, examples."""
    from .lint import lint_catalog, summary

    cat = _catalog(_cfg(config), lock, use_overrides=False)
    res = lint_catalog(cat)
    t = Table("tool", "score", "smells", box=None)
    for r in res[:limit]:
        color = "red" if r.score < 40 else "yellow" if r.score < 70 else "green"
        t.add_row(r.tool_id, f"[{color}]{r.score}[/]", "; ".join(r.smells))
    out.print(t)
    s = summary(res)
    out.print(f"mean score {s['mean_score']} · {s['with_any_smell']:.0%} with ≥1 smell · "
              f"{s['purpose_unclear']:.0%} with an unclear purpose")
    _dump(json_out, {"summary": s, "results": [r.__dict__ for r in res]})
    if min_score and any(r.score < min_score for r in res):
        raise typer.Exit(1)


@app.command()
def collide(
    config: ConfigOpt = Path("toolscope.yaml"),
    lock: Annotated[Path | None, typer.Option(help="Lockfile")] = None,
    threshold: Annotated[float | None, typer.Option(help="Cosine threshold for 'at risk'")] = None,
    embedder: Annotated[str | None, typer.Option(help="auto | tfidf | sentence-transformers/<model>")] = None,
    json_out: Annotated[Path | None, typer.Option("--json")] = None,
    limit: Annotated[int, typer.Option()] = 25,
) -> None:
    """[3] Embed every description and flag near-duplicate cross-server pairs as at risk."""
    cfg = _cfg(config)
    cat = _catalog(cfg, lock)
    col = _collide(cat, embedder or cfg.embedder, threshold if threshold is not None else cfg.collide_threshold)
    t = Table("tool", "tool", "similarity", box=None)
    for p in col.at_risk[:limit]:
        t.add_row(p.a, p.b, f"{p.similarity:.3f}")
    out.print(t)
    out.print(f"{len(col.at_risk)} at-risk cross-server pairs ({col.embedder}, threshold {col.threshold})")
    _dump(json_out, {"embedder": col.embedder, "threshold": col.threshold,
                     "at_risk": [p.__dict__ for p in col.at_risk], "top_pairs": [p.__dict__ for p in col.pairs[:200]]})


@app.command("eval")
def eval_cmd(
    config: ConfigOpt = Path("toolscope.yaml"),
    lock: Annotated[Path | None, typer.Option(help="Lockfile describing the catalog to test")] = None,
    tasks: Annotated[list[Path] | None, typer.Option("--tasks", "-t", help="Task files/dirs")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m", help="provider:model")] = None,
    k: Annotated[int | None, typer.Option("-k", help="Samples per task")] = None,
    seed: Annotated[int | None, typer.Option()] = None,
    output: Annotated[Path, typer.Option("--output", "-o")] = Path(".toolscope/run.json"),
    strategy: Annotated[str, typer.Option(help="full | namespaced")] = "full",
    temperature: Annotated[float, typer.Option()] = 0.0,
    workers: Annotated[int, typer.Option(help="Parallel model calls")] = 4,
    overrides: Annotated[Path | None, typer.Option(help="Description overrides YAML")] = None,
    no_overrides: Annotated[bool, typer.Option(help="Ignore description overrides")] = False,
    cache_path: Annotated[Path | None, typer.Option("--cache", help="SQLite cache path")] = None,
    no_cache: Annotated[bool, typer.Option()] = False,
    baseline_run: Annotated[Path | None, typer.Option(help="Previous run, for --incremental")] = None,
    baseline_lock: Annotated[Path | None, typer.Option(help="Lock of the previous run, for --incremental")] = None,
    incremental: Annotated[bool, typer.Option(help="Re-run only tasks touching changed tools (approximate)")] = False,
    task_filter: Annotated[str | None, typer.Option("--filter", help="Only task ids matching this regex")] = None,
) -> None:
    """[4] Run the task suite: k samples per task, tool order shuffled, arguments schema-checked."""
    cfg = _cfg(config)
    cat = _catalog(cfg, lock, overrides, use_overrides=not no_overrides)
    ts = _tasks(cfg, tasks)
    if task_filter:
        import re

        ts = [t for t in ts if re.search(task_filter, t.id)]
        con.print(f"[dim]--filter {task_filter!r}: {len(ts)} tasks[/]")
    cache = Cache(None if no_cache else (cache_path or cfg.resolve(cfg.cache)))
    reuse = None
    if incremental:
        if not (baseline_run and baseline_lock):
            con.print("[red]--incremental needs --baseline-run and --baseline-lock[/]")
            raise typer.Exit(2)
        from .evaluate import affected_tasks
        from .snapshot import diff_catalogs, load_lock

        d = diff_catalogs(load_lock(baseline_lock), cat)
        changed = set(d["added"]) | set(d["changed"]) | set(d["removed"])
        col = _collide(cat, cfg.embedder, cfg.collide_threshold)
        hit = affected_tasks(changed, col.neighbours(), ts, bool(d["added"]))
        prev = _load_run(baseline_run).samples_by_task()
        reuse = {t: s for t, s in prev.items() if t not in hit}
        con.print(f"[dim]incremental: {len(changed)} changed tools → re-running {len(hit)} tasks, reusing {len(reuse)}[/]")
    run = _run_eval(cat, ts, model or cfg.models[0], k or cfg.k, cfg.seed if seed is None else seed, cache, strategy,
                    temperature, workers, "eval", reuse)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(run.model_dump_json(indent=1))
    con.print(f"[dim]wrote {output}[/]")


@app.command()
def diff(
    base: Annotated[Path, typer.Argument(help="Baseline run JSON")],
    new: Annotated[Path, typer.Argument(help="Candidate run JSON")],
    config: ConfigOpt = Path("toolscope.yaml"),
    lock: Annotated[Path | None, typer.Option(help="Candidate lockfile (enables the collide cross-check)")] = None,
    alpha: Annotated[float | None, typer.Option()] = None,
    min_drop: Annotated[float | None, typer.Option(help="Minimum accuracy drop that counts, e.g. 0.10")] = None,
    correction: Annotated[str | None, typer.Option(help="bh | holm | none")] = None,
    min_tasks: Annotated[int | None, typer.Option()] = None,
    outcome: Annotated[str, typer.Option(help="majority | all (pass^k)")] = "majority",
    comment: Annotated[Path | None, typer.Option(help="Write a Markdown PR comment")] = None,
    html: Annotated[Path | None, typer.Option(help="Write the HTML report")] = None,
    json_out: Annotated[Path | None, typer.Option("--json")] = None,
    report_url: Annotated[str | None, typer.Option(help="Link to put in the PR comment")] = None,
    fail: Annotated[bool, typer.Option(help="Exit 1 when a tool regresses")] = True,
) -> None:
    """[5] The CI gate: per-tool paired comparison with exact McNemar tests and bootstrap CIs."""
    from .diff import diff_runs
    from .report import render_comment

    cfg = _cfg(config)
    g = cfg.gate.model_copy(update={k: v for k, v in dict(alpha=alpha, min_drop=min_drop, correction=correction,
                                                            min_tasks=min_tasks).items() if v is not None})
    b, n = _load_run(base), _load_run(new)
    if b.model != n.model:
        con.print(f"[yellow]warning: comparing different models ({b.model} vs {n.model})[/]")
    col = _collide(_catalog(cfg, lock), cfg.embedder, cfg.collide_threshold) if lock else None
    rep = diff_runs(b, n, g, col, outcome=outcome, seed=cfg.seed)
    _print_diff(rep)
    d = rep.to_dict()
    _dump(json_out, d)
    if comment:
        comment.parent.mkdir(parents=True, exist_ok=True)
        comment.write_text(render_comment(d, report_url=report_url))
        con.print(f"[dim]wrote {comment}[/]")
    if html:
        _write_report(html, n, d, cat=_catalog(cfg, lock) if lock else None, col=col, base_run=b)
    if fail and not rep.passed:
        raise typer.Exit(1)


def _print_diff(rep) -> None:
    t = Table("", "tool", "tasks", "before", "after", "Δ pts", "95% CI", "p adj", "picked instead", box=None)
    for d in rep.tools:
        if d.status == "underpowered" or (d.status == "ok" and d.delta > -0.05):
            continue
        mark = {"regressed": "[red]✗[/]", "improved": "[green]✓[/]", "ok": "[dim]·[/]"}[d.status]
        conf = ", ".join(f"{c} ×{n}" + (" [yellow]⚠ flagged[/]" if c in d.flagged_pairs else "") for c, n in d.confusions[:2])
        t.add_row(mark, d.tool, str(d.n_tasks), f"{d.base_acc:.0%}", f"{d.new_acc:.0%}", f"{d.delta * 100:+.0f}",
                  f"{d.ci_low * 100:+.0f}…{d.ci_high * 100:+.0f}", f"{d.p_adj:.3g}", conf)
    out.print(t)
    under = [d for d in rep.tools if d.status == "underpowered"]
    if under:
        out.print(f"[dim]{len(under)} tool(s) have fewer than {rep.gate['min_tasks']} paired tasks and are reported, "
                  "not gated (see the HTML report)[/]")
    o = rep.overall
    out.print(f"overall {o['base_acc']:.1%} → {o['new_acc']:.1%} ({o['delta'] * 100:+.1f} pts, "
              f"95% CI {o['ci'][0] * 100:+.1f}…{o['ci'][1] * 100:+.1f}) on {o['n_tasks']} paired tasks")
    for d in rep.regressions:
        msg = f"[red bold]{d.tool} dropped {-d.delta * 100:.0f} points (p_adj = {d.p_adj:.3g})[/]"
        if d.top_confusion:
            msg += f", confused with [bold]{d.top_confusion}[/]"
        if d.flagged_pairs:
            msg += " — and the collision check had flagged that pair"
        out.print(msg)
    if rep.incomplete_reason:
        out.print(f"[red bold]gate failed: incomplete data — {rep.incomplete_reason}[/]")
    elif rep.passed:
        out.print("[green bold]gate passed[/]")
    else:
        out.print(f"[red bold]gate failed: {len(rep.regressions)} regression(s)[/]")


def _write_report(path: Path, run: EvalRun, diff_dict: dict | None, *, cat: Catalog | None = None, col=None,
                  base_run: EvalRun | None = None, fix: dict | None = None) -> None:
    from .analyze import analyze
    from .diff import diff_runs
    from .lint import lint_catalog, summary
    from .report import render_html, write

    bundle: dict[str, Any] = {"diff": diff_dict, "fix": fix,
                              "meta": {"generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")}}
    if cat is not None:
        res = lint_catalog(cat)
        bundle["lint"] = {"summary": summary(res), "results": [r.__dict__ for r in res]}
        col = col or _collide(cat, "auto", None)
        bundle["collide"] = {"embedder": col.embedder, "threshold": col.threshold,
                             "at_risk": [p.__dict__ for p in col.at_risk]}
        rep = diff_runs(base_run, run) if base_run is not None and diff_dict is not None else None
        bundle["analysis"] = analyze(run, col, rep)
    write(path, render_html(bundle))
    con.print(f"[dim]wrote {path}[/]")


@app.command()
def fix(
    base_run: Annotated[Path, typer.Option(help="Baseline run JSON")],
    new_run: Annotated[Path, typer.Option(help="Candidate run JSON (with the regression)")],
    config: ConfigOpt = Path("toolscope.yaml"),
    lock: Annotated[Path | None, typer.Option(help="Candidate lockfile")] = None,
    tasks: Annotated[list[Path] | None, typer.Option("--tasks", "-t")] = None,
    rewriter: Annotated[str | None, typer.Option(help="Model that rewrites descriptions (default: same as eval)")] = None,
    tool: Annotated[list[str] | None, typer.Option(help="Fix these tools even if not regressed")] = None,
    attempts: Annotated[int, typer.Option()] = 3,
    max_words: Annotated[int, typer.Option()] = 70,
    workers: Annotated[int, typer.Option()] = 4,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Overrides YAML to write")] = None,
    json_out: Annotated[Path | None, typer.Option("--json")] = None,
    verify: Annotated[bool, typer.Option(help="Re-run the full suite with the fixes and re-check the gate")] = True,
) -> None:
    """[6] Rewrite regressed descriptions; accept only if accuracy rises on held-out tasks and no neighbour regresses."""
    from .diff import diff_runs
    from .fix import fix_regressions
    from .llm import get_backend

    cfg = _cfg(config)
    b, n = _load_run(base_run), _load_run(new_run)
    cat = _catalog(cfg, lock)
    ts = _tasks(cfg, tasks)
    col = _collide(cat, cfg.embedder, cfg.collide_threshold)
    rep = diff_runs(b, n, cfg.gate, col, seed=cfg.seed)
    if not rep.regressions and not tool:
        con.print("[green]no regressions to fix[/]")
        raise typer.Exit(0)
    cache = Cache(cfg.resolve(cfg.cache))
    ov_path = output or cfg.resolve(cfg.overrides) or Path("toolscope.overrides.yaml")
    existing = load_overrides(ov_path)
    con.print(f"fixing {', '.join(tool or [d.tool for d in rep.regressions])} with rewriter {rewriter or n.model}")
    fr = fix_regressions(rep, cat, ts, get_backend(n.model), get_backend(rewriter or n.model), collisions=col,
                         overrides=existing, k=n.k, seed=n.seed, cache=cache, attempts=attempts, max_words=max_words,
                         min_drop=cfg.gate.min_drop, workers=workers, tools=tool)
    for f in fr.fixes:
        if f.accepted:
            out.print(f"[green]✓ {f.tool}[/]: holdout {f.holdout_before:.0%} → {f.holdout_after:.0%}, "
                      f"+{f.token_delta} tokens · neighbours {f.neighbour_deltas}")
            out.print(f"  [dim]{f.chosen}[/]")
        else:
            out.print(f"[red]✗ {f.tool}[/]: {f.reason}")
    if fr.overrides:
        merged = {**existing, **fr.overrides}
        ov_path.write_text(yaml.safe_dump({"descriptions": merged}, sort_keys=True, allow_unicode=True, width=100))
        con.print(f"[dim]wrote {len(fr.overrides)} override(s) to {ov_path}[/]")
    result = fr.to_dict()
    if verify and fr.overrides:
        fixed = cat.with_overrides(fr.overrides)
        run = _run_eval(fixed, ts, n.model, n.k, n.seed, cache, n.meta.get("strategy", "full"),
                        n.meta.get("temperature", 0.0), workers, "verify")
        vr = diff_runs(b, run, cfg.gate, col, seed=cfg.seed)
        _print_diff(vr)
        result["verify"] = {"passed": vr.passed, "overall": vr.overall,
                            "regressions": [d.tool for d in vr.regressions],
                            "token_overhead": fr.token_overhead}
        out.print(f"token overhead of accepted rewrites: +{fr.token_overhead} tokens per request")
    _dump(json_out, result)


@app.command()
def report(
    run: Annotated[Path, typer.Option(help="Candidate run JSON")],
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("toolscope-report.html"),
    config: ConfigOpt = Path("toolscope.yaml"),
    base_run: Annotated[Path | None, typer.Option(help="Baseline run JSON (adds the diff)")] = None,
    lock: Annotated[Path | None, typer.Option(help="Lockfile (adds lint, collide, analysis)")] = None,
    fix_json: Annotated[Path | None, typer.Option("--fix", help="Fixer JSON output")] = None,
) -> None:
    """Render the HTML report."""
    from .diff import diff_runs

    cfg = _cfg(config)
    n = _load_run(run)
    b = _load_run(base_run) if base_run else None
    cat = _catalog(cfg, lock) if lock else None
    col = _collide(cat, cfg.embedder, cfg.collide_threshold) if cat else None
    d = diff_runs(b, n, cfg.gate, col, seed=cfg.seed).to_dict() if b else None
    _write_report(output, n, d, cat=cat, col=col, base_run=b,
                  fix=json.loads(fix_json.read_text()) if fix_json else None)


@app.command("analyze")
def analyze_cmd(
    run: Annotated[Path, typer.Option(help="Run JSON")],
    config: ConfigOpt = Path("toolscope.yaml"),
    lock: Annotated[Path | None, typer.Option(help="Lockfile for the run's catalog")] = None,
    base_run: Annotated[Path | None, typer.Option(help="Baseline run, to correlate similarity with drops")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Write the finding as Markdown")] = None,
    json_out: Annotated[Path | None, typer.Option("--json")] = None,
) -> None:
    """The written finding: does description similarity predict confusion and regression?"""
    from .analyze import analyze, finding_markdown
    from .diff import diff_runs

    cfg = _cfg(config)
    n = _load_run(run)
    col = _collide(_catalog(cfg, lock), cfg.embedder, cfg.collide_threshold)
    rep = diff_runs(_load_run(base_run), n, cfg.gate, col) if base_run else None
    a = analyze(n, col, rep, min_drop=cfg.gate.min_drop)
    md = finding_markdown(a)
    out.print(md)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md)
    _dump(json_out, a)


@app.command()
def power(
    drop: Annotated[float, typer.Option(help="Accuracy drop to detect")] = 0.10,
    discordant: Annotated[list[float] | None, typer.Option(help="Fraction of tasks that flip either way")] = None,
    alpha: Annotated[float, typer.Option()] = 0.05,
    target_power: Annotated[float, typer.Option("--power")] = 0.8,
    simulate: Annotated[bool, typer.Option(help="Check each n with a simulated exact test")] = True,
) -> None:
    """How many tasks per tool are needed to detect a drop? (McNemar sample size)."""
    from .stats import mcnemar_power, mcnemar_tasks_needed

    t = Table("discordant rate", "tasks needed", "simulated power at n" if simulate else "", box=None)
    for psi in discordant or [drop, drop * 1.5, drop * 2, drop * 3]:
        n = mcnemar_tasks_needed(drop, psi, alpha=alpha, power=target_power)
        sim = f"{mcnemar_power(n, drop, psi, alpha=alpha, sims=5000):.2f}" if simulate else ""
        t.add_row(f"{psi:.2f}", str(n), sim)
    out.print(t)
    out.print(f"to detect a {drop:.0%} drop at α={alpha}, power {target_power:.0%}. Discordant rate = share of tasks whose "
              "outcome flips between catalogs in either direction; noisier tools need more tasks.")


@app.command()
def ci(
    base_lock: Annotated[Path, typer.Option(help="Lockfile from the base branch")],
    new_lock: Annotated[Path, typer.Option(help="Lockfile from the PR")],
    config: ConfigOpt = Path("toolscope.yaml"),
    model: Annotated[list[str] | None, typer.Option("--model", "-m", help="Model(s) to test; repeatable")] = None,
    tasks: Annotated[list[Path] | None, typer.Option("--tasks", "-t")] = None,
    k: Annotated[int | None, typer.Option("-k")] = None,
    workers: Annotated[int, typer.Option()] = 4,
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path(".toolscope/ci"),
    report_url: Annotated[str | None, typer.Option()] = None,
    fail: Annotated[bool, typer.Option()] = True,
) -> None:
    """One-shot CI: eval base and PR catalogs (cached), diff, and write comment + HTML report."""
    from .diff import diff_runs
    from .report import render_comment
    from .snapshot import diff_catalogs, load_lock

    cfg = _cfg(config)
    ts = _tasks(cfg, tasks)
    cache = Cache(cfg.resolve(cfg.cache))
    ov = load_overrides(cfg.resolve(cfg.overrides))
    base_cat, new_cat = load_lock(base_lock), load_lock(new_lock).with_overrides(ov)
    dc = diff_catalogs(base_cat, new_cat)
    con.print(f"catalog change: +{len(dc['added'])} −{len(dc['removed'])} ~{len(dc['changed'])}")
    col = _collide(new_cat, cfg.embedder, cfg.collide_threshold)
    out_dir.mkdir(parents=True, exist_ok=True)
    comments, failed = [], False
    for m in model or cfg.models:
        slug = m.replace(":", "_").replace("/", "_")
        b = _run_eval(base_cat, ts, m, k or cfg.k, cfg.seed, cache, "full", 0.0, workers, f"base · {m}")
        n = _run_eval(new_cat, ts, m, k or cfg.k, cfg.seed, cache, "full", 0.0, workers, f"PR · {m}")
        (out_dir / f"base-{slug}.json").write_text(b.model_dump_json())
        (out_dir / f"new-{slug}.json").write_text(n.model_dump_json())
        rep = diff_runs(b, n, cfg.gate, col, seed=cfg.seed)
        _print_diff(rep)
        d = rep.to_dict()
        _dump(out_dir / f"diff-{slug}.json", d)
        comments.append(render_comment(d, report_url=report_url))
        _write_report(out_dir / f"report-{slug}.html", n, d, cat=new_cat, col=col, base_run=b)
        failed |= not rep.passed
    (out_dir / "comment.md").write_text("\n\n---\n\n".join(comments))
    (out_dir / "result.json").write_text(json.dumps({"passed": not failed, "catalog_change": dc}))
    con.print(f"[dim]wrote {out_dir / 'comment.md'}[/]")
    if fail and failed:
        raise typer.Exit(1)


@app.command()
def stub(fixture: Annotated[Path, typer.Argument(help="tools/list JSON to replay")],
         name: Annotated[str | None, typer.Option()] = None) -> None:
    """Run a stub MCP server over stdio that replays a saved tools/list (no tool execution)."""
    from .stub import run_stub

    run_stub(fixture, name)


@app.command("cache")
def cache_cmd(config: ConfigOpt = Path("toolscope.yaml"),
              clear: Annotated[bool, typer.Option(help="Delete cached results")] = False,
              model: Annotated[str | None, typer.Option(help="Only this model")] = None) -> None:
    """Show or clear the result cache."""
    cfg = _cfg(config)
    c = Cache(cfg.resolve(cfg.cache))
    if clear:
        out.print(f"deleted {c.clear(model)} entries")
    out.print(c.stats())


# -- tasks subcommands ---------------------------------------------------------------------------------
@tasks_app.command("validate")
def tasks_validate(config: ConfigOpt = Path("toolscope.yaml"),
                   lock: Annotated[Path | None, typer.Option()] = None,
                   tasks: Annotated[list[Path] | None, typer.Option("--tasks", "-t")] = None,
                   min_checked: Annotated[float, typer.Option(help="Fail if fewer tasks are hand-checked")] = 0.0) -> None:
    """Check accept-sets reference real tools; show coverage per tool and the hand-checked share."""
    from .tasks import validate_tasks

    cfg = _cfg(config)
    v = validate_tasks(_tasks(cfg, tasks), _catalog(cfg, lock, use_overrides=False))
    t = Table("tool", "tasks", box=None)
    for tool, n in v["per_tool"].items():
        t.add_row(tool, str(n))
    out.print(t)
    out.print(f"{v['n_tasks']} tasks ({v['n_eligible']} eligible) · kinds {v['kinds']} · "
              f"{v['multi_accept']} with multi-tool accept-sets · {v['checked_fraction']:.0%} hand-checked")
    if v["other_servers"]:
        out.print(f"[dim]tasks for servers not in this catalog (not scored): {', '.join(v['other_servers'])}[/]")
    bad = False
    if v["unknown_tools"]:
        out.print(f"[red]unknown tools in accept-sets: {v['unknown_tools']}[/]")
        bad = True
    for tid, why in v["unanswerable"].items():
        out.print(f"[red]{tid}: not answerable in one turn ({'; '.join(why)})[/]")
        bad = True
    if v["uncovered_tools"]:
        out.print(f"[yellow]tools with no tasks: {v['uncovered_tools']}[/]")
    if v["checked_fraction"] < min_checked:
        out.print(f"[red]only {v['checked_fraction']:.0%} hand-checked (< {min_checked:.0%})[/]")
        bad = True
    if bad:
        raise typer.Exit(1)


@tasks_app.command("review")
def tasks_review(config: ConfigOpt = Path("toolscope.yaml"),
                 tasks_dir: Annotated[Path, typer.Option("--tasks", "-t")] = Path("tasks"),
                 fraction: Annotated[float, typer.Option(help="Target share of hand-checked tasks")] = 0.25,
                 seed: Annotated[int, typer.Option()] = 0) -> None:
    """Hand-check a random sample of tasks: confirm each label, or flag it."""
    from .tasks import load_tasks, review_sample, save_review

    ts = load_tasks([tasks_dir])
    todo = review_sample(ts, fraction, seed)
    if not todo:
        out.print("[green]target already reached[/]")
        return
    out.print(f"{len(todo)} task(s) to review. [bold]y[/] = label is right, [bold]n[/] = wrong (add a note), "
              "[bold]s[/] = skip, [bold]q[/] = quit")
    for i, t in enumerate(todo, 1):
        out.print(f"\n[bold]{i}/{len(todo)}[/] [dim]{t.id}[/]\n  {t.query}\n  accept: {', '.join(t.accept)}"
                  + (f"\n  args: {t.args}" if t.args else ""))
        ans = typer.prompt("  correct?", default="y").strip().lower()
        if ans == "q":
            break
        if ans == "s":
            continue
        note = typer.prompt("  what's wrong?", default="") if ans == "n" else ""
        save_review(tasks_dir, t, "ok" if ans == "y" else "wrong", note)


@tasks_app.command("generate")
def tasks_generate(config: ConfigOpt = Path("toolscope.yaml"),
                   lock: Annotated[Path | None, typer.Option()] = None,
                   model: Annotated[str, typer.Option("--model", "-m", help="Use a DIFFERENT model from the one under test")] = "groq:llama-3.3-70b-versatile",
                   tool: Annotated[list[str] | None, typer.Option(help="Tools to generate for (default: at-risk pairs)")] = None,
                   n: Annotated[int, typer.Option(help="Queries per tool")] = 5,
                   output: Annotated[Path, typer.Option("--output", "-o")] = Path("tasks/generated.yaml"),
                   seed: Annotated[int, typer.Option()] = 0) -> None:
    """Draft new tasks with an LLM — contrastive queries for predicted collisions. Review before use."""
    from .llm import get_backend
    from .tasks import dump_tasks, generate_tasks

    cfg = _cfg(config)
    cat = _catalog(cfg, lock, use_overrides=False)
    by = cat.by_id()
    backend = get_backend(model)
    jobs: list[tuple[str, str | None]] = [(t, None) for t in (tool or [])]
    if not tool:
        col = _collide(cat, cfg.embedder, cfg.collide_threshold)
        for p in col.at_risk[:10]:
            jobs += [(p.a, p.b), (p.b, p.a)]
    new = []
    for tid, other in jobs:
        made = generate_tasks(backend, by[tid], n, seed, by[other] if other else None)
        con.print(f"{tid}{' vs ' + other if other else ''}: {len(made)} queries")
        new += made
    dump_tasks(new, output)
    con.print(f"[green]✓[/] wrote {len(new)} unchecked tasks to {output} — review them with [bold]toolscope tasks review[/]")


def main() -> None:  # pragma: no cover
    try:
        app()
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":  # pragma: no cover
    main()
