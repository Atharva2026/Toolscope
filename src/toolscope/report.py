"""Reports: a self-contained HTML page (no external assets) and a Markdown PR comment."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

TEMPLATES = Path(__file__).parent / "templates"


def _env() -> Environment:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html", "j2"]),
                      trim_blocks=True, lstrip_blocks=True)
    env.filters["pct"] = lambda x: "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.0f}%"
    env.filters["pts"] = lambda x: "–" if x is None else f"{x * 100:+.0f}"
    env.filters["p"] = lambda x: "–" if x is None else ("<0.001" if x < 0.001 else f"{x:.3f}")
    env.filters["short"] = lambda s: str(s).split("/", 1)[-1]
    return env


# -- tiny inline-SVG charts ------------------------------------------------------------------------
def scatter_svg(points: list[dict[str, Any]], x: str, y: str, *, xlabel: str, ylabel: str, highlight: str | None = None,
                label_key: str | None = None, w: int = 640, h: int = 340) -> str:
    if not points:
        return ""
    pad_l, pad_b, pad_t, pad_r = 48, 40, 14, 14
    xs = [p[x] for p in points]
    ys = [p[y] for p in points]
    x0, x1 = min(0.0, min(xs)), max(xs) * 1.05 or 1
    y0, y1 = min(0.0, min(ys)), max(max(ys) * 1.1, 0.05)

    def sx(v: float) -> float:
        return pad_l + (v - x0) / (x1 - x0) * (w - pad_l - pad_r)

    def sy(v: float) -> float:
        return h - pad_b - (v - y0) / (y1 - y0) * (h - pad_b - pad_t)

    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{html.escape(ylabel)} vs {html.escape(xlabel)}">']
    for i in range(5):
        gy = y0 + (y1 - y0) * i / 4
        out.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{sy(gy):.1f}" y2="{sy(gy):.1f}" class="grid"/>'
                   f'<text x="{pad_l - 6}" y="{sy(gy) + 4:.1f}" class="tick" text-anchor="end">{gy:.2f}</text>')
        gx = x0 + (x1 - x0) * i / 4
        out.append(f'<text x="{sx(gx):.1f}" y="{h - pad_b + 16}" class="tick" text-anchor="middle">{gx:.2f}</text>')
    out.append(f'<text x="{(w + pad_l) / 2:.0f}" y="{h - 6}" class="axis" text-anchor="middle">{html.escape(xlabel)}</text>')
    out.append(f'<text transform="translate(12 {(h - pad_b) / 2:.0f}) rotate(-90)" class="axis" text-anchor="middle">{html.escape(ylabel)}</text>')
    for p in sorted(points, key=lambda p: bool(highlight and p.get(highlight))):
        cls = "pt hi" if highlight and p.get(highlight) else "pt"
        title = html.escape(str(p.get(label_key, ""))) if label_key else ""
        out.append(f'<circle cx="{sx(p[x]):.1f}" cy="{sy(p[y]):.1f}" r="{4.5 if "hi" in cls else 3}" class="{cls}">'
                   f'<title>{title} ({p[x]:.2f}, {p[y]:.2f})</title></circle>')
    out.append("</svg>")
    return "".join(out)


def bars_svg(items: list[tuple[str, float]], *, w: int = 640, bar_h: int = 22, label_w: int = 120) -> str:
    if not items:
        return ""
    h = len(items) * (bar_h + 8) + 8
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">']
    for i, (label, v) in enumerate(items):
        y = 8 + i * (bar_h + 8)
        bw = max(0.0, (v or 0)) * (w - label_w - 60)
        out.append(f'<text x="{label_w - 8}" y="{y + bar_h * 0.7:.0f}" class="tick" text-anchor="end">{html.escape(label)}</text>'
                   f'<rect x="{label_w}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="3" class="bar"/>'
                   f'<text x="{label_w + bw + 6:.1f}" y="{y + bar_h * 0.7:.0f}" class="tick">{(v or 0) * 100:.0f}%</text>')
    out.append("</svg>")
    return "".join(out)


# -- renderers ---------------------------------------------------------------------------------------
def render_html(bundle: dict[str, Any]) -> str:
    charts: dict[str, str] = {}
    an = bundle.get("analysis")
    if an:
        pts = [dict(p, hot=p["confusion"] >= 0.10, label=f"{p['target']} → {p['other']}") for p in an["pairs"]["points"]
               if p["similarity"] > 0 or p["confusion"] > 0]
        charts["pairs"] = scatter_svg(pts, "similarity", "confusion", xlabel="description similarity (cosine)",
                                      ylabel="share of tasks answered with the other tool", highlight="hot", label_key="label")
        if "diff" in an and an["diff"]["rows"]:
            charts["drops"] = scatter_svg(an["diff"]["rows"], "max_similarity", "drop",
                                          xlabel="max similarity to a newly added tool", ylabel="accuracy drop",
                                          highlight="regressed", label_key="tool")
    diff = bundle.get("diff")
    if diff:
        charts["position"] = bars_svg([(k.replace("_", " "), v) for k, v in diff["position"]["accuracy_by_position"].items()
                                       if v is not None])
    return _env().get_template("report.html.j2").render(**bundle, charts=charts)


def render_comment(diff: dict[str, Any], *, report_url: str | None = None, fix: dict[str, Any] | None = None,
                   max_rows: int = 15) -> str:
    return _env().get_template("comment.md.j2").render(diff=diff, report_url=report_url, fix=fix, max_rows=max_rows)


def write(path: str | Path, text: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p
