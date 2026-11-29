import json
import shutil
import sys
from pathlib import Path

import anyio
from typer.testing import CliRunner

from toolscope.cli import app
from toolscope.config import ServerSpec
from toolscope.fix import heuristic_rewrite, split_dev_holdout

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _project(tmp_path: Path) -> Path:
    for d in ("catalogs", "tasks"):
        shutil.copytree(ROOT / d, tmp_path / d)
    shutil.copy(ROOT / "toolscope.yaml", tmp_path / "toolscope.yaml")
    pr = (ROOT / "toolscope.yaml").read_text().replace(
        "  notion:\n    fixture: catalogs/notion.json",
        "  notion:\n    fixture: catalogs/notion.json\n  linear:\n    fixture: catalogs/linear.json",
    ).replace("lockfile: toolscope.lock.json", "lockfile: pr.lock.json")
    (tmp_path / "pr.yaml").write_text(pr)
    return tmp_path


def test_full_cli_flow(tmp_path, monkeypatch):
    p = _project(tmp_path)
    monkeypatch.chdir(p)
    for args in (["snapshot"], ["snapshot", "-c", "pr.yaml"]):
        r = runner.invoke(app, args)
        assert r.exit_code == 0, r.output
    assert runner.invoke(app, ["snapshot", "--check"]).exit_code == 0
    r = runner.invoke(app, ["lint", "--json", "lint.json"])
    assert r.exit_code == 0 and json.loads(Path("lint.json").read_text())["summary"]["mean_score"] > 0
    assert runner.invoke(app, ["collide", "--lock", "pr.lock.json", "--embedder", "tfidf"]).exit_code == 0
    assert runner.invoke(app, ["tasks", "validate", "--lock", "pr.lock.json"]).exit_code == 0
    r = runner.invoke(app, ["eval", "-k", "2", "-o", "base.json"])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["eval", "-c", "pr.yaml", "-k", "2", "-o", "pr.json"])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["diff", "base.json", "pr.json", "-c", "pr.yaml", "--lock", "pr.lock.json",
                            "--comment", "c.md", "--html", "r.html", "--json", "d.json", "--no-fail"])
    assert r.exit_code == 0, r.output
    assert "<!-- toolscope-report -->" in Path("c.md").read_text()
    html = Path("r.html").read_text()
    assert "<svg" in html and "Per-tool results" in html and "prefers-color-scheme" in html
    d = json.loads(Path("d.json").read_text())
    assert {"tools", "overall", "position", "passed"} <= set(d)
    r = runner.invoke(app, ["analyze", "--run", "pr.json", "--lock", "pr.lock.json", "-c", "pr.yaml",
                            "--base-run", "base.json", "-o", "finding.md"])
    assert r.exit_code == 0 and "Spearman" in Path("finding.md").read_text()
    r = runner.invoke(app, ["ci", "--base-lock", "toolscope.lock.json", "--new-lock", "pr.lock.json", "-k", "1",
                            "--no-fail", "--out-dir", "ci"])
    assert r.exit_code == 0, r.output
    assert "passed" in json.loads(Path("ci/result.json").read_text())
    r = runner.invoke(app, ["fix", "--base-run", "base.json", "--new-run", "pr.json", "-c", "pr.yaml",
                            "--lock", "pr.lock.json", "--tool", "github/update_issue", "--json", "fix.json",
                            "-o", "ov.yaml", "--attempts", "2"])
    assert r.exit_code == 0, r.output
    fx = json.loads(Path("fix.json").read_text())
    assert fx["fixes"][0]["tool"] == "github/update_issue" and fx["fixes"][0]["reason"]


def test_snapshot_check_detects_drift(tmp_path, monkeypatch):
    p = _project(tmp_path)
    monkeypatch.chdir(p)
    runner.invoke(app, ["snapshot"])
    data = json.loads(Path("catalogs/slack.json").read_text())
    data["tools"][0]["description"] += " Now with more words."
    Path("catalogs/slack.json").write_text(json.dumps(data))
    r = runner.invoke(app, ["snapshot", "--check"])
    assert r.exit_code == 1 and "changed" in r.output


def test_power_command():
    r = runner.invoke(app, ["power", "--drop", "0.1", "--no-simulate"])
    assert r.exit_code == 0 and "tasks needed" in r.output


def test_snapshot_over_real_stdio_mcp_handshake():
    """The stub server speaks real MCP over stdio; snapshot must read it like any server."""
    from toolscope.snapshot import _fetch_live

    code = f"import sys; sys.argv=['toolscope','stub','{ROOT / 'catalogs' / 'linear.json'}']; from toolscope.cli import app; app()"
    tools = anyio.run(_fetch_live, ServerSpec(command=[sys.executable, "-c", code]))
    assert [t["name"] for t in tools][0] == "linear_create_issue"
    assert "inputSchema" in tools[0]


def test_fix_helpers():
    dev, hold = split_dev_holdout([f"t{i}" for i in range(200)])
    assert not dev & hold and 70 < len(dev) < 130
    assert split_dev_holdout(["a", "b", "c"]) == split_dev_holdout(["c", "b", "a"])
    from toolscope.models import Tool

    t = Tool(server="github", name="create_issue", description="Create a new issue in a GitHub repository",
             input_schema={"required": ["owner", "repo", "title"]})
    assert "owner, repo, title" in heuristic_rewrite(t, [], 0)
