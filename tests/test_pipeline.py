import json

from toolscope.cache import Cache
from toolscope.collide import TfidfEmbedder, collide
from toolscope.config import GateSpec
from toolscope.diff import diff_runs
from toolscope.evaluate import affected_tasks, args_match, display_names, run_eval, score, shuffled_tools
from toolscope.lint import lint_catalog, lint_tool
from toolscope.llm import Selection
from toolscope.llm.mock import MockBackend, fill_arguments
from toolscope.models import NONE_TOOL, Catalog, EvalRun, Sample, Task, Tool
from toolscope.snapshot import build_lock, diff_catalogs, load_lock, parse_tools_list, write_lock
from toolscope.tasks import validate_tasks


# -- snapshot / lockfile ---------------------------------------------------------------------------
def test_lockfile_roundtrip_and_hash_stability(tmp_path, base_catalog):
    lock = build_lock(base_catalog, {})
    write_lock(lock, tmp_path / "l.json")
    again = load_lock(tmp_path / "l.json")
    assert again.hash == base_catalog.hash
    assert {t.id: t.hash for t in again.tools} == {t.id: t.hash for t in base_catalog.tools}


def test_hand_edited_lockfile_is_rejected(tmp_path, base_catalog):
    lock = build_lock(base_catalog, {})
    lock["servers"]["github"]["tools"][0]["description"] += " edited"
    (tmp_path / "l.json").write_text(json.dumps(lock))
    try:
        load_lock(tmp_path / "l.json")
    except ValueError as e:
        assert "hash mismatch" in str(e)
    else:
        raise AssertionError("expected a hash mismatch")


def test_catalog_diff(base_catalog, pr_catalog):
    d = diff_catalogs(base_catalog, pr_catalog)
    assert d["added"] == sorted(t.id for t in pr_catalog.tools if t.server == "linear")
    assert d["removed"] == [] and d["changed"] == []
    edited = base_catalog.with_overrides({"github/create_issue": "Create a GitHub issue."})
    assert diff_catalogs(base_catalog, edited)["changed"] == ["github/create_issue"]


def test_parse_tools_list_accepts_envelopes():
    tools = [{"name": "a", "inputSchema": {"type": "object"}}]
    assert parse_tools_list({"tools": tools}) == tools
    assert parse_tools_list({"jsonrpc": "2.0", "id": 1, "result": {"tools": tools}}) == tools
    assert parse_tools_list(tools) == tools


# -- lint / collide --------------------------------------------------------------------------------
def test_lint_rewards_complete_descriptions():
    bare = Tool(server="s", name="create_issue", description="Create issue")
    rich = Tool(server="s", name="create_issue", description=(
        "Create a new issue in a GitHub repository. Use this when the user wants to report a bug or request a "
        "feature on GitHub, e.g. 'file a bug in acme/web'. Requires owner, repo and title; returns the issue "
        "number and URL. Only works on repositories the token can access."),
        input_schema={"type": "object", "properties": {"owner": {}, "repo": {}, "title": {}}})
    assert lint_tool(bare).score < 30 < 90 <= lint_tool(rich).score
    assert lint_tool(rich).smells == []


def test_lint_catalog_matches_ecosystem_smell_rate(pr_catalog):
    res = lint_catalog(pr_catalog)
    assert len(res) == len(pr_catalog.tools)
    assert sum(bool(r.smells) for r in res) / len(res) > 0.9  # cf. 97.1% in Hasan et al.


def test_collide_flags_cross_server_tracker_pairs(pr_catalog):
    col = collide(pr_catalog, TfidfEmbedder())
    flagged = {frozenset((p.a, p.b)) for p in col.at_risk}
    assert frozenset(("github/add_issue_comment", "linear/linear_add_comment")) in flagged
    assert frozenset(("github/create_issue", "linear/linear_create_issue")) in flagged
    assert all(p.cross_server for p in col.at_risk)
    assert col.similarity("github/create_issue", "linear/linear_create_issue") == col.similarity(
        "linear/linear_create_issue", "github/create_issue")


# -- eval ------------------------------------------------------------------------------------------
class ScriptedBackend:
    """Answers from a fixed table so eval/diff can be tested exactly."""

    def __init__(self, answers, spec="scripted:test"):
        self.answers, self.spec, self.calls = answers, spec, 0

    def select(self, system, query, tools, *, seed, temperature):
        self.calls += 1
        name, args = self.answers.get(query, (None, None))
        return Selection(tool=name, arguments=args)


def test_eval_scoring_shuffling_and_cache(tiny_catalog, tiny_tasks):
    answers = {
        tiny_tasks[0].query: ("create_issue", {"owner": "acme", "repo": "web", "title": "login broken"}),
        tiny_tasks[1].query: ("create_issue", {"owner": "acme", "repo": "web", "title": "x"}),  # wrong tool
        tiny_tasks[2].query: ("read_text_file", {"path": 3}),  # right tool, schema-invalid args
        tiny_tasks[3].query: (None, None),  # correctly answers without a tool
    }
    be, cache = ScriptedBackend(answers), Cache(None)
    run = run_eval(tiny_catalog, tiny_tasks, be, k=3, cache=cache, workers=1)
    assert {t.id for t in run.tasks} == {"t1", "t2", "t3", "t4"}  # t5's tool is not in the catalog
    by = run.samples_by_task()
    assert all(s.correct for s in by["t1"]) and all(s.args_match for s in by["t1"])
    assert not any(s.correct for s in by["t2"]) and by["t2"][0].chosen == "gh/create_issue"
    assert all(s.correct_tool and not s.args_valid and not s.correct for s in by["t3"])
    assert all(s.chosen == NONE_TOOL and s.correct for s in by["t4"])
    assert len({s.seed for s in by["t1"]}) == 3  # each sample has its own order seed
    assert be.calls == 12
    run2 = run_eval(tiny_catalog, tiny_tasks, be, k=3, cache=cache, workers=1)
    assert be.calls == 12 and all(s.cached for s in run2.samples)  # fully cached
    changed = tiny_catalog.with_overrides({"gh/list_issues": "List the issues of a GitHub repository."})
    run_eval(changed, tiny_tasks, be, k=3, cache=cache, workers=1)
    assert be.calls == 24  # any catalog change invalidates (interference can come from any tool)


def test_score_and_args_match():
    t = Task(id="x", query="q", accept=["a/b"], args={"path": "./src/", "n": 3})
    tool = Tool(server="a", name="b", input_schema={"type": "object", "properties": {"path": {"type": "string"}}})
    s = score(t, "a/b", {"path": "src", "n": 3.0}, tool)
    assert s["correct"] and s["args_match"]
    assert not args_match({"path": "src"}, {"path": "lib"})
    assert score(t, "invalid:zzz", None, None)["correct"] is False


def test_display_names_disambiguate_collisions():
    cat = Catalog(tools=[Tool(server="github", name="create_issue"), Tool(server="gitlab", name="create_issue"),
                         Tool(server="slack", name="post")])
    names = display_names(cat)
    assert names["github/create_issue"] == "github__create_issue" and names["slack/post"] == "post"
    assert display_names(cat, "namespaced")["slack/post"] == "slack__post"


def test_mock_backend_is_deterministic_and_fills_args(pr_catalog, all_tasks):
    be = MockBackend()
    a = run_eval(pr_catalog, all_tasks[:40], be, k=2, workers=1)
    b = run_eval(pr_catalog, all_tasks[:40], be, k=2, workers=4)
    assert [s.chosen for s in a.samples] == [s.chosen for s in b.samples]
    args = fill_arguments({"properties": {"owner": {"type": "string"}, "repo": {"type": "string"},
                                          "issue_number": {"type": "number"}},
                           "required": ["owner", "repo", "issue_number"]}, "Close issue #42 in acme/storefront.")
    assert args == {"owner": "acme", "repo": "storefront", "issue_number": 42}


def test_affected_tasks_for_incremental_mode(tiny_tasks):
    hit = affected_tasks({"gh/create_issue"}, {"gh/create_issue": {"gh/list_issues"}}, tiny_tasks, any_added=False)
    assert hit == {"t1", "t2"}
    assert "t4" in affected_tasks(set(), {}, tiny_tasks, any_added=True)


def test_task_suite_is_valid(pr_catalog, all_tasks):
    from conftest import load_catalog

    full = load_catalog("github", "filesystem", "slack", "notion", "linear", "jira")
    v = validate_tasks(all_tasks, full)
    assert v["unknown_tools"] == [] and v["uncovered_tools"] == []
    assert v["unanswerable"] == {}
    assert 150 <= v["n_tasks"] <= 300
    assert v["per_tool"]["github/create_issue"] >= 20


# -- diff gate -------------------------------------------------------------------------------------
def _run(results: dict[str, list[bool]], chosen_wrong="gh/other", tools=("gh/create_issue", "gh/other")) -> EvalRun:
    tasks, samples = [], []
    for tid, outs in results.items():
        tasks.append(Task(id=tid, query=tid, accept=[tid.split("#")[0]]))
        for i, ok in enumerate(outs):
            samples.append(Sample(task_id=tid, sample=i, seed=i, chosen=tid.split("#")[0] if ok else chosen_wrong,
                                  correct_tool=ok, args_valid=True, correct=ok, target_position=i, n_tools=5))
    return EvalRun(model="scripted", catalog_hash="h", catalog_tools=list(tools), k=len(next(iter(results.values()))),
                   seed=0, prompt_version="v1", tasks=tasks, samples=samples)


def test_gate_fails_on_significant_local_drop_and_ignores_noise():
    ids = [f"gh/create_issue#{i}" for i in range(20)] + [f"gh/other#{i}" for i in range(40)]
    base = _run({t: [True] * 3 for t in ids})
    # create_issue: 9 of 20 tasks flip to wrong; "other" unchanged -> overall barely moves (-15%)
    new = _run({t: [not (t.startswith("gh/create_issue") and int(t.split("#")[1]) < 9)] * 3 for t in ids},
               chosen_wrong="linear/linear_create_issue",
               tools=("gh/create_issue", "gh/other", "linear/linear_create_issue"))
    rep = diff_runs(base, new, GateSpec(alpha=0.05, min_drop=0.10, correction="bh", min_tasks=5))
    assert not rep.passed
    reg = rep.regressions[0]
    assert reg.tool == "gh/create_issue" and reg.losses == 9 and reg.gains == 0
    assert reg.top_confusion == "linear/linear_create_issue"
    assert rep.added == ["linear/linear_create_issue"]
    assert rep.overall["delta"] > -0.2

    # Same drop size but only 2 tasks flip: not significant -> gate passes
    small = _run({t: [not (t.startswith("gh/create_issue") and int(t.split("#")[1]) < 2)] * 3 for t in ids})
    assert diff_runs(base, small, GateSpec(min_drop=0.05)).passed


def test_gate_requires_practical_significance():
    ids = [f"gh/create_issue#{i}" for i in range(200)]
    base = _run({t: [True] for t in ids})
    new = _run({t: [int(t.split("#")[1]) >= 16] for t in ids})  # 8-point drop, highly significant
    rep = diff_runs(base, new, GateSpec(min_drop=0.10))
    assert rep.tools[0].p_value < 0.001 and rep.passed  # below min_drop -> not a regression


def test_end_to_end_with_mock(base_catalog, pr_catalog, all_tasks):
    be = MockBackend()
    b = run_eval(base_catalog, all_tasks, be, k=2)
    n = run_eval(pr_catalog, all_tasks, be, k=2)
    col = collide(pr_catalog, TfidfEmbedder())
    rep = diff_runs(b, n, collisions=col)
    assert rep.overall["n_tasks"] > 150
    assert set(rep.added) == {t.id for t in pr_catalog.tools if t.server == "linear"}
    assert "accuracy_by_position" in rep.position
    json.dumps(rep.to_dict(), default=str)


def test_gate_fails_when_model_calls_failed():
    ids = [f"gh/create_issue#{i}" for i in range(10)]
    base = _run({t: [True] * 3 for t in ids})
    dead = _run({t: [False] * 3 for t in ids})
    for s in dead.samples:
        s.error = "backend: daily quota reached"
    rep = diff_runs(base, dead)
    assert rep.overall["n_tasks"] == 0 and not rep.passed and "no paired tasks" in rep.incomplete_reason
    flaky = _run({t: [True] * 3 for t in ids})
    for s in flaky.samples[:4]:
        s.error = "backend: HTTP 503"
    rep2 = diff_runs(base, flaky)
    assert not rep2.passed and "failed" in rep2.incomplete_reason  # >5% of calls failed -> not trusted


def test_shared_tools_keep_their_order_when_a_server_is_added(base_catalog, pr_catalog):
    firsts = set()
    for seed in range(200):
        base = [t.id for t in shuffled_tools(base_catalog.tools, seed)]
        pr = [t.id for t in shuffled_tools(pr_catalog.tools, seed) if t.server != "linear"]
        assert base == pr
        firsts.add(base[0])
    assert len(firsts) > 40  # still a real shuffle, not a fixed order


def test_validate_flags_requests_missing_a_required_id(pr_catalog):
    bad = Task(id="b", query="Comment on ENG-412 in Linear: done", accept=["linear/linear_add_comment"])
    assert validate_tasks([bad], pr_catalog)["unanswerable"] == {"b": ["linear/linear_add_comment:issueId"]}
