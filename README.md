# ToolScope

**Catch tool-selection regressions in MCP agents, with statistics.**

When you add or edit an MCP server, an agent can start picking the *wrong existing tool*, because
it now has two similar descriptions to choose between. Overall eval numbers barely move, while
accuracy around the new tool collapses. ToolScope is a CLI and GitHub Action that tells you **which
tools regressed, whether the drop is statistically real, what they were confused with, and whether a
description fix actually helps**.

```
$ toolscope diff base.json pr.json --lock pr.lock.json
    tool                  tasks  before  after  Δ pts  95% CI     p adj  picked instead
 ✗  github/create_issue   22     91%     64%    -27    -41…-14    0.004  linear/linear_create_issue ×31 ⚠ flagged
overall 86.1% → 83.9% (-2.2 pts) on 201 paired tasks
github/create_issue dropped 27 points (p_adj = 0.004), confused with linear/linear_create_issue
— and the collision check had flagged that pair
gate failed: 1 regression(s)
```
<sub>Illustrative output format. Real numbers come from running against a real model; see [Results](#results).</sub>

## Why

* Agents choose tools only from natural-language descriptions. A new server with similar tools splits
  the model's choice between neighbours.
* The damage is local: accuracy drops sharply around the new tool while the aggregate barely moves.
* Descriptions are poor across the ecosystem: in a study of 856 tools on 103 MCP servers, 97.1% had at
  least one description "smell" (Hasan et al., 2026). `toolscope lint` finds the same thing on the
  catalogs in this repo (100% have at least one smell).
* Existing tools don't cover this. MCP Inspector is manual. mcp-tester, tooltest and mcp-probe check
  protocol conformance. MCP Interviewer tests one server at a time. Tool-RAG routers change selection
  at runtime, but none of these tells you *which change broke which tool*. ToolScope is a **test**
  that works with any selection strategy, Tool-RAG included.

## The pipeline: 6 stages, 1 CI gate

```
1 snapshot ──▶ 2 lint ──▶ 3 collide ─┐  at-risk pairs shape the task suite
                                      ▼
              4 eval ──▶ 5 DIFF (CI gate) ──▶ 6 fix ─┐
                 ▲                                    │ fixed descriptions are re-tested
                 └────────────────────────────────────┘
```

| stage | command | what it does |
|---|---|---|
| 1 Snapshot | `toolscope snapshot` | Pulls `tools/list` from every server (stdio, streamable HTTP, or a saved fixture) and writes `toolscope.lock.json` with a hash per tool. `--check` fails CI when the lockfile is stale. |
| 2 Lint | `toolscope lint` | Scores each description 0–100 on purpose, usage, parameters, return value, limits and examples. |
| 3 Collide | `toolscope collide` | Embeds every description (sentence-transformers + FAISS, or a TF-IDF fallback) and flags near-duplicate **cross-server** pairs as at risk. |
| 4 Eval | `toolscope eval` | Single-turn selection on the full catalog. Each task gets k samples, with the tool order shuffled per sample. A sample is correct when the chosen tool is in the task's accept-set and its arguments validate against the tool's JSON schema. Results are cached in SQLite. |
| 5 Diff | `toolscope diff` | Compares each tool between the baseline and candidate runs: exact McNemar test on paired task outcomes, bootstrap 95% CI, pass^k, multiple-comparison correction, confusions cross-checked against collide. **Exits 1 on a real regression.** |
| 6 Fix | `toolscope fix` | Rewrites regressed descriptions. A rewrite is accepted only if the tool improves on **held-out** tasks, no neighbouring tool regresses, and the token cost stays within budget. Accepted rewrites become description overrides. |

Plus `toolscope ci` (all of the above in one shot for the Action), `report` (self-contained HTML),
`analyze` (the written finding), `power` (sample-size calculator), `tasks validate|review|generate`,
`stub` (replay a fixture as a real MCP server) and `cache`.

## Quickstart

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate
```

```bash
toolscope snapshot
```

```bash
toolscope lint
```

The full demo: a baseline catalog (GitHub, filesystem, Slack, Notion), then a "PR" that adds Linear:

```bash
scripts/demo.sh
```

With no argument the demo uses `mock:lexical`, an **offline simulator** (BM25 plus softmax plus
position bias). It tests the plumbing in CI without API keys. **Its numbers are not findings.** For
real results:

```bash
export GROQ_API_KEY=...
```

```bash
scripts/demo.sh groq:llama-3.1-8b-instant
```

Models are written `provider:model`: `groq:llama-3.1-8b-instant`, `groq:llama-3.3-70b-versatile`,
`ollama:llama3.1:8b` (local; uses `OLLAMA_HOST`), `openai:gpt-4o-mini` (also any OpenAI-compatible
endpoint via `OPENAI_BASE_URL`), and `mock:lexical`.

## Configuration (`toolscope.yaml`)

```yaml
servers:
  github:     {command: [npx, -y, "@modelcontextprotocol/server-github"], env: {GITHUB_PERSONAL_ACCESS_TOKEN: "..."}}
  linear:     {url: https://mcp.example.com/mcp, headers: {Authorization: "Bearer ..."}}
  filesystem: {fixture: catalogs/filesystem.json}   # saved tools/list, no process started
tasks: [tasks]
models: [groq:llama-3.1-8b-instant, groq:llama-3.3-70b-versatile]   # one small, one large
k: 5
gate: {alpha: 0.05, min_drop: 0.10, correction: bh, min_tasks: 5}
```

No tools are ever executed, because the eval is selection-only. That is why servers can be **stubs
that replay real `tools/list` output**: `toolscope stub catalogs/github.json` speaks real MCP over stdio.

## GitHub Action

```yaml
# .github/workflows/toolscope.yml
on:
  pull_request:
    paths: [toolscope.yaml, toolscope.lock.json, toolscope.overrides.yaml, tasks/**]
permissions: {contents: read, pull-requests: write}
jobs:
  tool-selection:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: <owner>/toolscope@v0
        env: {GROQ_API_KEY: "${{ secrets.GROQ_API_KEY }}"}
        with:
          models: groq:llama-3.1-8b-instant groq:llama-3.3-70b-versatile
```

The Action reads the baseline lockfile from the base branch and evaluates both catalogs. The SQLite
cache, keyed by catalog hash, persists between runs, so the base side is usually free. It then posts
or updates a single PR comment, uploads the HTML report as an artifact, and fails the job only on a
statistically significant regression. A pre-commit hook is also provided (`.pre-commit-hooks.yaml`).

## Task suite

`tasks/*.yaml` holds **234 handwritten tasks** across 6 servers. Every tool has at least one task,
and the GitHub issue tools have 8–22 each because they are the predicted collision zone:

```yaml
- {id: gh-ci-09, query: "Create a ticket in the GitHub repository acme/infra to rotate the staging TLS certificates before Friday.",
   accept: [github/create_issue], args: {owner: acme, repo: infra}, kind: contrastive}
- {id: gh-ci-18, query: "Log a bug: the search page crashes when the query is empty.",
   accept: [github/create_issue, linear/linear_create_issue], kind: ambiguous}
- {id: none-02, query: "Explain what McNemar's test is used for in one paragraph.", accept: [none], kind: none}
```

* **Accept-sets**: a task can have several correct tools, and `none` (answer without a tool) is a valid answer.
* A task is scored only on catalogs that contain one of its accepted tools, so Linear tasks don't count against the baseline.
* **Kinds**: `direct`, `paraphrase`, `contrastive` (aimed at predicted collisions), `ambiguous`, `none`.
* **Hand-checking**: `toolscope tasks review` walks a reproducible random 25% sample. Each verdict is pinned to the task's hash, so editing a task un-checks it. Run `toolscope tasks validate --min-checked 0.25` in CI.
* **Generation**: `toolscope tasks generate -m <a different model>` drafts contrastive queries for at-risk pairs. The prompt forbids reusing description wording, and the output is marked unchecked.

## Statistics, briefly (details in [docs/METHODOLOGY.md](docs/METHODOLOGY.md))

* **Paired, exact McNemar per tool.** Both catalogs run on the same tasks. Only the tasks that
  *flipped* carry information, and comparing two independent accuracies would throw that pairing away.
  The task-level outcome is "majority of the k samples correct" (`--outcome all` uses pass^k instead).
* **Two thresholds.** The drop must be ≥ `min_drop` (practical significance) **and** have p < α after
  correction (statistical significance). A big but noisy drop goes on a watch list; a tiny but
  significant one passes.
* **Multiple comparisons.** Benjamini–Hochberg (or Holm) across the tools that are actually
  testable. Tools with fewer than `min_tasks` tasks are reported as *underpowered*, not gated.
* **Bootstrap CIs** resample *tasks*, not samples, because the k samples of one task are correlated.
* **Position bias.** The order is shuffled for every sample. The report shows accuracy by the correct
  tool's position (first, middle, last third) and how often a task's answer changed when only the order changed.
* **Power.** `toolscope power` shows that a one-directional 10-point drop needs ~77 tasks per tool. If
  20% of tasks flip either way, it needs ~155. With ~20 tasks per tool, the gate reliably catches only
  large drops. That is by design (it avoids false alarms) and is stated in every report.

## Results

> **Status: harness complete, real-model runs in progress; no finding yet.** The repo ships with the
> offline simulator so CI and tests run without keys. The deliverable "statistically tested
> interference result across real MCP catalogs" comes from running `scripts/demo.sh
> groq:llama-3.1-8b-instant` and `groq:llama-3.3-70b-versatile`, then committing `FINDING.md` and
> the report. Do not quote simulator numbers as findings.

What the simulator run does show: the pipeline flags `github/create_issue ↔ linear/linear_create_issue`
and `github/add_issue_comment ↔ linear/linear_add_comment` as at-risk pairs. The lint confirms the
ecosystem-wide smell rate. And the fixer's guard rejects a rewrite that helped its target but cost a
neighbouring tool 24 points on held-out tasks.

## Questions you'll get (and the answers)

* **How many tasks per tool to detect a 10-point drop? Why McNemar and not two accuracies?** Run
  `toolscope power`: ~77 if the drop is one-directional, ~155 if 20% of tasks flip both ways. McNemar
  conditions on the discordant pairs, the only tasks whose outcome changed, so it uses the pairing.
  A two-proportion test treats the runs as independent and loses power.
* **How do you know the labels are right? What about two valid tools?** Accept-sets, `none` as a valid
  answer, a reviewed random 25% sample pinned to task hashes, and `tasks validate` in CI.
* **Isn't this just Tool-RAG?** No. Tool-RAG is a selection *strategy*. ToolScope is a *test*: point it at
  any strategy (full catalog, namespacing via `--strategy namespaced`, a router) and compare them on the same suite.
* **Could the fixer overfit to your task set?** The rewriter never sees task queries. Candidates are
  chosen on a dev half and accepted only on an untouched holdout half (a deterministic split by task id).
  Neighbours must not regress, and the token budget is capped.
* **How does the cache invalidate when one description changes?** The key includes the hash of the
  *whole* catalog, because any tool can interfere with any task. So any change re-runs that catalog's
  tasks. `eval --incremental` is an opt-in approximation: it re-runs only tasks whose accept-set touches
  a changed tool or its collide neighbours (plus `none` tasks when tools are added) and reuses the rest.
* **8B and 70B disagree. Which do you trust?** Neither alone. Gate on both and report both. Interference
  is usually larger on small models, and a null result on the large model is still a finding.

## Layout

```
src/toolscope/   snapshot · lint · collide · evaluate · cache · stats · diff · fix · analyze · report · cli · stub
  llm/           openai_compat (Groq / Ollama / OpenAI) · mock (offline simulator)
  templates/     report.html.j2 · comment.md.j2
catalogs/        tools/list fixtures: github, filesystem, slack, notion, linear, jira
tasks/           234 tasks with accept-sets (+ reviews.yaml once you hand-check)
examples/demo/   the "PR" config that adds Linear
action.yml       the GitHub Action;   .github/workflows/  ci + example gate
```

The catalog fixtures reconstruct each server's published tool names, descriptions and schemas. Refresh
them from live servers by pointing `toolscope.yaml` at a `command:`/`url:` and running `toolscope snapshot`.

## Roadmap (after the MVP)

* Compare selection strategies (full catalog, Tool-RAG, namespacing) on the same suite.
* Multi-turn mode using recorded tool responses.
* A public interference report on the 50 most popular MCP servers.
* Publish to the GitHub Marketplace.

MIT licensed.
