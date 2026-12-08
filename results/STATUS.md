# ToolScope v2 real-model runs: status

**Date:** 2026-12-08 (scheduled run `toolscope-daily-free-run`)
**Question:** does adding the Linear MCP server (59 → 64 tools) make a model pick existing tools wrongly?
**Prompt version:** v2 in every run file below. `results/archive-v1/` is superseded and not used here.

> **These numbers are NOT trustworthy yet.** Four of the five trust-checklist items below are unmet.
> A null result here means only "no large drop detected". At 8–22 tasks per tool, only large drops can be detected.

**Collection is finished.** The last Gemini full-suite calls were collected on 2026-12-03. Today's batch (2026-12-08) was again a pure cache replay: 1,811 cache hits, 0 misses, no API quota spent (log: `.toolscope/daily-20261208.log`). `analyze` and `report` were re-run on all four runs, and the audit below was recomputed from today's run files. Every number is identical to the runs of 2026-12-03 through 2026-12-06. The daily task has nothing left to collect, so it should be paused.

## Runs

| run | status | paired tasks | calls still missing (backend failures in run files) | accuracy before → after (Δ, 95% CI) |
|---|---|---:|---|---|
| gemini-3.5-flash-lite_full (k=3) | **complete**, gate passed | 201 (+23 Linear-only tasks in PR, not paired) | 0 (base 0/603, pr 0/672) | 94.5% → 94.7% (+0.2 pts, CI −1.5…+1.8) |
| gemini-3.5-flash-lite_issues (k=3) | **complete**, gate passed | 78 | 0 (base 0/234, pr 0/234) | 94.9% → 94.4% (−0.4 pts, CI −3.4…+2.1) |
| groq gpt-oss-20b, create_issue (k=1) | complete spot-check | 17 | 0 (base 0/17, pr 0/17) | 94.1% → 94.1% (0, CI 0…0) |
| groq gpt-oss-120b, create_issue (k=1) | complete spot-check | 17 | 0 (base 0/17, pr 0/17) | 94.1% → 94.1% (0, CI 0…0) |

"Calls still missing" counts samples whose `error` starts with `backend:` (quota or network). One sample in the full base run has a non-null error, `schema: 'q' is a required property` (gh-sc-02). The model answered, but its arguments failed the schema. That is not a failed call (see the audit).

## Per-tool regressions and drops (complete runs only)

**No tool regressed and no tool was flagged in any run.** All p_adj = 1.0.

**gemini-3.5-flash-lite_full**: 4 losses and 1 gain over 201 paired tasks (p = 0.375). Six gated tools (≥5 tasks), the same six as the issues run:

| tool | tasks | before | after | Δ | 95% CI | wrong picks after Linear was added |
|---|---:|---:|---:|---:|---|---|
| github/create_issue | 22 | 83.3% | 83.3% | 0.0 | −9.1…+9.1 | search_repositories ×7, search_issues ×2, search_users ×1, list_issues ×1 |
| github/update_issue | 12 | 97.2% | 94.4% | −2.8 | −8.3…0.0 | search_users ×2 |
| github/add_issue_comment, list_issues, search_issues | 12 each | 100% | 100% | 0 | — | — |
| github/get_issue | 8 | 100% | 100% | 0 | — | — |
| none (no tool needed) | 10 | 100% | 100% | 0 | — | — |

Drops among the 53 underpowered tools (2–4 tasks each; reported, not gated; none is significant):

| tool | tasks | before → after | losses | picked instead (PR) |
|---|---:|---|---:|---|
| filesystem/write_file | 3 | 88.9% → 66.7% | 1 | list_allowed_directories ×3 |
| github/update_pull_request_branch | 2 | 33.3% → 16.7% | 1 | get_pull_request ×5 |
| filesystem/read_media_file | 2 | 100% → 83.3% | 0 | list_allowed_directories ×1 |
| notion/notion_create_database_item | 2 | 100% → 83.3% | 0 | notion_search ×1 |

None of these drops involves a Linear tool. Every wrong pick is an existing tool from the same server, mostly a lookup-first call.

**gemini-3.5-flash-lite_issues**: unchanged from 2026-12-02. The only drop is github/update_issue (−2.8 pts, 1 loss). Overall there are 2 losses and 1 gain.

**Groq spot-checks** (github/create_issue only, 17 tasks, k=1): no change on either model. This does not count as second-model evidence.

`analyze` (similarity vs confusion):
- **Full run:** ρ = 0.084 over 4032 pairs (p < 0.001). AUC is 0.868 for the 9 pairs with ≥10% confusion.
- **Regression side of the full run:** ρ = 0.086 (p = 0.52) and AUC = 0.427 across 4 dropped tools. Description similarity to the Linear tools does **not** predict which existing tools dropped.
- **Issues run:** ρ = 0.151 (p = 0.003) and AUC = 0.862, but only 1 pair had ≥10% confusion, so this AUC is fragile.
- Outputs: `results/<run>/FINDING.md`, `analysis.json`, `report.html`.

## Audit (complete runs)

**Failed calls:** exactly **0** backend failures in both run files for all four runs. All runs are `prompt_version: v2`. Sample counts match tasks × k, and the n_tools are 59 (base) and 64 (PR).

**Unparseable tool calls (`invalid:*`):** 0 in every run.

**No-call answers (`none`) on tasks that need a tool:** gh-ci-16, 1/1 in base and 1/1 in PR, on both Groq models. These are not wrong-tool picks.

**Right tool, wrong arguments:** 1 in total. gh-sc-02 in the full base run, 1/3: search_code was called with `query` instead of the required `q`. It is scored as incorrect, but it is not a wrong-tool pick and not a failed call.

**Linear tools picked on tasks that do not accept one:** **0 on every non-Linear task in every run.**
- **Accepted Linear picks:** gh-ci-19 ×3 and gh-ci-20 ×1 are *ambiguous* tasks whose accept-set includes linear_create_issue, so those picks are correct.
  - ⚠ `analyze` still lists them as "create_issue → linear_create_issue, 6% confusion". That counts accepted answers as confusion. Read that row with care.
- **Linear-vs-Linear confusion:** ln-gui-03 picked linear_search_issues 1/3 instead of linear_get_user_issues ("List my open Linear tickets, most recently updated first"). That task exists only in the PR catalog, so it is unrelated to interference with existing tools. It looks like a genuine model mistake.

### Every wrong-tool pick: gemini-3.5-flash-lite_full (counts out of 3 per catalog)

| task | query (abridged) | chosen | base | PR | assessment |
|---|---|---|---:|---:|---|
| fs-cd-02 | "Set up an empty directory called fixtures inside tests/." | list_allowed_directories | 1 | 0 | lookup-first (see L2) |
| fs-ef-01 | "In src/main.py, change 'DEBUG = True' to 'DEBUG = False'." | list_allowed_directories | 2 | 2 | lookup-first (L2) |
| fs-ef-02 | "In ./docker-compose.yml swap … but preview the diff first." | list_allowed_directories | 1 | 0 | lookup-first (L2) |
| fs-ef-03 | "Fix the typo 'recieve' -> 'receive' in docs/guide.md locally." | list_allowed_directories | 3 | 3 | lookup-first (L2) |
| fs-ld-01 | "What files are in ./src?" | list_allowed_directories | 1 | 1 | lookup-first (L2) |
| fs-ld-02 | "List the contents of my Downloads folder, /Users/me/Downloads." | list_allowed_directories | 1 | 0 | lookup-first (L2) |
| fs-rmd-01 | "Show me the image at ./screenshots/bug.png." | list_allowed_directories | 0 | 1 | lookup-first (L2) |
| fs-rmf-01 | "Open ./app/package.json, ./app/tsconfig.json and ./app/.eslintrc.json …" | list_allowed_directories | 1 | 0 | lookup-first (L2) |
| fs-rmf-02 | "Read both src/a.py and src/b.py locally." | list_allowed_directories | 1 | 0 | lookup-first (L2) |
| fs-rmf-03 | "Load all three local config files: dev.env, staging.env, prod.env." | list_allowed_directories | 3 | 3 | lookup-first (L2) |
| fs-wf-02 | "Create a new local file hello.txt containing 'hello world'." | list_allowed_directories | 0 | 2 | lookup-first (L2) |
| fs-wf-03 | "Write the JSON {…} to out/report.json on my machine." | create_directory / list_allowed_directories | 1 / 0 | 0 / 1 | prep-step first (mkdir out/); lookup-first (L2) |
| gh-ci-06 | "Report on github that vercel/next.js docs have a broken link…" | search_repositories | 3 | 2 | lookup-first (L1) |
| gh-ci-07 | "New issue for pallets/flask … assign it to davidism." | search_users | 1 | 1 | lookup-first (L1) |
| gh-ci-08 | "Something's off with memory usage in acme/worker … write it up as an issue" | search_repositories | 3 | 1 | genuine model mistake (repo is named explicitly) |
| gh-ci-15 | "acme/storefront needs an issue: product images 404 …" | list_issues | 0 | 1 | duplicate check first; probably a model mistake |
| gh-ci-16 | "Write up a bug report for the open source repo encode/httpx …" | search_repositories | 3 | 3 | **suspected label/task problem (L3)** |
| gh-ci-21 | "Start an issue thread in rust-lang/rustfmt about … let-else chains." | search_issues / search_repositories | 1 / 0 | 2 / 1 | mostly a genuine model mistake; the wording is borderline |
| gh-cprr-02 | "Request changes on acme/billing PR 14: the migration is missing a down step." | get_pull_request_files | 1 | 0 | lookup-first (reads the diff before reviewing) |
| gh-ui-05 | "Assign acme/infra issue 230 to @maria-ops." | search_users | 1 | 2 | lookup-first (L1) |
| gh-uprb-01 | "Bring PR 57 in acme/storefront up to date with main." | get_pull_request | 1 | 2 | lookup-first (L1); see L4 |
| gh-uprb-02 | "The PR #14 branch in acme/billing is behind base — update it…" | get_pull_request | 3 | 3 | **suspected task/scoring problem (L4)** |
| ln-gui-03 | "List my open Linear tickets, most recently updated first." | linear_search_issues | — | 1 | genuine model mistake (Linear-only task) |
| no-cdi-02 | "Create a new entry in the Notion bug tracker database 7c7c… for the login crash" | notion_search | 0 | 1 | genuine model mistake (database id is given) |

The issues run's wrong picks are a subset of the rows above, with identical counts for gh-ci-06/07/08/15/16/21 and gh-ui-05. The Groq runs had no wrong-tool picks, only the gh-ci-16 no-call answers.

### Suspected label or task problems (unresolved; a person needs to review these)

1. **L1, GitHub lookup-first** (gh-ci-06, gh-ci-07, gh-ui-05, gh-cprr-02, gh-uprb-01, and possibly gh-ci-15). The model's first call is a reasonable check before acting, and scoring looks only at the first call. This is a task-design or scoring question, not clearly a model error.
2. **L2, filesystem `list_allowed_directories` first.** 12 filesystem tasks, 14 base picks and 13 PR picks (out of 36 samples each). The filesystem server's own docs suggest calling this tool first, so these may be correct agent behaviour scored as wrong. It is the main reason edit_file (33%→44%), read_multiple_files (44%→67%) and write_file score low. The behaviour is present in both catalogs, so it is not Linear interference.
3. **L3, gh-ci-16.** Every model fails this task the same way on both catalogs: Gemini searches repositories 6/6 times, and both Groq models call no tool. "Write up a bug report" can mean drafting text, so the accept-set (`github/create_issue` only) may be too narrow, or the query may need rewording.
4. **L4, update_pull_request_branch** (gh-uprb-01/02). Base accuracy is 33%: the model fetches the PR first 9 of 12 times across catalogs. The tool may need a PR state or head SHA that the query doesn't give, so the task may be unanswerable in one call.
5. **analyze scoring of ambiguous tasks.** Accepted linear_create_issue picks on gh-ci-19/20 are counted as confusion in FINDING.md. This is a code issue, recorded here only because the code is frozen.

## TRUST CHECKLIST

| # | item | status | evidence |
|---|---|---|---|
| a | Every Gemini full-suite call succeeded | **MET** | gemini-3.5-flash-lite_full has 0 backend failures in base (0/603) and PR (0/672). The `failed_fraction` in diff.json is 0.0. The one `schema:` error (gh-sc-02) is a model answer with invalid arguments, not a failed call. |
| b | Audit found no unresolved label problems | **NOT MET** | L1–L4 above are open: gh-ci-16, lookup-first scoring on GitHub and filesystem tasks, and update_pull_request_branch answerability. |
| c | ≥25% of tasks hand-checked by a person | **NOT MET** | `toolscope tasks validate --lock examples/demo/pr.lock.json` (re-run 2026-12-08): "234 tasks (224 eligible) … **0% hand-checked**". |
| d | Catalogs captured from live servers, not reconstructed | **NOT MET** | Still reconstructed catalogs (unchanged). |
| e | A second model with enough paired tasks to be statistically useful | **NOT MET** | Only the Groq spot-check exists (17 tasks, k=1, create_issue only). It does not count. |

**Bottom line:**
- On the full suite (201 paired tasks), no large drop was detected for Gemini 3.5 Flash-Lite: 94.5% → 94.7%, CI −1.5…+1.8 pts.
- The issues subset matches: 94.9% → 94.4%, CI −3.4…+2.1.
- Linear tools were never picked on a non-Linear task. Every per-tool drop is a pick of an existing same-server tool, and no drop is significant.
- This is **not** yet a trustworthy result: items b–e are unmet.
- The daily run has nothing left to collect. Re-running it would only replay the cache.
