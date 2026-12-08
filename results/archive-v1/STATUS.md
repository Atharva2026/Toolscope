# ToolScope real-model status: 2026-11-30

Catalog change under test: +5 Linear tools (59 -> 64 tools). Gate: drop >= 10 pts and exact McNemar p < 0.05 (BH-adjusted), min 5 paired tasks per tool.

Three of four runs are complete. **No complete run shows a regression.** The full-suite run is incomplete and its partial numbers are not findings.

| Run (`results/<name>/`) | Model | Status | Paired tasks | Failed calls | Accuracy before -> after |
|---|---|---|---:|---:|---|
| gemini-3.5-flash-lite_issues | gemini:gemini-3.5-flash-lite (k=3) | PASSED (complete) | 78 | 0% | 87.2% -> 87.6% (+0.4 pts, 95% CI -2.1 to +3.0) |
| gemini-3.5-flash-lite_full | gemini:gemini-3.5-flash-lite (k=3) | **INCOMPLETE** | 107 so far | 22% | 80.1% -> 80.4% (partial, not a finding) |
| groq_openai_gpt-oss-20b_create_issue | groq:openai/gpt-oss-20b (k=1) | PASSED (complete, directional only) | 17 | 0% | 94.1% -> 88.2% (-5.9 pts, 95% CI -17.6 to 0.0) |
| groq_openai_gpt-oss-120b_create_issue | groq:openai/gpt-oss-120b (k=1) | PASSED (complete, directional only) | 17 | 0% | 88.2% -> 94.1% (+5.9 pts, 95% CI 0.0 to +17.6) |

"Paired" accuracy covers only tasks present in both catalogs. Calls where the model produced an invalid tool call count as wrong answers, not failed calls.

## Complete: gemini-3.5-flash-lite_issues

Regressed tools: none. `toolscope fix` would have no regressed tool to target.

Only drop among the 6 paired tools (not a regression):

| Tool | Tasks | Before | After | Δ pts | 95% CI | Adj. p | Top "picked instead" | Collide flagged the pair? |
|---|---:|---:|---:|---:|---|---:|---|---|
| github/list_issues | 12 | 100% | 94% | -6 | -14 to 0 | 1 | github/search_issues x2 | No |

The wrong picks are another GitHub tool, not a Linear tool. Collide only flags cross-server pairs, so it could not have flagged this one; `flagged_pairs` is empty for every tool in every complete run.

Linear tool picked on a GitHub/baseline task: 4 of 234 samples, all `linear_search_issues`, on two tasks (gh-ci-19, gh-ci-20) whose accepted answers include `linear_create_issue` as well as `github/create_issue`. `github/create_issue` itself was 69.7% -> 71.2% (22 tasks, +1.5 pts, CI -4.6 to +7.6, adj. p = 1); its top confusion is `github/search_repositories` x9.

The 23 Linear-only tasks have no baseline to pair with, so the gate does not cover them. 22 of 69 samples were correct. Most misses picked `linear_search_issues` on create, comment and update tasks (43 samples: 19, 12 and 12). This affects the Linear tools themselves and is why overall new-catalog accuracy (74.9% on all 101 tasks) is lower than the paired figure. One sample failed schema validation (`teamId` missing).

Order sensitivity (new catalog): correct tool in first / middle / last third of the list = 73% / 86% / 67%; 17% of tasks changed answer when only the order changed.

FINDING.md headlines (tfidf embeddings):
- Pairs: across 693 ordered tool pairs, Spearman rho between description similarity and confusion = 0.153 (p = 0.000); ROC AUC 0.911 for separating pairs with >=10% confusion (7 pairs) from the rest.
- Regression: for 6 pre-existing tools, rho between max similarity to a new tool and accuracy drop = -0.971 (p = 0.001); AUC n/a, 0 tools dropped. No tool reached the gate's minimum drop, so this is a ranking of small differences and gains across 6 tools, and the sign is the opposite of "more similar tools drop more". It does not support that hypothesis.

## Complete, directional only: Groq spot-check (17 create_issue tasks, k=1)

Not statistically powered. At k=1 on 17 tasks each task is 5.9 pts.

- **gpt-oss-20b**: regressed tools none. `github/create_issue` 94% -> 88% (-6 pts, CI -18 to 0, adj. p = 1; collide flagged pair: no). One task lost (gh-ci-16): the model's output failed to parse as a tool call (`invalid:__invalid__`), not a wrong tool. gh-ci-12 picked `github/search_issues` with both catalogs. The diff lists both picks at x1.
- **gpt-oss-120b**: regressed tools none, no drop. `github/create_issue` 88% -> 94% (+6 pts, CI 0 to +18, adj. p = 1). The gained task, gh-ci-12, failed in the base run on an unparseable tool call, so the gain is not evidence the Linear tools helped. gh-ci-16 selected no tool in both runs.
- Neither model picked a Linear tool on any of the 17 tasks.
- FINDING.md: gpt-oss-20b pairs rho = 0.187 (p = 0.142, 63 pairs, 0 pairs >=10% confusion); gpt-oss-120b n/a. Regression statistics n/a for both (1 tool).

## Incomplete: gemini-3.5-flash-lite_full

- Stopped on the Gemini daily quota (429). About 283 calls remain (283 of the 672 new-catalog calls; 22% of all 1,275 calls). The baseline side (603 calls) is complete.
- It resumes from cache on the next daily run. No analysis was run on it.
