# Methodology

## Unit of analysis

A **task** is one user request plus an accept-set of correct tool ids (`none` means answering
without a tool is correct). A task is scored on a catalog only if at least one accepted answer
exists in that catalog.

Each task is run **k times** (default 5). Every sample shuffles the tool order with a seed derived
from `(global seed, task id, sample index)`, so:

* results are reproducible and cacheable;
* order effects average out instead of hiding as a constant;
* each tool's rank depends only on the sample seed and its own id, so the tools shared by the baseline
  and candidate catalogs keep **exactly the same relative order**; added tools are inserted among them.
  (Prompt version v1 got this wrong and reshuffled everything; its results are archived, not used.)

A **sample is correct** when the chosen tool is in the accept-set **and** its arguments validate
against the tool's JSON schema. When a task specifies expected arguments (e.g. `owner: acme`), the
match rate is reported separately and is not part of `correct`.

## Tasks must be answerable in one turn

The eval takes only the model's first call, so a request must state every identifier its tool requires
(repo, issue id, team id, path) and any content that cannot simply be composed. Otherwise "search for
the id first" is a reasonable move that would be scored as a mistake. `toolscope tasks validate`
enforces the identifier half. 42 of the 234 tasks were rewritten to this rule on 2026-12-01. The audit
was prompted by misses seen in the v1 run, but the rule was applied from the tool schemas to every task,
whether or not the model had answered it correctly. The task suite is frozen while v2 runs are collected.

## Per-tool test

Tasks are grouped by their *primary* tool (the first entry of the accept-set). For tool T with n
paired tasks:

* task outcome = majority of k samples correct (`--outcome majority`, default) or all k correct (`--outcome all`, i.e. pass^k);
* `losses` = tasks right in the baseline and wrong in the candidate; `gains` = the reverse;
* **exact McNemar**: p = two-sided Binomial(losses + gains, ½) test on min(losses, gains);
* Δ = mean over tasks of (candidate per-task accuracy − baseline per-task accuracy);
* 95% CI by percentile bootstrap over tasks (10,000 resamples);
* pass^k per run, using the unbiased estimator C(c, k) / C(n, k).

**Regressed** ⇔ n ≥ `min_tasks` ∧ Δ ≤ −`min_drop` ∧ p_adj < α.

p-values are adjusted across the *testable* tools (those with n ≥ `min_tasks`) using
Benjamini–Hochberg by default (it controls the false discovery rate, which suits screening many
tools) or Holm (family-wise error rate) for a stricter gate.

## Power

Connor (1987):

```
n = ( z_{1-α/2} · √ψ  +  z_{1-β} · √(ψ − δ²) )² / δ²
```

where δ = p_loss − p_gain is the drop and ψ = p_loss + p_gain is the discordant rate. `toolscope
power` prints n and checks it by simulating the exact test.

| drop δ | discordant ψ | tasks needed (α=.05, power .8) |
|---:|---:|---:|
| 0.10 | 0.10 | 77 |
| 0.10 | 0.20 | 155 |
| 0.20 | 0.20 | 37 |
| 0.30 | 0.30 | 24 |
| 0.35 | 0.35 | 20 |

So with ~20 tasks per tool, the gate reliably catches only large, one-directional drops (~35+ points;
simulated power is 0.58 for a 30-point drop at n = 20). Smaller drops go to the watch list in the
PR comment. To gate on 10-point drops, grow the suite for the tools you care about
(`toolscope tasks generate`).

## Position sensitivity

For every sample the report records where the primary tool sat in the shuffled list. It shows:

* accuracy by position third (first, middle, last);
* the **order-disagreement rate**: the share of tasks whose k samples chose different tools, though
  only the order differed.

## Collisions and the finding

`collide` embeds `"<name words>. <description>"` for every tool. sentence-transformers
`all-MiniLM-L6-v2` is used when installed (cosine via a FAISS inner-product index); otherwise
TF-IDF. Cross-server pairs above the threshold are *at risk*. Default thresholds: 0.70 for
sentence-transformers, 0.30 for TF-IDF.

`analyze` answers whether description similarity predicts regression, in two ways:

1. **All pairs, one run.** x = similarity(T, U); y = share of T's samples answered with U. Reports Spearman ρ and the ROC AUC of x for y ≥ 10%.
2. **Across a catalog change.** For each pre-existing tool, x = its maximum similarity to any added tool and y = its accuracy drop. Reports Spearman ρ and the AUC for "dropped ≥ `min_drop`".

## Fixer acceptance

1. Affected tasks are the regressed tool's tasks plus its neighbours' tasks (its top confusions and collide neighbours). They are split 50/50 into dev and holdout by a hash of the task id.
2. The rewriter is shown only descriptions and schemas, never task queries. It produces up to `--attempts` candidates.
3. The best candidate on dev is chosen (ties go to fewer tokens), among candidates within the token budget: max(3× original, original + 60 tokens).
4. **Accept** only if, on holdout, the target's accuracy rises and no neighbour drops by ≥ `min_drop`.
5. Accepted rewrites are written to `toolscope.overrides.yaml`. The full suite is then re-run with all overrides, and the gate is re-checked against the baseline. The token overhead is reported.

## Caching

```
key = sha256(catalog_hash, task_hash, model, sample_seed, prompt_version, strategy, temperature)
```

`catalog_hash` covers every tool's name, description and schema, so the default is exact. `eval
--incremental` reuses earlier samples for tasks that the changed tools cannot plausibly affect. It
is an approximation that is useful for quick local iteration and off by default in CI.

## Limitations

* Single-turn selection only. The eval does not check that executing the tool would succeed.
* Two-call strategies (look up, then act) are not measured; tasks are written so they are unnecessary.
* Labels are human judgements. Review a sample (`tasks review`) and keep `ambiguous` tasks explicit.
* LLM-generated tasks can echo description wording. Generate with a different model, prefer
  contrastive prompts, and hand-check.
* `mock:lexical` is a simulator for CI plumbing, not a model. Never report its numbers as findings.
