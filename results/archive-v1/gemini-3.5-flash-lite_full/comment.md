<!-- toolscope-report -->
## 🔬 ToolScope — tool-selection diff

⚠️ **Gate failed: incomplete data.** 22% of model calls failed (quota or network); re-run the eval to resume from cache before trusting the gate

Model `gemini:gemini-3.5-flash-lite` · k=3 samples/task, tool order shuffled per sample · gate: drop ≥ 10 pts and exact McNemar p < 0.05 (bh-adjusted across tools)

**Catalog change:** +5 tools (linear_add_comment, linear_create_issue, linear_get_user_issues, linear_search_issues, linear_update_issue)
**Overall:** 80% → 80% (+0 pts, 95% CI -2 to +3) on 107 paired tasks. Overall numbers hide local damage — see per tool:



Position sensitivity: accuracy by position of the right tool in the list 44% / 46% / 40% (first / middle / last third); 11% of tasks changed answer when only the tool order changed.
