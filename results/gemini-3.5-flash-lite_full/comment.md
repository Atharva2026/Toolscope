<!-- toolscope-report -->
## 🔬 ToolScope — tool-selection diff

✅ **No tool regressed.**

Model `gemini:gemini-3.5-flash-lite` · k=3 samples/task, tool order shuffled per sample · gate: drop ≥ 10 pts and exact McNemar p < 0.05 (bh-adjusted across tools)

**Catalog change:** +5 tools (linear_add_comment, linear_create_issue, linear_get_user_issues, linear_search_issues, linear_update_issue)
**Overall:** 95% → 95% (+0 pts, 95% CI -1 to +2) on 201 paired tasks. Overall numbers hide local damage — see per tool:



Position sensitivity: accuracy by position of the right tool in the list 93% / 94% / 98% (first / middle / last third); 7% of tasks changed answer when only the tool order changed.
