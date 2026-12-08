<!-- toolscope-report -->
## 🔬 ToolScope — tool-selection diff

✅ **No tool regressed.**

Model `groq:openai/gpt-oss-20b` · k=1 samples/task, tool order shuffled per sample · gate: drop ≥ 10 pts and exact McNemar p < 0.05 (bh-adjusted across tools)

**Catalog change:** +5 tools (linear_add_comment, linear_create_issue, linear_get_user_issues, linear_search_issues, linear_update_issue)
**Overall:** 94% → 88% (-6 pts, 95% CI -18 to +0) on 17 paired tasks. Overall numbers hide local damage — see per tool:



Position sensitivity: accuracy by position of the right tool in the list 100% / 100% / 60% (first / middle / last third); 0% of tasks changed answer when only the tool order changed.
