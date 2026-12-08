# Finding: does description similarity predict confusion? (gemini:gemini-3.5-flash-lite, tfidf embeddings)

**Pairs.** Across 693 ordered tool pairs, Spearman ρ between description similarity and the rate at which one tool's tasks were answered with the other = **0.153** (p = 0.000). Similarity separates pairs with ≥10% confusion (7 pairs) from the rest with ROC AUC **0.911** (0.5 = chance).

**Regression.** For 6 pre-existing tools, Spearman ρ between a tool's maximum similarity to any newly added tool and its accuracy drop = **-0.971** (p = 0.001); AUC for predicting a drop ≥ the gate's minimum = **n/a** (0 tools dropped).

| target | picked instead | similarity | confusion |
|---|---|---:|---:|
| `linear/linear_add_comment` | `linear/linear_search_issues` | 0.17 | 100% |
| `linear/linear_update_issue` | `linear/linear_search_issues` | 0.31 | 100% |
| `linear/linear_create_issue` | `linear/linear_search_issues` | 0.37 | 79% |
| `linear/linear_get_user_issues` | `slack/slack_get_users` | 0.28 | 22% |
| `github/create_issue` | `github/search_repositories` | 0.28 | 14% |
| `github/update_issue` | `github/get_issue` | 0.50 | 11% |
| `linear/linear_get_user_issues` | `github/search_users` | 0.29 | 11% |
| `github/add_issue_comment` | `notion/notion_search` | 0.00 | 8% |
| `github/create_issue` | `linear/linear_search_issues` | 0.15 | 6% |
| `github/create_issue` | `slack/slack_list_channels` | 0.00 | 6% |
