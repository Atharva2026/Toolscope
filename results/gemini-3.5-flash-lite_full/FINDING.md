# Finding: does description similarity predict confusion? (gemini:gemini-3.5-flash-lite, tfidf embeddings)

**Pairs.** Across 4032 ordered tool pairs, Spearman ρ between description similarity and the rate at which one tool's tasks were answered with the other = **0.084** (p = 0.000). Similarity separates pairs with ≥10% confusion (9 pairs) from the rest with ROC AUC **0.868** (0.5 = chance).

**Regression.** For 59 pre-existing tools, Spearman ρ between a tool's maximum similarity to any newly added tool and its accuracy drop = **0.086** (p = 0.516); AUC for predicting a drop ≥ the gate's minimum = **0.427** (4 tools dropped).

| target | picked instead | similarity | confusion |
|---|---|---:|---:|
| `github/update_pull_request_branch` | `github/get_pull_request` | 0.39 | 83% |
| `filesystem/edit_file` | `filesystem/list_allowed_directories` | 0.13 | 56% |
| `filesystem/read_multiple_files` | `filesystem/list_allowed_directories` | 0.14 | 33% |
| `filesystem/write_file` | `filesystem/list_allowed_directories` | 0.15 | 33% |
| `filesystem/list_directory` | `filesystem/list_allowed_directories` | 0.39 | 17% |
| `filesystem/read_media_file` | `filesystem/list_allowed_directories` | 0.16 | 17% |
| `notion/notion_create_database_item` | `notion/notion_search` | 0.45 | 17% |
| `linear/linear_get_user_issues` | `linear/linear_search_issues` | 0.19 | 11% |
| `github/create_issue` | `github/search_repositories` | 0.28 | 11% |
| `github/create_issue` | `linear/linear_create_issue` | 0.38 | 6% |
