# Finding: does description similarity predict confusion? (gemini:gemini-3.5-flash-lite, tfidf embeddings)

**Pairs.** Across 378 ordered tool pairs, Spearman ρ between description similarity and the rate at which one tool's tasks were answered with the other = **0.151** (p = 0.003). Similarity separates pairs with ≥10% confusion (1 pairs) from the rest with ROC AUC **0.862** (0.5 = chance).

**Regression.** For 6 pre-existing tools, Spearman ρ between a tool's maximum similarity to any newly added tool and its accuracy drop = **0.393** (p = 0.441); AUC for predicting a drop ≥ the gate's minimum = **n/a** (0 tools dropped).

| target | picked instead | similarity | confusion |
|---|---|---:|---:|
| `github/create_issue` | `github/search_repositories` | 0.28 | 11% |
| `github/create_issue` | `linear/linear_create_issue` | 0.38 | 6% |
| `github/update_issue` | `github/search_users` | 0.10 | 6% |
| `github/create_issue` | `github/search_issues` | 0.48 | 3% |
| `github/create_issue` | `github/list_issues` | 0.49 | 2% |
| `github/create_issue` | `github/search_users` | 0.12 | 2% |
| `github/add_issue_comment` | `filesystem/create_directory` | 0.07 | 0% |
| `github/add_issue_comment` | `filesystem/directory_tree` | 0.00 | 0% |
| `github/add_issue_comment` | `filesystem/edit_file` | 0.00 | 0% |
| `github/add_issue_comment` | `filesystem/get_file_info` | 0.00 | 0% |
