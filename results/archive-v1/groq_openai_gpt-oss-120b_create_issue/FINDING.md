# Finding: does description similarity predict confusion? (groq:openai/gpt-oss-120b, tfidf embeddings)

**Pairs.** Across 63 ordered tool pairs, Spearman ρ between description similarity and the rate at which one tool's tasks were answered with the other = **n/a** (p = n/a). Similarity separates pairs with ≥10% confusion (0 pairs) from the rest with ROC AUC **n/a** (0.5 = chance).

**Regression.** For 1 pre-existing tools, Spearman ρ between a tool's maximum similarity to any newly added tool and its accuracy drop = **n/a** (p = n/a); AUC for predicting a drop ≥ the gate's minimum = **n/a** (0 tools dropped).

| target | picked instead | similarity | confusion |
|---|---|---:|---:|
| `github/create_issue` | `filesystem/create_directory` | 0.20 | 0% |
| `github/create_issue` | `filesystem/directory_tree` | 0.00 | 0% |
| `github/create_issue` | `filesystem/edit_file` | 0.06 | 0% |
| `github/create_issue` | `filesystem/get_file_info` | 0.00 | 0% |
| `github/create_issue` | `filesystem/list_allowed_directories` | 0.00 | 0% |
| `github/create_issue` | `filesystem/list_directory` | 0.00 | 0% |
| `github/create_issue` | `filesystem/list_directory_with_sizes` | 0.00 | 0% |
| `github/create_issue` | `filesystem/move_file` | 0.00 | 0% |
| `github/create_issue` | `filesystem/read_media_file` | 0.00 | 0% |
| `github/create_issue` | `filesystem/read_multiple_files` | 0.00 | 0% |
