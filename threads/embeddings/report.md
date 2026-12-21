# embeddings Pareto report

Source: threads/embeddings/runs — 16 results records, 5 timing summaries.

Dominance: within a workload and identical corpus set, over the axes both rows report (quality metrics and separation higher-better, bulk texts/s higher-better, latency p50 lower-better). A row reporting fewer axes never dominates; rows without a timing record are compared on their reported axes only.

## text

| label | model | dims | corpus | hit@3 | hit@5 | mrr | ndcg@10 | bulk t/s | p50 ms | dominated |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 | nomic-embed-text | 768 | code.jsonl+text.jsonl | 0.900 | 0.900 | 0.787 | 0.816 | 23.7 | 32.8 |  |
| E1 | qwen3-embedding:0.6b | 1024 | code.jsonl+text.jsonl | 0.800 | 0.900 | 0.759 | 0.764 | 14.8 | 44.3 | yes |
| E2 | qwen3-embedding:0.6b | 1024 | code.jsonl+text.jsonl | 0.900 | 0.900 | 0.801 | 0.797 | 14.7 | 44.4 |  |
| E3 | embeddinggemma:300m | 768 | code.jsonl+text.jsonl | 0.800 | 0.800 | 0.617 | 0.663 | 23.3 | 34.9 | yes |
| E4 | snowflake-arctic-embed2:568m | 1024 | code.jsonl+text.jsonl | 0.600 | 0.600 | 0.530 | 0.493 | 10.4 | 77.6 | yes |
| E5 | nomic-embed-text | 768 | text-256.jsonl+code.jsonl | 0.800 | 0.900 | 0.728 | 0.683 | - | - | yes |
| E6 | nomic-embed-text | 768 | text-512.jsonl+code.jsonl | 0.900 | 0.900 | 0.787 | 0.816 | - | - |  |
| E7 | nomic-embed-text | 768 | text-1024.jsonl+code.jsonl | 0.900 | 0.900 | 0.787 | 0.816 | - | - |  |
| E8 | qwen3-embedding:0.6b | 1024 | text-256.jsonl+code.jsonl | 0.900 | 0.900 | 0.801 | 0.724 | - | - |  |
| E9 | qwen3-embedding:0.6b | 1024 | text-512.jsonl+code.jsonl | 0.900 | 0.900 | 0.801 | 0.793 | - | - |  |
| E10 | qwen3-embedding:0.6b | 1024 | text-1024.jsonl+code.jsonl | 0.900 | 0.900 | 0.801 | 0.795 | - | - |  |
| E11 | embeddinggemma:300m | 768 | text.jsonl+code-noheader.jsonl | 0.800 | 0.800 | 0.617 | 0.663 | - | - |  |
| E12 | snowflake-arctic-embed2:568m | 1024 | text.jsonl+code-noheader.jsonl | 0.600 | 0.600 | 0.530 | 0.493 | - | - | yes |
| E13 | qwen3-embedding:0.6b | 1024 | text.jsonl+code.jsonl | 0.900 | 0.900 | 0.801 | 0.797 | - | - |  |
| E15 | qwen3-embedding:0.6b | 768 | text.jsonl+code.jsonl | 0.900 | 0.900 | 0.751 | 0.769 | - | - | yes |
| E16 | qwen3-embedding:0.6b | 512 | text.jsonl+code.jsonl | 0.800 | 0.800 | 0.715 | 0.739 | - | - | yes |

## code

| label | model | dims | corpus | hit@3 | hit@5 | mrr | ndcg@10 | bulk t/s | p50 ms | dominated |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 | nomic-embed-text | 768 | code.jsonl+text.jsonl | 0.300 | 0.400 | 0.280 | 0.364 | 23.7 | 32.8 |  |
| E1 | qwen3-embedding:0.6b | 1024 | code.jsonl+text.jsonl | 0.400 | 0.700 | 0.424 | 0.504 | 14.8 | 44.3 | yes |
| E2 | qwen3-embedding:0.6b | 1024 | code.jsonl+text.jsonl | 0.500 | 0.600 | 0.404 | 0.485 | 14.7 | 44.4 | yes |
| E3 | embeddinggemma:300m | 768 | code.jsonl+text.jsonl | 0.700 | 0.900 | 0.645 | 0.730 | 23.3 | 34.9 |  |
| E4 | snowflake-arctic-embed2:568m | 1024 | code.jsonl+text.jsonl | 0.500 | 0.700 | 0.539 | 0.645 | 10.4 | 77.6 | yes |
| E5 | nomic-embed-text | 768 | text-256.jsonl+code.jsonl | 0.300 | 0.400 | 0.280 | 0.364 | - | - | yes |
| E6 | nomic-embed-text | 768 | text-512.jsonl+code.jsonl | 0.300 | 0.400 | 0.280 | 0.364 | - | - | yes |
| E7 | nomic-embed-text | 768 | text-1024.jsonl+code.jsonl | 0.300 | 0.400 | 0.280 | 0.364 | - | - | yes |
| E8 | qwen3-embedding:0.6b | 1024 | text-256.jsonl+code.jsonl | 0.500 | 0.600 | 0.404 | 0.485 | - | - |  |
| E9 | qwen3-embedding:0.6b | 1024 | text-512.jsonl+code.jsonl | 0.500 | 0.600 | 0.404 | 0.485 | - | - |  |
| E10 | qwen3-embedding:0.6b | 1024 | text-1024.jsonl+code.jsonl | 0.500 | 0.600 | 0.404 | 0.485 | - | - |  |
| E11 | embeddinggemma:300m | 768 | text.jsonl+code-noheader.jsonl | 0.700 | 0.800 | 0.620 | 0.652 | - | - |  |
| E12 | snowflake-arctic-embed2:568m | 1024 | text.jsonl+code-noheader.jsonl | 0.500 | 0.500 | 0.536 | 0.536 | - | - | yes |
| E13 | qwen3-embedding:0.6b | 1024 | text.jsonl+code.jsonl | 0.500 | 0.600 | 0.404 | 0.485 | - | - | yes |
| E15 | qwen3-embedding:0.6b | 768 | text.jsonl+code.jsonl | 0.500 | 0.600 | 0.452 | 0.521 | - | - | yes |
| E16 | qwen3-embedding:0.6b | 512 | text.jsonl+code.jsonl | 0.500 | 0.600 | 0.504 | 0.615 | - | - | yes |

## entity

| label | model | dims | corpus | hit@3 | hit@5 | mrr | ndcg@10 | separation | bulk t/s | p50 ms | dominated |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | nomic-embed-text | 768 | code.jsonl+text.jsonl | 0.800 | 0.800 | 0.812 | 0.800 | 0.156 | 23.7 | 32.8 |  |
| E1 | qwen3-embedding:0.6b | 1024 | code.jsonl+text.jsonl | 0.700 | 0.700 | 0.450 | 0.532 | 0.225 | 14.8 | 44.3 |  |
| E2 | qwen3-embedding:0.6b | 1024 | code.jsonl+text.jsonl | 0.800 | 0.800 | 0.616 | 0.686 | 0.254 | 14.7 | 44.4 |  |
| E3 | embeddinggemma:300m | 768 | code.jsonl+text.jsonl | 0.900 | 0.900 | 0.804 | 0.826 | 0.213 | 23.3 | 34.9 |  |
| E4 | snowflake-arctic-embed2:568m | 1024 | code.jsonl+text.jsonl | 0.700 | 0.700 | 0.725 | 0.762 | 0.246 | 10.4 | 77.6 |  |
| E5 | nomic-embed-text | 768 | text-256.jsonl+code.jsonl | 0.800 | 0.800 | 0.759 | 0.763 | 0.156 | - | - |  |
| E6 | nomic-embed-text | 768 | text-512.jsonl+code.jsonl | 0.800 | 0.800 | 0.812 | 0.800 | 0.156 | - | - |  |
| E7 | nomic-embed-text | 768 | text-1024.jsonl+code.jsonl | 0.800 | 0.800 | 0.812 | 0.800 | 0.156 | - | - |  |
| E8 | qwen3-embedding:0.6b | 1024 | text-256.jsonl+code.jsonl | 0.800 | 0.800 | 0.564 | 0.647 | 0.254 | - | - |  |
| E9 | qwen3-embedding:0.6b | 1024 | text-512.jsonl+code.jsonl | 0.800 | 0.800 | 0.617 | 0.686 | 0.254 | - | - |  |
| E10 | qwen3-embedding:0.6b | 1024 | text-1024.jsonl+code.jsonl | 0.800 | 0.800 | 0.617 | 0.686 | 0.254 | - | - |  |
| E11 | embeddinggemma:300m | 768 | text.jsonl+code-noheader.jsonl | 0.900 | 0.900 | 0.804 | 0.826 | 0.213 | - | - |  |
| E12 | snowflake-arctic-embed2:568m | 1024 | text.jsonl+code-noheader.jsonl | 0.700 | 0.700 | 0.725 | 0.762 | 0.246 | - | - |  |
| E13 | qwen3-embedding:0.6b | 1024 | text.jsonl+code.jsonl | 0.800 | 0.800 | 0.616 | 0.686 | 0.254 | - | - |  |
| E15 | qwen3-embedding:0.6b | 768 | text.jsonl+code.jsonl | 0.800 | 0.800 | 0.567 | 0.649 | 0.248 | - | - | yes |
| E16 | qwen3-embedding:0.6b | 512 | text.jsonl+code.jsonl | 0.800 | 0.800 | 0.619 | 0.688 | 0.248 | - | - |  |
