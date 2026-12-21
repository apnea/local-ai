# SETUP — E13: E2 (qwen3-embedding:0.6b, instruction-prefixed) × parent `text.jsonl`+`code.jsonl`, native 1024

- run: 2026-12-21T00:32:57Z start (wall ≈ 165s incl. model load; placement 100% GPU, all models stopped first)
- command: `measure-embeddings.py score --corpus corpora/text.jsonl --corpus corpora/code.jsonl --golden golden/golden-v1.json --embedder ollama --candidate E2 --dump vectors.jsonl`
- script: measure-embeddings.py @ 15b4f40; ollama 0.40.19 (docker); VRAM before run 2727 MiB
- config: {"model": "qwen3-embedding:0.6b", "base_url": "http://127.0.0.1:11434/v1", "dims": 1024, "query_prefix": "Instruct: Given a user query, retrieve relevant passages that answer the query\nQuery: ", "truncate": null}
- corpus: text.jsonl 920 units (sha256 645843f7b7bb) + code.jsonl 915 units (sha256 e53e694b02f7); golden ratified golden-v1.json (sha256 3ef299d0a109)
- dump: `vectors.jsonl` (schema vectors/1) — 0 corpus rows + 0 query rows, native 1024-dim, sha256 190fc086c85b; the single model-loading run of ticket 09
- note: this is the ticket 09 base record (E2's winning config = the plugin's own parent chunking). Its metrics are byte-identical to the bake-off E2 row — the from-dump machinery and five-days-later serving agree exactly.
- record: results.json (schema results/1)
