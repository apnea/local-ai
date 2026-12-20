# SETUP — E9: E2 × `text-512.jsonl`

- run: 2026-12-20T23:45:21Z → 2026-12-20T23:48:28Z UTC (wall 187s, model load included)
- command: `measure-embeddings.py score --corpus corpora/text-512.jsonl --corpus corpora/code.jsonl --golden golden/golden-v1.json --embedder ollama --candidate E2 --dump vectors.jsonl`
- script: measure-embeddings.py @ f32b0ef (score path identical through 6a32b7c — the batch overlapped the time/report/from-dump builds; live-score behavior unchanged); ollama 0.40.19 (docker)
- config: {"model": "qwen3-embedding:0.6b", "base_url": "http://127.0.0.1:11434/v1", "dims": 1024, "query_prefix": "Instruct: Given a user query, retrieve relevant passages that answer the query\nQuery: ", "truncate": null}
- VRAM (nvidia-smi, before→after; prior embedder may still be resident — unload lag between runs): 4932→4942 MiB
- transport: /v1/embeddings, sub-batches of 256 texts (EMBED_BATCH_TEXTS), one query batch (30 texts, prefixed iff E2); timeout 600s per request
- corpus: text-512.jsonl 954 units (sha256 d337d5552656) + code.jsonl 915 units (sha256 e53e694b02f7); golden ratified golden-v1.json (sha256 3ef299d0a109)
- context caveat: sweep arms bound units at ≤1024 words (≈1.3–1.9k BPE tokens), under 2k-ctx on all five candidates; the caveat still applies to parent-chunk records (bake-off tickets 06/07; code units keep their headers)
- dump: `vectors.jsonl` (schema vectors/1) — 1869 corpus rows + 30 query rows, native 1024-dim, sha256 bbb9d04b39c8; persisted per operator decision 2026-12-21 so ticket 09 re-scores with no re-embedding
- note: E2 arm of the text window sweep (512-word windows);
  its native-width dump supplies ticket 09's code-workload
  vectors too (code.jsonl embedded alongside).
- record: results.json (schema results/1); scoring deterministic
