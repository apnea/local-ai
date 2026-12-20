# SETUP — E12: E4 × `text.jsonl`

- run: 2026-12-20T23:53:29Z → 2026-12-20T23:57:51Z UTC (wall 262s, model load included)
- command: `measure-embeddings.py score --corpus corpora/text.jsonl --corpus corpora/code-noheader.jsonl --golden golden/golden-v1.json --embedder ollama --candidate E4 --dump vectors.jsonl`
- script: measure-embeddings.py @ f32b0ef (score path identical through 6a32b7c — the batch overlapped the time/report/from-dump builds; live-score behavior unchanged); ollama 0.40.19 (docker)
- config: {"model": "snowflake-arctic-embed2:568m", "base_url": "http://127.0.0.1:11434/v1", "dims": 1024, "query_prefix": null, "truncate": null}
- VRAM (nvidia-smi, before→after; prior embedder may still be resident — unload lag between runs): 5714→4738 MiB
- transport: /v1/embeddings, sub-batches of 256 texts (EMBED_BATCH_TEXTS), one query batch (30 texts, prefixed iff E2); timeout 600s per request
- corpus: text.jsonl 920 units (sha256 645843f7b7bb) + code-noheader.jsonl 915 units (sha256 f140b7f1af69); golden ratified golden-v1.json (sha256 3ef299d0a109)
- context caveat: sweep arms bound units at ≤1024 words (≈1.3–1.9k BPE tokens), under 2k-ctx on all five candidates; the caveat still applies to parent-chunk records (bake-off tickets 06/07; code units keep their headers)
- dump: `vectors.jsonl` (schema vectors/1) — 1835 corpus rows + 30 query rows, native 1024-dim, sha256 9ea078fb7cc8; persisted per operator decision 2026-12-21 so ticket 09 re-scores with no re-embedding
- note: code header-strip arm on E4; the headers-included
  side is E4's bake-off record on code.jsonl (no new run).
- record: results.json (schema results/1); scoring deterministic
