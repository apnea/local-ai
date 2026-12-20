# SETUP — E7: E0 × `text-1024.jsonl`

- run: 2026-12-20T23:40:31Z → 2026-12-20T23:42:26Z UTC (wall 115s, model load included)
- command: `measure-embeddings.py score --corpus corpora/text-1024.jsonl --corpus corpora/code.jsonl --golden golden/golden-v1.json --embedder ollama --candidate E0 --dump vectors.jsonl`
- script: measure-embeddings.py @ f32b0ef (score path identical through 6a32b7c — the batch overlapped the time/report/from-dump builds; live-score behavior unchanged); ollama 0.40.19 (docker)
- config: {"model": "nomic-embed-text", "base_url": "http://127.0.0.1:11434/v1", "dims": 768, "query_prefix": null, "truncate": null}
- VRAM (nvidia-smi, before→after; prior embedder may still be resident — unload lag between runs): 3184→3186 MiB
- transport: /v1/embeddings, sub-batches of 256 texts (EMBED_BATCH_TEXTS), one query batch (30 texts, prefixed iff E2); timeout 600s per request
- corpus: text-1024.jsonl 920 units (sha256 e31b23a61875) + code.jsonl 915 units (sha256 e53e694b02f7); golden ratified golden-v1.json (sha256 3ef299d0a109)
- context caveat: sweep arms bound units at ≤1024 words (≈1.3–1.9k BPE tokens), under 2k-ctx on all five candidates; the caveat still applies to parent-chunk records (bake-off tickets 06/07; code units keep their headers)
- dump: `vectors.jsonl` (schema vectors/1) — 1835 corpus rows + 30 query rows, native 768-dim, sha256 9c03d46d9b6c; persisted per operator decision 2026-12-21 so ticket 09 re-scores with no re-embedding
- note: text-1024 is the boundary arm, not a chunk-size arm:
  no unit exceeds 946 words, so it splits nothing and scores
  parent-like — do not read it as chunk-size evidence (log).
- record: results.json (schema results/1); scoring deterministic
