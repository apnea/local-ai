# SETUP — E15: E2 × parent `text.jsonl`+`code.jsonl` @ 768 (from-dump re-score)

- run: CPU-only re-score from E13's dump (no embedder, no ollama, seconds)
- command: `measure-embeddings.py score --corpus corpora/text.jsonl --corpus corpora/code.jsonl --golden golden/golden-v1.json --from-dump runs/20261221T003257Z-E13/vectors.jsonl --truncate-dims 768`
- script: measure-embeddings.py @ 15b4f40
- config: {"model": "qwen3-embedding:0.6b", "base_url": "http://127.0.0.1:11434/v1", "dims": 1024, "query_prefix": "Instruct: Given a user query, retrieve relevant passages that answer the query\nQuery: ", "truncate": 768} — client-side MRL truncation to first 768 components + renormalization (shared `truncate_renorm` with the live embedder)
- provenance: dump corpus/golden sha256s checked against the scored files by `--from-dump`; dump sha256 190fc086c85b
- sanity vs native (ticket 09 AC): (a) the same dump at native width reproduces E13's metrics byte-identically; (b) geometric agreement — mean cosine(truncated, native) = 0.8757 (min 0.8324) over all 1835 corpus vectors; truncation genuinely moves the geometry, and the score deltas below are that effect, not noise
- record: results.json (schema results/1)
