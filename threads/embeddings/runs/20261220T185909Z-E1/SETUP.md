# SETUP — E1: qwen3-embedding:0.6b

- run: 2026-12-20T19:46:10Z → 2026-12-20T19:49:02Z UTC (wall 172s, model load included)
- command: `measure-embeddings.py score --corpora code.jsonl + text.jsonl --golden golden/golden-v1.json --embedder ollama --candidate E1`
- script: measure-embeddings.py @ d09ac79; ollama 0.40.19 (docker), model id ac6da0dfba84
- config: {"model": "qwen3-embedding:0.6b", "base_url": "http://127.0.0.1:11434/v1", "dims": 1024, "query_prefix": null, "truncate": null}
- VRAM (nvidia-smi, before→after, lived-in desktop; residual models may be resident — unload lag between runs, all placements 100% GPU): 2726→4449 MiB
- transport: /v1/embeddings, sub-batches of 256 texts (EMBED_BATCH_TEXTS), one query batch (30 texts, prefixed iff E2); timeout 600s per request
- corpus: code.jsonl 915 + text.jsonl 920 units = 1,835 texts (sha256 e53e694b02f7, 645843f7b7bb); golden ratified golden-v1.json (sha256 3ef299d0a109)
- context caveat: per-model default ctx (2k for nomic/gemma, 8k/32k otherwise); corpora's longest unit 7.6k chars (~2k tokens), 8 units >6k chars — possible truncation on 2k-ctx candidates, equal texts across candidates (see log)
- note: Two earlier attempts of this run failed (ollama tokenizer-service connection reset ~2m50s into a single 1,835-text request on a cold runner, 2026-12-20 ~19:04 and ~19:13); superseded by this batched run. See experiment-log ticket 06 entry.
- record: results.json (schema results/1); scoring deterministic — this is one run per config, not a 3-run matrix (that discipline is ticket 07's timing runs)
