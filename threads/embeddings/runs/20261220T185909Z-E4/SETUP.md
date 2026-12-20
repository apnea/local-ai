# SETUP — E4: snowflake-arctic-embed2:568m

- run: 2026-12-20T19:56:35Z → 2026-12-20T20:00:52Z UTC (wall 257s, model load included)
- command: `measure-embeddings.py score --corpora code.jsonl + text.jsonl --golden golden/golden-v1.json --embedder ollama --candidate E4`
- script: measure-embeddings.py @ d09ac79; ollama 0.40.19 (docker), model id 5de93a84837d
- config: {"model": "snowflake-arctic-embed2:568m", "base_url": "http://127.0.0.1:11434/v1", "dims": 1024, "query_prefix": null, "truncate": null}
- VRAM (nvidia-smi, before→after, lived-in desktop; residual models may be resident — unload lag between runs, all placements 100% GPU): 5181→3519 MiB
- transport: /v1/embeddings, sub-batches of 256 texts (EMBED_BATCH_TEXTS), one query batch (30 texts, prefixed iff E2); timeout 600s per request
- corpus: code.jsonl 915 + text.jsonl 920 units = 1,835 texts (sha256 e53e694b02f7, 645843f7b7bb); golden ratified golden-v1.json (sha256 3ef299d0a109)
- context caveat: per-model default ctx (2k for nomic/gemma, 8k/32k otherwise); corpora's longest unit 7.6k chars (~2k tokens), 8 units >6k chars — possible truncation on 2k-ctx candidates, equal texts across candidates (see log)
- note: Variant pre-verified as arctic-embed-l-v2.0 (568M/1024d/8192ctx; see preflight entry). Runs vanilla — no query prefix — per the five-config spec; the card's own 'query: ' prefix arm is a possible follow-up, not part of this bake-off.
- record: results.json (schema results/1); scoring deterministic — this is one run per config, not a 3-run matrix (that discipline is ticket 07's timing runs)
