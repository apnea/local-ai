# SETUP — E4-time: bulk + latency timing (snowflake-arctic-embed2:568m)

- run: started 2026-12-21T00:21:25Z UTC (protocol wall ≈ 4 min per candidate; next candidate started after an unload gap)
- command: `measure-embeddings.py time --embedder ollama --candidate E4 --corpus corpora/text.jsonl --bulk-texts 1000 --bulk-request-texts 32 --bulk-concurrency 16 32 --bulk-runs 3 --latency-concurrency 1 4 8 --latency-samples 48 --out-dir runs/20261221T002125Z-E4-time`
- script: measure-embeddings.py @ 6a32b7c; ollama 0.40.19 (docker)
- config: model snowflake-arctic-embed2:568m, native dims 1024; bulk = 920 sampled units (stride 1 of 920) as documents, 32 texts/request, in-flight requests 16 and 32, three runs per level; latency = single-text query-role requests (query prefix applied iff E2), 48 samples per level; one warmup embed per run, discarded; VRAM/RAM sampled every 2s (nvidia-smi + /proc/meminfo)
- placement: all models stopped before the run (placement is load-time-only); after the run: `snowflake-arctic-embed2:568m    5de93a84837d    689 MB    100% GPU     8192       llamacpp    4 minutes from now`
- VRAM before run: 2727 MiB (lived-in desktop baseline); corpus: text.jsonl 920 units, sha256 645843f7b7bb
- records: timing.json (summary = stdout), bulk-c<N>-r<M>.json x6 (raw wall, texts/s, tokens/s from engine usage, peak VRAM/RAM), latency-c<N>.json x3 (raw per-request latencies, p50/p95 nearest-rank)
- note: bulk tokens/sec comes from ollama-reported prompt tokens (delta across the run); the stub never reports usage, ollama always does
