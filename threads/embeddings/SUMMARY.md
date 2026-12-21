# embeddings thread — results summary

Steering note: this is the plain-language summary, ~500 words, written
STE-leaning. The canonical record is `experiment-log.md`; the Pareto tables
live in `report.md`.

## Purpose

This thread asked which local embedding model, chunk size, and vector
dimension gives the best retrieval on this machine. The two consumers are the
codebase indexer and GraphRAG-style apps. The hardware is one GTX 1070 with
8 GB VRAM. Ollama served every model. The old stack, nomic-embed-text through
ollama, was the baseline. The thread measured it, because no replacement is
valid without a measurement of the thing it replaces.

## Method

The codebase-index plugin store gave two frozen corpora: 915 code units from
a Rust project and 920 text units from this repo. A 30-item golden set drives
the metrics: Hit@3, Hit@5, MRR, nDCG@10, and a cosine separation score for
entity pairs. The operator ratified every label. Five configs ran: nomic,
Qwen3-Embedding 0.6B with and without a query instruction, EmbeddingGemma
300M, and snowflake-arctic-embed2 568M. Every score came from cosine math.
No model judged quality.

## Bake-off

No config wins everywhere. Text: nomic and Qwen3-plus-instruction tie
(MRR 0.787 vs 0.801; nDCG favors nomic). Code: EmbeddingGemma wins by a wide
margin, MRR 0.645; the baseline is worst at 0.280. Entity: nomic and gemma
rank best; nomic has the worst separation (0.156). That is the
surface-matching failure mode the separation metric exists to catch.

## Chunk sweep

Fixed windows of 256 words hurt text retrieval on both top configs. Windows
of 512 and 1024 match the parent chunks. Stripping the metadata header from
code chunks costs gemma points and gives arctic nothing. The plugin's own
chunking stayed better than every tested alternative. Keep it.

## Timing

Bulk throughput does not rise when client concurrency goes from 16 to 32.
The median moved less than 1% on every config. Latency grows in line with
queue depth: p50 multiplies by 4 at concurrency 4 and by 7.5 at 8. No
collapse. No tail explosion. Token rates: nomic 10.6k/s, gemma 9.0k/s,
Qwen3 5.2k/s, arctic 4.1k/s. Ollama's own batching is the limit, and it is a
stable limit.

## Dimension sweep

Qwen3 vectors shrank client-side from 1024 to 768 and 512 dims, with
renormalization. One model pass supplied all three scores. Truncation hurt
text (MRR 0.801 to 0.751 to 0.715) and helped code (0.404 to 0.452 to 0.504).
Entity held stable. Keep native 1024 for text. If a code consumer must use
Qwen3, use 512.

## Triggers

Two follow-up triggers were on the spec. Both dismissed. Papr, a code
specialist: its condition was "Qwen3 fails to clearly beat the baseline".
Qwen3 beat it clearly, so the condition never fired. A dedicated serving
engine: measured queueing was stable, so no evidence demands a new engine.

## Verdict

Use one model per workload. Nomic for text. EmbeddingGemma 300M for code and
entity. Native dims. Keep the plugin's chunks, headers included. Serve
through ollama as before. The largest gain is code: MRR rose from 0.280 to
0.645, at equal speed. A GraphRAG app that weights separation over rank can
pick Qwen3 instead. The thread is closed. The experiment log holds the full
record; report.md holds the Pareto tables.
