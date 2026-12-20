# embeddings — experiment log

The canonical record of this thread: provenance of every run, verdicts, current
findings. Newest work at the bottom. Run dumps live in `runs/<UTC>-<label>/` with a
`SETUP.md` each (machine-written by the runner where possible).

Question: which local embedding model, chunking, and vector dimension actually
improves retrieval for the two real consumers — the codebase indexer and
GraphRAG-style knowledge/ontology apps — on this box (GTX 1070 8GB, ollama serving,
phase 1)?

Spec: GitHub issue #2 (apnea/local-ai); tickets #3–#12. Canonical research:
`surveys/embedding-serving.md` §5. Corpus sources (read-only, frozen): the
codebase-index plugin's SQLite — code corpus `cosmic-ext-applet-minimon` (Rust
chunks), text/entity corpus `local-ai` (embedded units). Scoring is deterministic
(Hit@K / MRR / nDCG@10 from cosine similarity; cosine separation for entity pairs)
— no LLM-as-judge. Any run that loads models needs the operator's explicit go
(GO-gate tickets 06/07/08/09).

Measure: `measure-embeddings.py` — subcommands `corpus` (export from plugin store),
`score` (metrics over a corpus + golden set), `time` (bulk + latency),
`report` (Pareto table). One external seam: this CLI. One internal, test-only seam:
the embedder interface `embed(texts) → vectors` (ollama `/v1/embeddings` client in
production, deterministic stub in tests; test path has no ollama, no VRAM, no
network).

## Label registry

Labels are claimed here before use; the run dir + SETUP.md carry the specifics.

| label | status | what it is |
|---|---|---|
| E0 | planned | baseline: **nomic-embed-text** via ollama — the stack being replaced, measured per the reference rule |
| E1 | planned | candidate: **Qwen3-Embedding-0.6B**, no query instruction |
| E2 | planned | candidate: **Qwen3-Embedding-0.6B**, client-side query instruction (prefix discipline arm) |
| E3 | planned | candidate: **EmbeddingGemma-300M** |
| E4 | planned | candidate: **snowflake-arctic-embed2:568M** (variant verified at preflight before scoring) |
| E5+ | unclaimed | config variants from the chunk sweep and dimension sweep (tickets 08/09); timing runs reuse E0–E4 (the label names the config, not the run) |

## Iteration matrix

| Step | Change | Status |
|---|---|---|
| E0–E4 | model bake-off, per-workload scores (tickets 06) | planned — GO gate |
| E0–E4 | timing: bulk throughput (3 runs/config) + query latency p50/p95 at concurrency 1/4/8 (ticket 07) | planned — GO gate |
| E-top2 | chunk-size sweep (ticket 08) | planned — GO gate |
| E-winner | dimension sweep: MRL truncation 1024→768/512 + renormalization (ticket 09) | planned — GO gate |
| — | Pareto report + per-workload verdict (ticket 10) | planned |

## Results

_(none yet for scoring — scaffold: ticket #03. The `score` subcommand runs
end-to-end on the bundled fixtures (`fixtures/`) with the stub embedder; the
results-record schema it emits is `results/1`: embedder + dims, corpus/golden
provenance (repo-relative path + sha256 + ratification flag), per-workload
metrics, held-out subset metrics. No blended block: per-workload scores are the
decision surface, per the spec's user story 7.)_

- **Corpus export (ticket 02, GitHub issue #4)** — done. The `corpus`
  subcommand harvests a plugin store and freezes it as `corpus-jsonl/1`:
  a provenance line (source db, store schema version, embedder config, store
  index times, counts), then one line per distinct content hash with the
  plugin's embedded text verbatim (metadata headers included) plus file path,
  node type, name, language, line span.
  Read-only discipline: stores with `-wal`/`-shm` sidecars are byte-copied to
  a private snapshot which is opened `mode=ro`, so sqlite never touches the
  live files (a bare `mode=ro` reader was measured bumping `-shm` mtime via
  wal-index read-marks; `immutable=1` was measured dropping un-checkpointed
  wal content and rejected). Verified: all six live db/-shm/-wal files across
  both stores unchanged (mtime + size) across exports; harvest times come from
  the store (`index.createdAt`, max embedding `created_at`), never the wall
  clock, and re-runs are byte-identical.
  Frozen corpora (2026-12-20, committed):
  `corpora/code.jsonl` — minimon, `--language rust`: 915 units (917 chunk
  rows); `corpora/text.jsonl` — local-ai, all languages: 920 units (1109
  chunk rows). Regenerate with:
  `measure-embeddings.py corpus --db ~/src/cosmic-ext-applet-minimon/.opencode/index/codebase.db --workload code --language rust --out threads/embeddings/corpora/code.jsonl`
  `measure-embeddings.py corpus --db .opencode/index/codebase.db --workload text --out threads/embeddings/corpora/text.jsonl`
  Idempotency is per store state: the local-ai store is live (885 units at
  spec time → 920 today), so the text corpus is a point-in-time freeze; a
  store that changed legitimately exports differently.

Open items carried into the next tickets:

- Golden set schema is drafted here (`golden/1`: workload, query, relevant best-first,
  hard_negatives for entity items, held_out flag); ticket 03 drafts the real set,
  ticket 05 ratifies it.
- Exact "cosine separation" definition for entity pairs is fixed by the scorer:
  mean over entity golden items of (mean cos to relevant − mean cos to hard
  negatives). Revisit against real corpora if it proves uninformative.
- Arctic variant check (tag vs HF card) still outstanding — preflight before E4.
- The scorer still reads `corpus/1` JSON docs, not `corpus-jsonl/1`; converting
  the frozen corpora (or teaching the scorer to read JSONL) lands with the
  first real-corpus scoring. Golden-set drafting (ticket 03) uses the content
  hashes in `corpora/*.jsonl` as its corpus id space.
