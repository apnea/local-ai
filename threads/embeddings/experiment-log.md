# embeddings — experiment log

Canonical thread record; newest at the bottom; entries are tables/bullets (prose
lives in git history). Run dumps: `runs/<UTC>-<label>/` + `SETUP.md` each.

Question: which local embedding model, chunking, and vector dimension actually
improves retrieval for the two real consumers — the codebase indexer and
GraphRAG-style apps — on this box (GTX 1070 8GB, ollama serving, phase 1)?

Spec: GitHub issue #2; tickets #3–#12. Research: `surveys/embedding-serving.md` §5.
Scoring deterministic (Hit@K / MRR / nDCG@10 + entity cosine separation, no
LLM-judge). Runs that load models are GO-gated (tickets 06/07/08/09).
Measure: `measure-embeddings.py` — `corpus` / `score` / `time` / `report`.
Seams: external = this CLI; internal = `embed(texts, query=False) → vectors`
(ollama `/v1/embeddings` client in production, stub in tests; test path: no
ollama, no VRAM, no network).

## Label registry

| label | status | what it is |
|---|---|---|
| E0 | run 2026-12-20 | baseline: **nomic-embed-text** — the stack being replaced, measured per the reference rule |
| E1 | run 2026-12-20 | candidate: **Qwen3-Embedding-0.6B**, no query instruction |
| E2 | run 2026-12-20 | candidate: **Qwen3-Embedding-0.6B**, client-side query instruction (prefix arm) |
| E3 | run 2026-12-20 | candidate: **EmbeddingGemma-300M** |
| E4 | run 2026-12-20 | candidate: **snowflake-arctic-embed2:568M** (variant verified at preflight) |
| E5 | claimed 2026-12-21 | E0 (nomic) × `text-256` |
| E6 | claimed 2026-12-21 | E0 (nomic) × `text-512` |
| E7 | claimed 2026-12-21 | E0 (nomic) × `text-1024` (boundary arm, scores parent-like) |
| E8 | claimed 2026-12-21 | E2 (qwen3+instr) × `text-256` |
| E9 | claimed 2026-12-21 | E2 (qwen3+instr) × `text-512` |
| E10 | claimed 2026-12-21 | E2 (qwen3+instr) × `text-1024` (boundary arm, scores parent-like) |
| E11 | claimed 2026-12-21 | E3 (gemma) × `code-noheader` (headers-included comparison = E3's bake-off record) |
| E12 | claimed 2026-12-21 | E4 (arctic) × `code-noheader` (headers-included comparison = E4's bake-off record) |
| E13 | claimed 2026-12-21 | E2 (qwen3+instr) × `code.jsonl` parent @1024 native (ticket 09's code base record) |
| E14+ | unclaimed | spare (kept free). Ticket 09 dimension arms claimed 2026-12-21: E15 = E2 × parent `text.jsonl`+`code.jsonl` @768 (from-dump re-score of E13), E16 = same @512. Timing reuses E0–E4 (label = config, not run) |

## Iteration matrix

| Step | Change | Status |
|---|---|---|
| E0–E4 | model bake-off, per-workload scores (ticket 06) | done 2026-12-20 |
| E5–E12 | chunk sweep on top-2 configs (ticket 08) | done 2026-12-21 |
| E0–E4 | timing: bulk throughput (3 runs/config) + latency p50/p95 at concurrency 1/4/8 (ticket 07) | done 2026-12-21 |
| E13/E15/E16 | dimension sweep: MRL truncation 1024→768/512 + renorm (ticket 09) | done 2026-12-21 |
| — | Pareto report + per-workload verdict (ticket 10) | done 2026-12-21 — thread closed |

## Results

`results/1` record = embedder + dims + params, corpus/golden provenance
(repo-relative paths, sha256s, ratification), per-workload metrics, held-out
subset. No blended block — per-workload is the decision surface (story 7).

- **Corpus export (ticket 02, #4)** — done. `corpus` freezes a plugin store
  read-only as `corpus-jsonl/1` (provenance line, then one line per distinct
  content hash: text verbatim + file/node/line metadata). Read-only discipline:
  live stores byte-copied to a snapshot opened `mode=ro` (bare `mode=ro` was
  measured bumping `-shm` mtime via wal-index read-marks; `immutable=1` was
  measured dropping un-checkpointed wal content — both rejected); store times
  only, never wall clock; re-runs byte-identical; all six live db/-shm/-wal
  files verified unchanged across exports.
  Frozen: `corpora/code.jsonl` 915 units (minimon, `--language rust`, 917 chunk
  rows); `corpora/text.jsonl` 920 units (local-ai, 1109 chunk rows;
  point-in-time freeze of a live store). Regenerate:
  `measure-embeddings.py corpus --db ~/src/cosmic-ext-applet-minimon/.opencode/index/codebase.db --workload code --language rust --out threads/embeddings/corpora/code.jsonl`
  `measure-embeddings.py corpus --db .opencode/index/codebase.db --workload text --out threads/embeddings/corpora/text.jsonl`

- **Golden set draft (ticket 03, #5)** — done. `golden/golden-v1.json`: 30 items
  (10 text / 10 code / 10 entity), every 5th `held_out` (t5 t10 c5 c10 e5 e10),
  entity items carry sibling hard negatives (harness tasks ×3, coffee docs ×3,
  lesson shapes ×2, serve scripts ×2, thread READMEs ×2 — measurement scripts
  pair corrected at ratification, see ticket 05). Scorer changes (TDD): explicit
  bool `ratified` required; reads `corpus-jsonl/1`; repeatable `--corpus` with
  loud cross-file duplicate ids; entity pool = text units + entity-stamped
  (without it, entity metrics were structurally 0.0 on the real corpora —
  ticket 06 note: entity ranks over ~920 text units, not comparable to
  text/code pool sizes); loud on unknown ids / unexpected records / bad types.
  Stub seam-check (pre-ratification): text mrr 0.303, code 0.293, entity 0.543,
  separation 0.161. Caveat: golden ids bind to the corpus freezes by content
  hash — a re-export that changes a referenced hash fails loudly (by design).

- **Ollama embedder client (ticket 04, #6)** — done (fixture-tested; live run
  deferred to the ticket 06 gate). `OllamaEmbedder` behind the seam:
  per-candidate config `OLLAMA_CANDIDATES` (E0–E4: model tag, expected dims,
  base URL); vectors L2-normalized, assembled by response index;
  `score --embedder ollama --candidate E2`; `--truncate-dims N` = client-side
  MRL truncation + renorm (ticket 09 mechanism). Query role on the seam
  (`embed(texts, query=False)`); E2 prefix = Qwen3 card template
  `Instruct: {task}\nQuery: {query}`, queries only, documents unprefixed;
  body is the harness's generic-retrieval choice (card prescribes
  task-tailored bodies). Loud on: count/index/shape mismatches (with sub-batch
  slice), measured-vs-configured width disagreement (variant preflight),
  truncation past served width, zero/non-finite vectors. Transport loud on
  HTTP/OSError/non-JSON. 38 fixture tests, injected transport, hand-derived
  vector literals; fixture responses are synthetic but response-shaped (live
  recording would be a gated run).
  See also ticket 06: client-side sub-batching added there (EMBED_BATCH_TEXTS=256).

- **Ratification (ticket 05, #7)** — done 2026-12-20. `ratified: true`;
  agent-drafted (03) → agent-audited (29/30 labels confirmed vs frozen unit
  texts; held-out/workload-stamp/pairing checks clean) → operator adjudicated
  the flags. Corrections: e9 negatives += `b50089236e67318d` (inkling measure
  script, the true sibling; guard fragment retained — ticket-03 claim "two
  measurement scripts" struck through as unmeetable: only one such header
  chunk exists in the corpus); t10 stays single-relevant; e7/e8/e10 keep
  family-complete single negatives; held-out locked. Scaffold:
  `make-review-sheet.py` → `golden/review-sheet.md` (review copy; sheet
  ratification state always mirrors the golden file).
  Ratified stub seam-check: text mrr 0.303, code 0.293, entity 0.543,
  separation 0.1589 (e9's negative), held-out mrr 0.444.

- **Bake-off preflight + GO (ticket 06, #8)** — 2026-12-20. Ollama 0.40.19;
  all five candidates in store; no Strata containers; no models loaded; VRAM
  baseline 2752/8192 MiB. Arctic variant VERIFIED: tag `568m` =
  `snowflake-arctic-embed-l-v2.0` (ollama show: 566.70M/1024d/8192ctx/F16 ≈ HF
  card 568M/1024d/8192ctx, MRL floor 256) — not m-v2.0 (305M/768); open item
  closed. Card note: arctic's own harness prefixes queries (`query: `) — E4
  runs vanilla per the five-config spec; prefix arm is a possible E5+ config.
  Serving caveat: per-model default ctx — longest unit 7.6k chars (~2k tokens,
  8 units >6k) may truncate on 2k-ctx models (nomic/gemma), not on
  qwen3/arctic; equal texts across candidates; chunk sweep (08) revisits.
  Operator GO recorded in the preflight entry, committed (fc4b037) before any
  model-loading run.

- **Bake-off results (ticket 06, #8)** — scored 2026-12-20; runs in
  `runs/20261220T185909Z-E0..E4/` (results/1 + SETUP.md; one deterministic run
  per config — the 3-run matrix is ticket 07's discipline). Wall incl. model
  load: E0 106s, E1 172s, E2 175s, E3 119s, E4 257s.

  | workload | metric | E0 nomic | E1 qwen3 | E2 qwen3+instr | E3 gemma300m | E4 arctic |
  |---|---|---|---|---|---|---|
  | text | hit@3 | 0.90 | 0.80 | 0.90 | 0.80 | 0.60 |
  | text | hit@5 | 0.90 | 0.90 | 0.90 | 0.80 | 0.60 |
  | text | mrr | 0.787 | 0.759 | 0.801 | 0.617 | 0.530 |
  | text | ndcg@10 | 0.816 | 0.764 | 0.797 | 0.663 | 0.493 |
  | code | hit@3 | 0.30 | 0.40 | 0.50 | 0.70 | 0.50 |
  | code | hit@5 | 0.40 | 0.70 | 0.60 | 0.90 | 0.70 |
  | code | mrr | 0.280 | 0.424 | 0.404 | 0.645 | 0.539 |
  | code | ndcg@10 | 0.364 | 0.504 | 0.485 | 0.730 | 0.645 |
  | entity | hit@3 | 0.80 | 0.70 | 0.80 | 0.90 | 0.70 |
  | entity | hit@5 | 0.80 | 0.70 | 0.80 | 0.90 | 0.70 |
  | entity | mrr | 0.812 | 0.450 | 0.616 | 0.804 | 0.725 |
  | entity | ndcg@10 | 0.800 | 0.532 | 0.686 | 0.826 | 0.762 |
  | entity | separation | 0.156 | 0.225 | 0.254 | 0.213 | 0.246 |
  | held-out (n=6) | mrr | 0.444 | 0.333 | 0.387 | 0.630 | 0.548 |

  Observations (formal Pareto verdict = ticket 10): no single model dominates.
  Text: near-tie E2 (0.801) vs baseline E0 (0.787). Code: E3 by a wide margin
  (0.645 vs E4 0.539, rest ≤0.50; E0 worst — the replaced stack is the worst
  code retriever). Entity: MRR favors E0 ≈ E3, but E0's separation is worst
  (0.156) — surface matching, the failure mode separation exists to catch;
  E2/E4 separate best. Held-out (n=6, indicative): E3 > E4 > E0 > E2 > E1.
  Prefix A/B (E1→E2): helps text (+0.042 mrr) and entity (+0.166 mrr, +0.029
  sep), costs a little code (−0.020 mrr, hit@5 −0.10).

  Transport finding: ollama 0.40.19 tokenizer resets on a single ~1,835-text
  request when the runner is cold (twice, ~2m50s, HTTP 400); client now
  sub-batches 256 texts/request (`EMBED_BATCH_TEXTS`, d09ac79).
  Batch-independence verified: E0 batched ≡ earlier single-request record
  (`results-onebatch.json`). Promoted to docs/operations.md (Serving gotchas)
  2026-12-20 — early, it bit ticket 06 twice before diagnosis.

- **Chunk-sweep design decision (ticket 08, #10)** — decided 2026-12-20;
  open item closed: client-side derivation from the frozen corpora. The
  plugin store is untouched and stays the owner of the original chunking
  (the spec builds no new chunker); a plugin re-index would rebind golden
  ids to new content hashes and reopen ratification (05). New `variants`
  subcommand (TDD, `tests/test_variants.py`, 17 tests):
  `--window N` fixed-window splitter (text corpora) and `--strip-header`
  (code corpora); wrong-workload parents, both/neither transforms, wordless
  units and ambiguous header shapes fail loudly; re-runs byte-identical.
  Token proxy: 1 whitespace-word = 1 token, recorded in provenance — BPE
  averages ~1.3 tokens/word; the sweep compares sizes relatively, so the
  proxy only has to be monotonic. Variant ids = sha256 of the derived text
  (16 hex, parent convention); units carry `parent_id` +
  `window_index`/`stripped_header`; provenance carries parent path + sha256
  + counts; schema corpus-jsonl/1, so `score` consumes variants unchanged.
  Header rule (strip target) validated over all 1,835 frozen units — every
  unit matches, zero ambiguous, zero false positives; Purpose line absent in
  127 code / 10 text units (2-line headers), handled.
  Exports frozen (`corpora/`): `text-256` 1065 units (1112 rows), `text-512`
  954 (954; 34 units >512 words, max 946 — hence none split at 1024:
  `text-1024` 920/920), `code-noheader` 915 (915). `text-1024` is a boundary
  arm, not a chunk-size arm: with no unit over 946 words it splits nothing
  (76 windows differ from their parent only by edge-whitespace trim) and
  will score parent-like — do not read it as evidence about chunk size.
  Sweep arms bound units at ≤1024 words (≈1.3–1.9k BPE tokens, word- vs
  char-based estimates) — under 2k-ctx on both, so the caveat shrinks for
  those arms. Golden relevance mapping (pre-gate, done 2026-12-21):
  scorer-side containment — a golden id missing from the corpus resolves
  through the derived units' `parent_id` (golden parent order,
  window_index ascending within a parent); derived units inherit their
  parent's grade (tied nDCG grades — a parent's windows are equally
  relevant; direct refs keep positional grades, so parent-corpus records
  are unchanged); `hard_negatives` expand the same way; `held_out` travels
  with the item; the results record gains a `golden_mapping` block (rule,
  items_mapped, refs_expanded) only when expansion happened; the ratified
  golden file itself is never rewritten. Unresolvable ids still fail
  loudly. Tests: `test_score.py` `ScoreVariantMapping` (6, worked example
  with hash-order-independent tied-vs-positional nDCG discrimination).
  Ticket-08 scoring picks (from the bake-off): text arms on E2/E0, code
  arms on E3/E4.

- **Sweep preflight + GO (tickets 08/07/09, #10/#9/#11)** — 2026-12-21, AFK
  session. Ollama 0.40.19 up (container); all five candidate configs' models in
  store (nomic-embed-text, qwen3-embedding:0.6b, embeddinggemma:300m,
  snowflake-arctic-embed2:568m); nothing loaded (`ollama ps` empty); VRAM
  baseline 2744/8192 MiB; no Strata containers running. Operator decisions
  recorded: (1) words-as-token proxy for ticket 08's arms BLESSED
  (2026-12-21); (2) vector dumps persisted during ticket 08's embedding passes
  so ticket 09 re-scores them with no re-embedding (schema `vectors/1`:
  native-width vectors per corpus id, deduped, + per golden query id with the
  query role; written by `score --dump`, built test-first before any sweep
  run); (3) ticket 09 scope is Qwen3-only, per the ticket text. Operator GO
  given 2026-12-21 for every model-loading run in tickets 08/07/09 (ollama
  embed + scoring, timing, truncation re-scoring), in advance, for AFK
  execution. Ticket 08's code "headers included" side needs no new runs —
  it is E3/E4's bake-off records on `code.jsonl`. Ticket 09 winning-config
  note (2026-12-21, decided before the pass): the sweep showed E2's text
  arms at 512w/1024w score within ±0.004 nDCG of the parent row — the
  winning config for the dimension question is the plugin's own parent
  chunking (what the real consumer embeds). Ticket 08's dumps cover only
  the variant arms (no parent-text vectors — the bake-off predates dumps),
  so ticket 09 makes ONE native E2 pass over the parent corpora (E13,
  dumped) and re-scores every dimension arm from that dump. "No
  re-embedding" holds where it matters: no per-dimension embedding —
  768/512 are client-side truncations of E13's vectors.

- **Chunk-sweep results (ticket 08, #10)** — scored 2026-12-20→21; runs in
  `runs/20261220T233641Z-E5..E12/` (one deterministic run per config; GO =
  operator, 2026-12-21, recorded in the preflight entry). Text arms ride
  the unchanged `code.jsonl`, the code arm rides the unchanged `text.jsonl`
  (golden mapping expands onto derived units — see the design entry).
  Native-width vector dumps (`vectors.jsonl`, schema vectors/1) persisted
  in every run dir per operator decision (2).

  | arm | workload | hit@3 | hit@5 | mrr | nDCG@10 | parent (bake-off) |
  |---|---|---|---|---|---|---|
  | E5 = E0 × 256w | text | 0.80 | 0.90 | 0.728 | 0.683 | 0.90 / 0.90 / 0.787 / 0.816 |
  | E6 = E0 × 512w | text | 0.90 | 0.90 | 0.787 | 0.816 | identical, byte-for-byte |
  | E7 = E0 × 1024w | text | 0.90 | 0.90 | 0.787 | 0.816 | identical (boundary arm) |
  | E8 = E2 × 256w | text | 0.90 | 0.90 | 0.801 | 0.724 | 0.90 / 0.90 / 0.801 / 0.797 |
  | E9 = E2 × 512w | text | 0.90 | 0.90 | 0.801 | 0.793 | ±0.004 nDCG |
  | E10 = E2 × 1024w | text | 0.90 | 0.90 | 0.801 | 0.795 | ±0.002 nDCG (boundary arm) |
  | E11 = E3 × noheader | code | 0.70 | 0.80 | 0.620 | 0.652 | 0.70 / 0.90 / 0.645 / 0.730 |
  | E12 = E4 × noheader | code | 0.50 | 0.50 | 0.536 | 0.536 | 0.50 / 0.70 / 0.539 / 0.645 |

  Entity rides the text corpus (entity mrr / separation): E5 0.759 / 0.156,
  E6 = E7 = parent 0.812 / 0.156, E8 0.564 / 0.254, E9 = E10 0.617 / 0.254
  (parents: E0 0.812 / 0.156, E2 0.617 / 0.254). Held-out (n=6):
  E5 0.440, E6 = E7 0.444, E8 0.384, E9 = E10 0.387, E11 0.672,
  E12 0.552 (parents 0.444 / 0.387 / 0.630 / 0.548).

  Observations:
  - **256-word windows hurt text retrieval on both configs** (E0 mrr
    −0.059, nDCG −0.133; E2 nDCG −0.073; entity mrr −0.053 on both) — two
    golden refs split at 256, and the halved context degrades matching.
  - **512 and 1024 score parent-like.** For E0 the 512/1024 rows are
    byte-identical to the parent: no golden-relevant parent splits at 512
    (0 of 20 text/entity refs), nomic embeds whitespace-trimmed windows
    identically, and the split windows never displace a graded position.
    E2 differs within ±0.004 nDCG (qwen embeddings shift marginally under
    trim). Fixed 512-word windows are a safe bounded re-chunking if a
    consumer needs one; nothing smaller wins.
  - **The plugin's chunking is not a text-retrieval limiter** on these
    corpora — the sweep's answer: keep it. `text-1024` behaved parent-like
    exactly as pre-registered (boundary arm, not chunk-size evidence).
  - **Code headers help: keep them.** Stripping the plugin's metadata
    header costs E3 (mrr −0.025, nDCG −0.078, hit@5 −0.10) and buys E4
    nothing (mrr −0.003, nDCG −0.109). Headers carry retrieval signal.
  - Ticket 10 inputs: per-workload winners unchanged by the sweep — code:
    E3 with headers; text: E0/E2 near-tie at parent chunking.
  - Re-score machinery validated on real data: E8's dump re-scored via
    `score --from-dump` reproduces E8's metrics and golden_mapping exactly
    (2026-12-21). Ticket 09 therefore needs no re-embedding anywhere: text
    arms re-score from E8/E9/E10 dumps; the code-workload vectors ride the
    same dumps (code.jsonl embedded alongside), and E13 (E2 × code @1024)
    becomes a from-dump record.

- **Timing results (ticket 07, #9)** — run 2026-12-21 00:00–00:25 UTC; runs
  in `runs/20261221T000016Z-E0-time .. 20261221T002125Z-E4-time/` (GO =
  operator, 2026-12-21, preflight entry). Protocol per candidate: bulk = 920
  text units as documents, 32 texts/request, in-flight requests 16 and 32,
  3 runs per level (the full matrix), warmup discarded; latency = 48
  single-text query-role requests per level at c=1/4/8; VRAM/RAM sampled
  every 2s. Every run placed 100% GPU (all models stopped first).

  | config | bulk texts/s (med, c16→c32) | bulk tok/s (med) | p50 ms c1/c4/c8 | p95 ms c1/c4/c8 | peak VRAM |
  |---|---|---|---|---|---|
  | E0 nomic | 24 → 24 | 10,622 → 10,609 | 33 / 132 / 248 | 75 / 234 / 378 | 3188 MiB |
  | E1 qwen3 | 15 → 15 | 5,184 → 5,186 | 44 / 210 / 405 | 149 / 355 / 667 | 4503 MiB |
  | E2 qwen3+instr | 15 → 15 | 5,170 → 5,172 | 44 / 219 / 423 | 152 / 369 / 706 | 4485 MiB |
  | E3 gemma | 23 → 23 | 8,980 → 8,979 | 35 / 143 / 270 | 88 / 217 / 406 | 3501 MiB |
  | E4 arctic | 10 → 10 | 4,100 → 4,098 | 78 / 324 / 603 | 155 / 458 / 848 | 3511 MiB |

  Observations:
  - **Throughput is engine-bound, not concurrency-bound:** c16 → c32 moves
    the median by <1% on every config (runs are tight: min–max within
    ±0.5 texts/s). Ollama's scheduler already saturates the GPU at c=16
    with 32-text requests; extra in-flight requests only deepen the queue.
  - **Latency scales linearly with queue depth** — p50 ≈ ×4 at c4, ≈ ×7.5
    at c8, i.e. service-rate × queue position; no tail explosion beyond
    that, no collapse. Queueing is stable and predictable.
  - **tok/s ranks E0 > E3 > E1 ≈ E2 > E4** (10.6k / 9.0k / 5.2k / 4.1k);
    texts/s ranks the same (24 / 23 / 15 / 10) — corpus units average
    ~440 BPE tokens, so texts/s inherits the token rate.
  - **Qwen3's 8192-ctx runner reserves ~4.5 GB VRAM** (vs 3.2–3.5 GB for
    the 2048-ctx models) — relevant only for co-residency; nothing else
    ran during timing.
  - Speed × quality preview (verdict = ticket 10): E3 is the only config
    that is both fast (23 texts/s, 35 ms p50) and the code-quality winner;
    E0 is the fastest and the text-quality co-winner; E1/E2 pay ~40% of
    E0's throughput for the text quality near-tie; E4 is the slowest at
    both. No config is quality-dominated AND speed-dominated.
  - Serving-engine trigger evidence (ticket 10): no queueing pathology —
    flat throughput, linear latency; ollama's own batching is the limiter.

- **Dimension-sweep results (ticket 09, #11)** — run 2026-12-21 00:32 UTC;
  base record `runs/20261221T003257Z-E13/` (one native E2 pass over the
  parent corpora, dumped, 100% GPU), re-scores `runs/20261221T003538Z-E15/`
  (@768) and `runs/20261221T003540Z-E16/` (@512) from that dump — no
  per-dimension embedding (operator decisions 2/3: Qwen3-only, dumps
  re-scored). Labels per registry (E13/E15/E16).

  | dims | text hit@3/5 | text mrr | text nDCG@10 | code mrr | code nDCG@10 | entity mrr | entity sep | held-out mrr |
  |---|---|---|---|---|---|---|---|---|
  | 1024 native (E13) | 0.90 / 0.90 | 0.801 | 0.797 | 0.404 | 0.485 | 0.617 | 0.254 | 0.387 |
  | 768 (E15) | 0.90 / 0.90 | 0.751 | 0.769 | 0.452 | 0.521 | 0.567 | 0.248 | 0.470 |
  | 512 (E16) | 0.80 / 0.80 | 0.715 | 0.739 | 0.504 | 0.615 | 0.619 | 0.248 | 0.480 |

  Sanity checks (AC, documented): (a) E13's metrics are byte-identical to
  the bake-off E2 parent row — same config five days apart, and proof the
  from-dump path is exact; (b) geometric agreement of truncated vs native:
  mean cosine 0.876 @768 (min 0.832), 0.717 @512 (min 0.652) over all
  1,835 corpus vectors — truncation genuinely moves the geometry, so the
  score deltas are the truncation itself, not noise.

  Observations:
  - **Truncation is not free for text**: mrr −0.050 @768, −0.086 @512;
    nDCG −0.028 / −0.058. The strict "truncated ≈ native" expectation does
    not hold for Qwen3 on this box — native 1024 stays the text choice.
  - **Truncation helps code**: mrr +0.048 @768, +0.100 @512; nDCG +0.036 /
    +0.130 — trimming dimensions denoises code matching. @512 (0.504 mrr)
    still trails E3's 0.645, so the code winner is unchanged, but a
    Qwen3-code deployment would prefer 512.
  - Entity is truncation-stable (mrr 0.617 → 0.619 @512, separation
    0.254 → 0.248); held-out improves with truncation (0.387 → 0.480) —
    the untuned subset likes the smaller vectors even as text mrr drops.
  - Verdict inputs for ticket 10: per-workload dimension winners — text:
    1024 (E13); code: 512 (E16) if forced onto Qwen3, else E3. Storage
    saving at 512 is 2×; at 768, 1.33×.

- **Pareto report + thread verdict (ticket 10, #12)** — 2026-12-21. Report
  rendered by the `report` subcommand into `report.md` (committed snapshot;
  `report --runs threads/embeddings/runs` re-renders byte-identically —
  16 results records + 5 timing summaries; dominance groups are
  corpus-set-identity based, CLI order irrelevant).

  **Per-workload winners** (decision surface = per-workload, no blended
  score):
  - **Text retrieval: E0 (nomic-embed-text)** — E0/E2 are a true quality
    tie (E2 mrr +0.014, E0 nDCG +0.019) but E0 serves it at 24 vs 15
    texts/s and 33 vs 44 ms p50; E2's instruction prefix buys nothing on
    text at 1.6× the latency. Use nomic for text.
  - **Code retrieval: E3 (embeddinggemma:300m)** — the only config that is
    simultaneously the code-quality winner (mrr 0.645 / nDCG 0.730, next
    best 0.539) and fast (23 texts/s, 35 ms p50); it Pareto-dominates
    every other config on code quality, including Qwen3 @512 (E16, the
    best Qwen3 code arm at 0.504/0.615). Use gemma-300m for code.
  - **Entity matching: E3 (embeddinggemma:300m), with a caveat** — E3 has
    E0-level MRR (0.804 vs 0.812) at the best hit rates (0.90/0.90) and
    better separation (0.213 vs E0's worst-in-field 0.156 — the surface-
    matching failure mode the metric exists to catch). E2/E4 separate best
    (0.254/0.246) at much lower MRR; if a GraphRAG app weights separation
    over rank, E2 is the alternative.
  - **Vector dimension: native for text** (truncation costs text mrr
    −0.050 @768, −0.086 @512); **512 if Qwen3-code is forced** (denoises
    code, mrr 0.404 → 0.504) — but Qwen3-code loses to E3 anyway.
  - The plugin's chunking (variable, capped ≈6k chars, metadata headers
    included) is validated on all three workloads: smaller fixed windows
    degrade text, header-stripping degrades code, and nothing beats it
    anywhere — keep it as-is.

  **Metadata caveats** (spec story 15): model revisions = ollama store ids
  (nomic `0a109f422b47`, qwen3 `ac6da0dfba84`, gemma `85462619ee72`,
  arctic `5de93a84837d`, ollama 0.40.19); dims per record (results/1);
  instruction template = E2's client-side Qwen3 card prefix
  (`Instruct: …\nQuery: `), documents unprefixed; corpus provenance =
  frozen `corpora/*.jsonl` sha256s in every results record; golden set
  operator-ratified (ticket 05, 2026-12-20) — **no agent-labelled caveat
  applies**; 2k-ctx truncation caveat still applies to parent-chunk
  records (open items).

  **Triggers (spec: fire or dismiss with evidence)**:
  - **Papr code specialist: DISMISSED by its own condition.** The trigger
    fires if Qwen3's code scores fail to clearly beat baseline; they beat
    it clearly (E1/E2 mrr 0.424/0.404 vs E0 0.280, hit@5 +0.30/+0.20,
    nDCG +0.14/+0.12) — and on @512 dims more so (0.504). The remaining
    code gap (Qwen3 vs E3's 0.645) is addressable within phase-1 winners:
    the code answer is E3, already local and the fastest quality leader —
    no specialist model needed on this evidence.
  - **Dedicated serving engine (llama-server): DISMISSED.** Measured
    queueing (ticket 07) is stable: throughput is engine-bound and flat
    from c=16 to c=32 (<1% median delta, min–max within ±0.5 texts/s over
    3 runs), latency scales linearly with queue depth (p50 ×4 at c4, ×7.5
    at c8) with no tail collapse, and 16 model-loading runs across the
    thread completed without a single transport failure after the ticket-06
    sub-batching fix. Ollama's own batching is the throughput limiter, not
    a pathology; a dedicated engine would chase absolute tok/s, which no
    consumer need on this box demands (full-corpus re-embed ≈ 2 min).

  **Thread conclusion (phase 1)**: the sweet spot is per-workload — nomic
  (E0) for text, embeddinggemma-300m (E3) for code and entity, both at
  native dims, on the plugin's own chunking with headers, served by ollama
  as-is. The replaced stack (nomic everywhere) loses only the code
  workload's worst-in-field row; the biggest measured win is code: 0.280 →
  0.645 mrr (+0.365) at equal speed. Thread status → closed (README).

- **Wall-clock descriptive statistics (post-thread analysis, 2026-12-21)** —
  warm bulk encode (ticket 07 records: 920 docs, 32 texts/request, 3 runs ×
  c16/c32 per model) and full scoring runs (model load + corpus + query
  batch; bake-off walls from E0–E4 SETUP.md, sweep/native walls from the
  driver logs, one run per config):

  | model | bulk wall s, med (n=6) | mean ± std | range | scoring run wall s (n per model) |
  |---|---|---|---|---|
  | E0 nomic | 38.8 | 38.9 ± 0.17 | 38.7–39.2 | 114.5 med (106–116, n=4) |
  | E1 qwen3 | 62.2 | 62.2 ± 0.04 | 62.2–62.3 | 172 (n=1) |
  | E2 qwen3+instr | 62.4 | 62.4 ± 0.04 | 62.4–62.5 | 178 med (175–187, n=4) |
  | E3 gemma | 39.5 | 39.5 ± 0.02 | 39.5–39.6 | 119.5 med (119–120, n=2) |
  | E4 arctic | 88.3 | 88.4 ± 0.03 | 88.3–88.4 | 259.5 med (257–262, n=2) |

  - Run-to-run variance is tiny in both regimes (bulk std ≤ 0.26 s; scoring
    spread ≤ 12 s across 4 runs) — the serving rate is highly repeatable.
  - c16 vs c32 medians identical to a tenth of a second (engine-bound
    throughput, ticket 07 finding).
  - Load overhead is model-specific: scoring minus bulk walls ≈ 170 s
    (arctic 1.2 GB), ≈ 113 s (qwen3), ≈ 75 s (nomic/gemma).
  - Dims do not move wall time, by construction: MRL truncation is a
    client-side slice + renormalize after the GPU encodes at native 1024.
    E15/E16's ~2 s walls vs E13's ~165 s reflect the from-dump mechanism
    (no embedding at all), not the dimension; re-encoding per dimension
    would cost E13's wall each time. Dims change scores only (text mrr
    0.801→0.751→0.715, code 0.404→0.452→0.504 — dimension-sweep entry).

- **External comparison (open-codebase-index benchmark, 2026-08-12)** —
  compared 2026-12-21 against
  `/home/pete/src/open-codebase-index/docs/benchmarks/2026-08-12-local-embedding-model-comparison.md`
  (the plugin project's own study: Apple silicon, end-to-end plugin retrieval
  with RRF search + forced reindex + warm queries; 17 reviewed queries + 45
  across five pinned JS/Python/Go/Rust repos; Hit@5/MRR@10/nDCG@10/p95;
  models nomic, embeddinggemma, qwen3:0.6b, plus mxbai-embed-large and
  bge-m3 which this thread never ran). Different pool, hardware, and
  measurement surface — only orderings are comparable.

  | claim | their study | this thread |
  |---|---|---|
  | gemma best MRR overall | 0.667 representative; 0.9407 cross-repo (tie with qwen3) | code winner 0.645 (next 0.539), entity co-winner 0.804 |
  | nomic fastest | p95 406 ms rep / ~300 ms cross-repo | 24 texts/s, 33 ms p50 — fastest |
  | qwen3 highest ceiling | best cross-repo nDCG 0.9203 | highest text mrr (0.801), best entity separation (E2 0.254) |
  | qwen3 is the heavy one | 10-min timeout, run split | mid-pack speed, 8k-ctx runner holds ~4.5 GB VRAM |

  **Agreement:** the model ordering on MRR-flavored metrics and the speed
  ranking reproduce across pool, hardware, and pipeline. **Divergence and
  the reason it matters:** their cohorts average across mixed-language
  repos — no per-workload split — so nomic being the *worst* code
  retriever here (0.280 vs E3's 0.645) is invisible in their numbers, and
  their "differences are small / nomic as default" conclusion holds only
  while code retrieval stays pooled. This thread is the reproduction their
  doc prescribes, and it refines the recommendation: nomic for text, gemma
  for code/entity. **Comparability caveats:** their pool is easy (100%
  Hit@5 for all three, MRR ~0.94) vs this thread's harder golden (hard
  negatives, separation; MRR 0.28–0.81); their latency is end-to-end plugin
  query p95 on Apple silicon vs embed-only p50/bulk on the 1070; their
  pipeline includes the plugin's RRF search, ours scores raw cosine over
  frozen plugin-chunked units — their 100% Hit@5 doubles as end-to-end
  evidence that the ticket-08-validated chunking works in the real
  consumer. Absolute numbers do not transfer.

## Open items

- 2k-ctx truncation caveat — sweep arms bound units at ≤1024 words
  (≈1.3–1.9k BPE tokens, word- vs char-based estimates), under 2k on both;
  the caveat still applies to parent-chunk scoring (tickets 06/07 records).
- E5+ candidate: arctic query-prefix arm (`query: `, per its card) if
  entity/code separation matters to the verdict — sweeps did not change
  separation ranking (E2/E4 still lead; E13 confirms E2 @1024); still open
  for ticket 10's trigger evaluation.
- Post-thread adoption note (not this thread's scope): Qwen3-code users
  may prefer 512 dims (denoising); text keeps native 1024 (see ticket 09).
- Untested candidates surfaced by the open-codebase-index benchmark
  (2026-08-12): `mxbai-embed-large`, `bge-m3` — phase-2 arms only, new
  gate required.
