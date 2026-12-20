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
| E14+ | unclaimed | ticket 09 dimension arms (E2 @768/@512; corpus per ticket 08's winner — claimed at the ticket 09 boundary). Timing reuses E0–E4 (label = config, not run) |

## Iteration matrix

| Step | Change | Status |
|---|---|---|
| E0–E4 | model bake-off, per-workload scores (ticket 06) | done 2026-12-20 |
| E0–E4 | timing: bulk throughput (3 runs/config) + latency p50/p95 at concurrency 1/4/8 (ticket 07) | planned — GO gate |
| E-top2 | chunk-size sweep (ticket 08) | planned — GO gate |
| E-winner | dimension sweep: MRL truncation 1024→768/512 + renorm (ticket 09) | planned — GO gate |
| — | Pareto report + per-workload verdict (ticket 10) | planned |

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
  it is E3/E4's bake-off records on `code.jsonl`.

## Open items

- Chunk-sweep design (ticket 08): DECIDED 2026-12-20 (client-side, see the
  Results entry) — pre-gate work done 2026-12-21: golden relevance mapping
  (scorer-side containment via parent_id, tied grades; `score` on variant
  corpora works, results record discloses the expansion, golden file stays
  frozen — 6 new tests). Words-as-token proxy BLESSED and model-loading GO
  given by the operator 2026-12-21 (see preflight entry) — gate clear.
- 2k-ctx truncation caveat (above) — sweep arms bound units at ≤1024 words
  (≈1.3–1.9k BPE tokens, word- vs char-based estimates), under 2k on both;
  the caveat still applies to parent-chunk scoring (tickets 06/07 records).
- Ticket 09: truncation targets 1024→768/512, scope Qwen3-only (operator,
  2026-12-21); vector-cache DECIDED — persist dumps at ticket 08, re-score
  only (no fresh re-embed per config; one native E2 code-corpus pass, E13,
  supplies the missing code-workload vectors).
- E5+ candidate: arctic query-prefix arm (`query: `, per its card) if
  entity/code separation matters to the verdict.
- `time` / `report` subcommands not yet built (tickets 07 / 10).
