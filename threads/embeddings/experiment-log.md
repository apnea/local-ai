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
the embedder interface `embed(texts, query=False) → vectors` (ollama `/v1/embeddings`
client in production, deterministic stub in tests; test path has no ollama, no
VRAM, no network).

## Label registry

Labels are claimed here before use; the run dir + SETUP.md carry the specifics.

| label | status | what it is |
|---|---|---|
| E0 | run 2026-12-20 | baseline: **nomic-embed-text** via ollama — the stack being replaced, measured per the reference rule |
| E1 | run 2026-12-20 | candidate: **Qwen3-Embedding-0.6B**, no query instruction |
| E2 | run 2026-12-20 | candidate: **Qwen3-Embedding-0.6B**, client-side query instruction (prefix discipline arm) |
| E3 | run 2026-12-20 | candidate: **EmbeddingGemma-300M** |
| E4 | run 2026-12-20 | candidate: **snowflake-arctic-embed2:568M** (variant verified at preflight before scoring) |
| E5+ | unclaimed | config variants from the chunk sweep and dimension sweep (tickets 08/09); timing runs reuse E0–E4 (the label names the config, not the run) |

## Iteration matrix

| Step | Change | Status |
|---|---|---|
| E0–E4 | model bake-off, per-workload scores (ticket 06) | done 2026-12-20 — see Results |
| E0–E4 | timing: bulk throughput (3 runs/config) + query latency p50/p95 at concurrency 1/4/8 (ticket 07) | planned — GO gate |
| E-top2 | chunk-size sweep (ticket 08) | planned — GO gate |
| E-winner | dimension sweep: MRL truncation 1024→768/512 + renormalization (ticket 09) | planned — GO gate |
| — | Pareto report + per-workload verdict (ticket 10) | planned |

## Results

_(the ticket 06 bake-off results are below; earlier the `score` subcommand ran end-to-end on the bundled
fixtures (`fixtures/`) with the stub embedder, and on the real frozen corpora
with the stub as a seam check (ticket 03). The results-record schema it emits
is `results/1`: embedder + dims, corpus/golden provenance (repo-relative
paths + sha256s + ratification flag), per-workload metrics, held-out subset
metrics. No blended block: per-workload scores are the decision surface, per
the spec's user story 7.)_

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
- ~~The scorer still reads `corpus/1` JSON docs, not `corpus-jsonl/1`~~ — resolved
  with ticket 03 below; the scorer now reads both formats. Golden-set drafting
  (ticket 03) uses the content hashes in `corpora/*.jsonl` as its corpus id space.

- **Golden set draft + validation (ticket 03, GitHub issue #5)** — done.
  `golden/golden-v1.json`: 30 items (10 text / 10 code / 10 entity), every 5th
  flagged held-out (t5, t10, c5, c10, e5, e10 — the untuned subset, story 5);
  all 10 entity items carry hard negatives chosen as sibling entities with
  shared surface structure, so separation punishes surface-matchers: the three
  harness task files (near-identical metadata headers), the three coffee
  knowledge-base docs (same topic family, different sub-topic), the two lesson
  shape rules (same boilerplate skeleton), the two serve scripts, ~~the two
  measurement scripts~~ (corrected at ratification, ticket 05 below: only one
  measurement-script header chunk exists in the corpus), and the two thread
  READMEs. Every relevant id was
  labelled after reading the frozen unit text. **`ratified: false` — this set is
  agent-labelled pending operator ratification (ticket 05, issue #7); no verdict
  may be scored off it until an operator flips the flag.**
  Script changes (TDD, `tests/`): `load_golden` now requires an explicit bool
  `ratified` — missing or non-bool fails loudly (ratification state can no
  longer silently default to false, story 20); `score` reads `corpus-jsonl/1`
  JSONL (the exported format) alongside `corpus/1`; `--corpus` is repeatable —
  a golden set spanning both exported corpora validates against their union,
  with cross-file duplicate ids failing loudly; `results/1` corpus provenance
  generalized to `paths`/`sha256s` lists (no results records existed yet, so
  no migration).
  Validation evidence: all 30 items' ids resolve against
  `corpora/code.jsonl` + `corpora/text.jsonl` (1,835 units; validation caught
  and fixed one mistyped id during drafting); full stub `score` run over both
  real corpora completes end-to-end in ~10 s and carries `ratified: false`
  into the record. Stub numbers are a seam check, not measurements — no
  `runs/` dump.
  Review fixes (this entry's second commit): the entity retrieval pool is now
  text-workload units plus any explicitly entity-stamped ones. Before, each
  workload ranked only over units stamped with that workload, and the exported
  corpora stamp only text/code — so entity retrieval metrics over the real
  corpora were structurally 0.0 for *every* embedder (only separation was
  informative); the fixture masked this by stamping entity units. Ticket 06
  must not expect entity Hit@K/MRR/nDCG to be comparable to text/code pool
  sizes: entity queries rank over ~920 text units. Score guard added: a
  golden workload with no pool units fails loudly. Corpus-jsonl loading is
  loud on unexpected record types (a silently skipped line would shift every
  metric), and golden `held_out`/`hard_negatives` are type-checked like
  `ratified`.
  Corrected stub seam-check numbers (bag-of-words over both real corpora):
  text hit@3 0.5 / mrr 0.303, code hit@3 0.2 / mrr 0.293, entity hit@3 0.6 /
  mrr 0.543, separation 0.161 (pool-independent by definition); held-out
  (n=6) mrr 0.444.
  Caveat: golden ids bind to today's corpus freezes by content hash; the text
  corpus is a point-in-time freeze of a live store, so a future re-export that
  changes a referenced unit's hash makes that golden item fail loudly (by
  design — re-draft or re-pin then).

- **Ollama embedder client (ticket 04, GitHub issue #6)** — done, not yet run
  against a live ollama (that is the ticket 06 GO gate; no models were loaded
  here). The production embedder behind the internal seam is now in the
  measure script: an ollama `/v1/embeddings` client (`OllamaEmbedder`) that
  posts each batch as one request and returns one L2-normalized vector per
  text, assembled by response index rather than list order. Config is per
  candidate via `OLLAMA_CANDIDATES` (the label registry above): model tag,
  expected native dims, base URL (default `http://127.0.0.1:11434/v1`).
  `score --embedder ollama --candidate E2` selects it; `--truncate-dims N`
  sets the client-side MRL truncation target with renormalization
  (ticket 09's mechanism, implemented now so the sweep costs re-scoring
  only). The seam gained a query role: `embed(texts, query=False)`; the stub
  ignores it, and the E2 config carries Qwen3's client-side query prefix
  (`Instruct: ...` + newline + `Query: `) applied to the query batch only,
  documents unprefixed (per Qwen3's card; ollama adds no instructions,
  survey §5). The template is Qwen3's card format, `Instruct: {task}\nQuery:
  {query}` (card-verbatim); the task body is this harness's generic-retrieval
  choice — the card itself prescribes task-tailored instruction bodies, and
  the operator's real client would carry this workload's body, not the
  card's web-search example. Revisit if E2 underperforms E1 suspiciously
  across all workloads. The results record's
  embedder params now carry model, base URL, native dims, query prefix and
  truncation (story 15 provenance).
  Loud-failure design (nothing may shift metrics silently): response
  count/index/shape mismatches, truncation past the served width, zero or
  non-finite vectors (NaN passes a zero-norm guard), and — serving the outstanding arctic variant check (story 2) —
  measured-vs-configured width disagreement names the model and both numbers
  and stops the run. E4's `dims: 1024` is the expectation to validate
  against, not a verified fact; the first real E4 embed completes the
  preflight one way or the other.
  Tests (TDD, `tests/test_ollama_embedder.py`, 38 cases): the client's HTTP
  transport is injected and replays recorded-shape responses
  (`fixtures/ollama/`) — fixture vector values are hand-derived
  (e.g. `[3,0,…,4]` → `[0.6,…,0.8]`), so normalization, index assembly,
  truncation and every failure branch are checked against independent
  literals; an integration case runs `score_all` over the bundled fixtures
  through the client and asserts prefix discipline (documents raw, queries
  prefixed) and hit@3 = MRR = nDCG = 1.0 with gold-anchored vectors;
  `http_post_json`'s error mapping is checked with a patched `urlopen` —
  no socket, no network, no VRAM anywhere in the test path. Caveat: the
  fixture responses are synthetic but response-shaped (ollama's
  OpenAI-compatible schema); recording them live would itself be a gated
  model run, deferred to ticket 06's first GO.

- **Golden set ratification (ticket 05, GitHub issue #7)** — done.
  `golden/golden-v1.json` is now `"ratified": true` (2026-12-20): the set may
  carry verdicts. Provenance, honestly: agent-drafted (ticket 03), then
  agent-audited — every label re-verified against the frozen unit texts
  (29/30 confirmed; held-out flags land exactly on t5/t10/c5/c10/e5/e10;
  workload stamps and no duplicate (query, unit) pairings, script-checked) —
  then the operator adjudicated the flagged items and confirmed the rest.
  Corrections applied at ratification, per operator calls:
  - **e9** (the one objective defect): its negative was a placement-guard
    fragment from `lesson-author/batch-screens.sh` — same thread family, but
    not the measurement script the drafting log claimed. Added the true
    sibling `b50089236e67318d` (`threads/inkling/measure-inkling.sh:1-30`,
    same bash-block surface + runs-dump methodology) as first negative,
    retained the guard fragment second. `measure-embeddings.py` itself
    exists in the corpus only as function chunks, so no second
    measurement-script sibling chunk is available — the struck-through
    ticket-03 claim was unmeetable as drafted.
  - **t10** kept single-relevant: the labelled unit answers "already pulled"
    directly; the survey's bake-off-candidates chunk
    (`0339d8e3fa9a483e`) stays out (it answers the framing, not the
    question).
  - **e7/e8/e10** keep their single hard negatives — operator call: each
    negative is drawn from a complete two-member sibling family, which is
    the intended pattern; no padding to literal pairs.
  - **held_out** subset locked unchanged: t5, t10, c5, c10, e5, e10.
  Support scaffold added: `make-review-sheet.py` renders the set as
  `golden/review-sheet.md` (query, unit texts with file:lines, hard
  negatives, stub-embedder ranking hints explicitly labelled a review aid,
  never evidence) — regenerated at ratification; the sheet reports whatever
  ratification state the golden file carries.
  Corrected stub seam-check numbers on the ratified set (both frozen
  corpora, 1,835 units): text hit@3 0.5 / mrr 0.303, code hit@3 0.2 /
  mrr 0.293, entity hit@3 0.6 / mrr 0.543, separation 0.1589 (moved from
  0.161 by e9's added negative), held-out (n=6) mrr 0.444. Stub numbers are
  a seam check, not measurements — no `runs/` dump.
  Next: ticket 06 (GO gate) — operator go required in this log before the
  first model-loading run.

- **Bake-off preflight + operator GO (ticket 06, GitHub issue #8)** — 2026-12-20.
  Machine state at preflight: ollama 0.40.19 (docker container `ollama`, up);
  all five candidates present in the store (`nomic-embed-text`,
  `qwen3-embedding:0.6b`, `embeddinggemma:300m`, `snowflake-arctic-embed2:568m`);
  no Strata containers running (one-engine discipline holds); no models loaded
  (`ollama ps` empty); VRAM baseline 2752/8192 MiB (lived-in desktop).
  **Arctic variant check — VERIFIED, open item closed.** `ollama show
  snowflake-arctic-embed2:568m`: bert, 566.70M params, 8192 ctx, 1024
  embedding length, F16 — matching the HF card for
  `Snowflake/snowflake-arctic-embed-l-v2.0` (568M params, 1024 dims, 8192 ctx,
  MRL floor 256). The tag is the **l-v2.0** variant, not m-v2.0 (305M/768);
  E4's configured dims expectation was correct. Card note: l-v2.0's reference
  harness prefixes queries client-side (`query: `) — E4 runs vanilla here per
  the five-config spec; an instruction arm for arctic is a possible follow-up,
  not part of this bake-off.
  Known serving caveat going in: ollama applies per-model default context
  (2k-ctx models may truncate); the corpora's longest unit is 7.6k chars
  (~2k tokens, 8 units >6k chars, all in the text corpus), so the longest
  units may truncate on nomic/embeddinggemma but not on qwen3/arctic. All
  candidates embed identical texts; this is a stack property being measured
  as served, revisited by the chunk sweep (ticket 08) if it shows.
  **Operator GO — recorded before the first model-loading run.** The operator
  issued go in the working session ("go", 2026-12-20, after the pre-run
  items above were reported complete); this entry and its commit are that
  GO's record, and this commit precedes the run commits by construction.
  Gate opened: ticket 06's five score runs (E0–E4) may now load models.

- **Bake-off results (ticket 06, GitHub issue #8)** — scored 2026-12-20, five
  runs under `runs/20261220T185909Z-E0..E4/` (results/1 record + SETUP.md
  each; one run per config — scoring is deterministic, the 3-run matrix
  discipline belongs to ticket 07's timing). Corpus: both frozen corpora
  (1,835 units) against the ratified golden set; per-workload metrics
  (story 7: no blending). Wall time includes model load: E0 106s, E1 172s,
  E2 175s, E3 119s, E4 257s.

  | workload | metric | E0 nomic | E1 qwen3 | E2 qwen3+instr | E3 gemma300m | E4 arctic |
  |---|---|---|---|---|---|---|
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

  Reading (observations only — the formal Pareto verdict is ticket 10's
  `report`): **no single model dominates.** Text retrieval is a near-tie
  between E2 (mrr 0.801) and the nomic baseline E0 (0.787) — the stack being
  replaced holds its own on prose. Code is E3's workload by a wide margin
  (mrr 0.645 / ndcg 0.730 vs E4 0.539 and everyone else ≤0.50; E0 worst at
  0.280 — the current stack is the *worst* code retriever, which alone
  justifies the thread). Entity MRR favors E0 (0.812) ≈ E3 (0.804), but
  separation tells the opposite story: E0 is the *worst* hard-negative
  pusher (0.156 vs E2 0.254, E4 0.246) — it wins entity by surface matching,
  exactly what the separation metric exists to catch (story 8). Held-out
  (n=6 — indicative, not decision-grade): E3 0.630 > E4 0.548 > E0 0.444 >
  E2 0.387 > E1 0.333. Prefix discipline (E1→E2, the story-8 A/B): helps
  text (+0.042 mrr) and entity (+0.166 mrr, +0.029 separation), costs code a
  little (−0.020 mrr, hit@5 0.70→0.60). EmbeddingGemma-300M's overall shape
  (best code, best held-out, ~equal-best entity, smallest/fastest) comes
  with the survey's known 2k-ctx caveat for large files — the chunk sweep
  (ticket 08) is where that interacts with chunk size.

  Transport findings recorded during these runs (ticket 06 side product):
  ollama 0.40.19's tokenizer service resets on a single ~1,835-text
  /v1/embeddings request when the model runner is cold (twice, ~2m50s, HTTP
  400 'connection reset by peer') and succeeds warm — the client now
  sub-batches at 256 texts (measure-embeddings.py EMBED_BATCH_TEXTS,
  commit d09ac79). Batch-independence verified empirically: E0's batched
  record is metric-identical to the earlier single-request run
  (`runs/...E0/results-onebatch.json`). This gotcha generalizes to any
  ollama embeddings consumer on this box — promote to docs/operations.md
  at thread close per the promotion rule.

  Open items carried: timing runs (ticket 07) now measure the same five
  configs under the batched client; chunk sweep (08) revisits the 2k-ctx
  truncation caveat; dimension sweep (09) gets its truncation targets from
  these winners; an arctic query-prefix arm (`query: `, per its card) is a
  possible E5+ config if entity/code separation matters to the final verdict.
