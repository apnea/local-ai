# local-ai

Experiments running local LLMs on a modest desktop: Intel i5-14400F, 64GB DDR4-2133,
NVIDIA GTX 1070 8GB (Pascal, sm_61), Linux + Docker.

## Contents

- `threads/` — one self-contained directory per **experiment thread** (see
  `GLOSSARY.md`): scripts, fixtures, experiment log, run dumps, conclusions all live
  together. Work on a thread starts from its `experiment-log.md`, not from this file.
- `deploy/` — deployment configs for the current stacks, one file per stack:
  `strata-serving.yml` (one service per variant). The API key is read from
  `deploy/.env`
  (`STRATA_API_KEY=...`, never committed). Why each flag is set: the adopting
  thread's `experiment-log.md` (thread index below).
- `harness/` — shared quality-test instrument: the same coding task to a local stack
  and to an OpenCode agent, blind-scored against pre-written tests. Results belong
  to the ordering thread (`run-harness.sh <task> --out threads/<thread>/runs`), not
  to `harness/`.
- `surveys/` — cross-thread research notes; indexed in `surveys/README.md`.
- `models/` — model weights (gitignored).
- `docs/operations.md` — storage, containers, serving gotchas; read before any
  engine or container work.
- `GLOSSARY.md` — the vocabulary: thread, run label, experiment log, thread status,
  harness, candidate, judge.

### Thread index

Each thread's `experiment-log.md` is its canonical record and entry point. Update
status / stopped-at / next in the same commit that changes a thread's log or status.

| thread | status | question | stopped at | next |
|---|---|---|---|---|
| `threads/inkling/` | closed | which engine flags speed up Inkling-2-Mini on this box | DFlash2 drafting forced on: chat +65%, code +160% vs baseline; all other knobs neutral | — (container removed; resurrectable via compose) |
| `threads/qwen/` | closed | best Qwen4-35B-A3B config on this box | MTP drafter on + KV int8: write +17%, prefill −1.5% vs out-of-box | — |
| `threads/lesson-author/` | active | sweet-spot local model for the teaching repo's lesson **Author** role | quick screens done (L2 current stack 24/24 conformance; L4/L6 weak spec discipline or Polish; L5 fails the speed bar) | wire the blind judge; quick-wins on the current stack (`DRAFT_VOCAB=latin`, `STRATA_ROUTE_TAIL_SKIP`); shortlist review |
| `threads/embeddings/` | active | sweet-spot local embedding model / chunking / vector dimension for the indexer + GraphRAG consumers | thread scaffolded; measure script `score` works end-to-end on bundled fixtures with the stub embedder (E0–E4 claimed, no live runs yet) | corpus export from the plugin store (#04), golden-set draft (#03) |

## Containers and storage

Durable operational facts — storage layout, container semantics, compose footguns,
serving gotchas — live in `docs/operations.md`; read it before any engine or
container work. Per-stack start/stop sequences and smoke tests live in the adopting
thread's experiment log (thread index above).
