# local-ai

Experiments running local LLMs on a modest desktop: Intel i5-14400F, 64GB DDR4-2133,
NVIDIA GTX 1070 8GB (Pascal, sm_61), Linux + Docker.

**Key reference** — the methodology and per-card numbers this repo's Qwen measurements
follow: *"Six small GPUs with Qwen 4 35B-A3B: the test sheet"* (Weights & Wonders, Dec 2026)
— [test-sheet PDF](https://drive.google.com/file/d/1QZ0lNw2ffv-vqKfHJu4O2fH627Dfntvv/view). [vid](https://www.youtube.com/watch?v=IDbTaNZjEfA)


## Contents

- `threads/` — one self-contained directory per **experiment thread** (see
  `GLOSSARY.md`): scripts, fixtures, experiment log, run dumps, conclusions all live
  together. Work on a thread starts from its `experiment-log.md`, not from this file.
- `docker-compose.yml` — serving definitions for the **incumbents** (one service per
  variant; incumbents are per-job, see GLOSSARY). The API key is read from `.env`
  (`STRATA_API_KEY=...`, never committed). Why each flag is set: the adopting
  thread's `experiment-log.md` (thread index below).
- `harness/` — shared quality-test instrument: the same coding task to a local stack
  and to an OpenCode agent, blind-scored against pre-written tests. Results belong
  to the ordering thread (`run-harness.sh <task> --out threads/<thread>/runs`), not
  to `harness/`.
- `surveys/` — cross-thread research notes; indexed in `surveys/README.md`.
- `models/` — model weights (gitignored).
- `docs/ops-gotchas.md` — GPU/model-serving gotchas; read before any engine or
  container work.
- `GLOSSARY.md` — the vocabulary: thread, run label, experiment log, thread status,
  incumbent, harness, candidate, judge.

### Thread index

Each thread's `experiment-log.md` is its canonical record and entry point. Update
status / stopped-at / next in the same commit that changes a thread's log or status.

| thread | status | question | stopped at | next |
|---|---|---|---|---|
| `threads/inkling/` | closed | which engine flags speed up Inkling-2-Mini on this box | DFlash2 drafting forced on: chat +65%, code +160% vs baseline; all other knobs neutral | — (container removed; resurrectable via compose) |
| `threads/qwen/` | closed | best Qwen4-35B-A3B config on this box | MTP drafter on + KV int8: write +17%, prefill −1.5% vs out-of-box | — |
| `threads/lesson-author/` | active | sweet-spot local model for the teaching repo's lesson **Author** role | quick screens done (L2 incumbent 24/24 conformance; L4/L6 weak spec discipline or Polish; L5 fails the speed bar) | wire the blind judge; incumbent quick-wins (`DRAFT_VOCAB=latin`, `STRATA_ROUTE_TAIL_SKIP`); shortlist review |

## Containers and storage (durable facts)

Compose defines the incumbent containers; start/stop sequences, health checks and
smoke tests for a given stack live in the adopting thread's experiment log
(currently `threads/qwen/experiment-log.md`). Generic mechanics that apply to any
stack here:

- Only **one** Strata container may run at a time — each loaded engine pins VRAM
  (see `docs/ops-gotchas.md`). A container explicitly stopped stays stopped across
  host reboots (`unless-stopped` policy).
- Never run plain `docker compose up -d` (no service name): it starts **all**
  services, and Strata services are mutually exclusive.
- After editing a service's `environment:`, `docker compose up -d <service>`
  recreates that container (~4 min until healthy).
- A stale "already running" error after an unclean shutdown is cleared with:
  `docker run --rm -v local-ai_strata-data:/data ghcr.io/niko1221/strata:latest-cuda12 \
  strata launch --stop --preset <preset-name>`.

Containers are disposable process wrappers — they contain **no model data**. Model
storage lives on disk and survives any container stop/recreate/delete.

| model | location | size |
|---|---|---|
| Qwen4-35B originals (GGUF shards + MTP sidecar) | host `~/src/local-ai/models/qwen4-35b-a3b/`, bind-mounted to containers as `/models` | 34G + 1.9G |
| Qwen4-35B Strata-prepared (trunk view, expert profile, MTP runtime, pack) | volume `/data/Strata-data/models/qwen4-35b-a3b/` + `packs/qwen4-35b-a3b-ud-q4_k_xl/` | ~26G |
| Inkling-2-Mini SQ-10 (pack, vision reader, DFlash2 drafter) | volume `/data/Strata-data/models/inkling-2-mini/` | 11G |
| nomic-embed-text | ollama container's own storage | 274M |
| Strata state (presets, API key, tuning, conversation caches) | volume `/data/state` | ~5.4G |

The retired Inkling serving container's files are intact in the volume; a third
compose service can bring it back (tracked as a lesson-author open item).

Consequences:

- stop / recreate / delete a container → nothing lost; reload from disk takes ~4 min.
- delete the volume `local-ai_strata-data` → Inkling gone (re-downloads via compose);
  Qwen's prepared view gone (rebuildable from `models/`); presets and tuning gone.
- delete `~/src/local-ai/models/` → Qwen originals gone (re-downloadable from HF);
  Inkling unaffected.
- nothing model-sized lives inside any image; all storage is on `/home`.

## Context

The Qwen4-35B-A3B class of MoE models runs on small GPUs by keeping most expert weights
in system RAM, which makes RAM bandwidth and engine tuning the interesting variables.
See each thread's `experiment-log.md` (thread index above) for the measurements and conclusions so far.
