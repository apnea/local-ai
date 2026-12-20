# Handoff: lesson-author thread + repo state

Written: 2026-12-13 20:52 UTC. Every claim below was true at writing; verify live
state (containers, model loads, git) before acting.

## Context

Repo: `/home/pete/src/local-ai` (GitHub `apnea/local-ai`, main, clean, all work pushed
through `2f2fc19`). A local-LLM experimentation box (GTX 1070 8GB sm_61, 64GB RAM,
Docker) organized into self-contained experiment threads under `threads/`.
Read first: `README.md` (thread index + container management), `GLOSSARY.md`
(experiment thread, run label, experiment log, reference row, incumbent, judge),
`docs/ops-gotchas.md` (GPU/serving gotchas — read before any engine work).

The active thread is `threads/lesson-author/`: finding the sweet-spot
local model for the **Author role** of the teaching repo's lesson production system
(`~/src/teaching`: English lesson materials with Polish glosses, CEFR B1,
spec-driven). Start at `threads/lesson-author/experiment-log.md` — it is the canonical state: label registry,
findings, run table with verdicts, open items.

## Where things stand

- Screens complete: **L2** incumbent Qwen4-35B-A3B (29.2 tok/s, 24/24 conformance),
  **L4** Qwen3.5-9B (24.5 tok/s, 10/24 — weak spec discipline + lazy Polish),
  **L6** Gemma 4 12B (15.9 tok/s, 13/24 — best Polish, format drift),
  **L5** Bielik (5.4 tok/s — fails the ≥15 tok/s bar; no Polish glosses; 3 infra
  attempts: SELinux mount → `-ngl 99` KV OOM → tuned `-ngl 34` + KV q8).
- Two new surveys: `surveys/strata-capabilities-deep-dive.md` (quick-win env vars on
  the incumbent: `DRAFT_VOCAB=latin`, `STRATA_ROUTE_TAIL_SKIP`) and
  `surveys/english-news-summarization.md` (candidate models + architecture for a
  future RSS → graph-RAG → summarize thread; GLiNER2.5 extractor, LightRAG
  substrate, qwen3-embedding:0.6B over nomic).
- Guardrails added: `scripts/check.sh` (bash -n + py_compile, wired as pre-commit
  hook), `threads/lesson-author/check-design.py --selftest`, conformance checks auto-run into each
  screen's `tests.txt`.
- Machine state at writing: `strata-qwen4-mtp-on` running (Qwen4 incumbent, port
  8080), ollama up with tags `qwen3.5:9b`, `qwen3.5:9b-16k`, `gemma4:12b`,
  `gemma4:12b-16k` (16k tags exist because 32k ctx tipped ollama into CPU-heavy
  splits), Bielik GGUFs in `models/bielik-11b-v3.2/`. Candidate models unloaded;
  nomic-embed unloaded.

## Open work (priority order, from experiment-log.md open items)

1. Pete's eyeball verdict: L2 design vs `threads/lesson-author/gold/` (same topic; read `threads/lesson-author/gold/README.md`
   for the comparability caveats first).
2. Wire the blind judge: GLM-5.3-flash via `opencode run`, pairwise
   position-swapped per `threads/lesson-author/survey.md` §judge; calibration set = existing Lesson
   Reviewer reports in `~/src/teaching/groups/aldona/reports/`.
3. Incumbent quick-wins from the Strata deep-dive: `DRAFT_VOCAB=latin` (+8% decode,
   Polish-relevant) and `STRATA_ROUTE_TAIL_SKIP=7` (×1.24–1.29) — one-env-var tests
   on the incumbent, same screen harness.
4. L3: Inkling SQ-10 reference row — blocked on resurrecting an Inkling compose
   service (see README "Managing the containers"; only one Strata container at a
   time).
5. Possible new thread: English news summarization / graph-RAG (survey is ready to
   be turned into a plan via the grilling flow).

## Environment gotchas

Read `docs/ops-gotchas.md` first. The three that will bite fastest: (1) only one
Strata container at a time, and ollama/llama.cpp GPU work needs it stopped; (2)
ollama placement is decided at model-load time — stop ALL ollama models (nomic
auto-reloads) and load with VRAM free, else decode drops ~2.6×; (3) ollama thinking
models (Qwen3.5) must go through native `/api/chat` with `think:false` — the OpenAI
endpoint returns empty `content`.

## Suggested skills

- `research`: if more survey legwork is needed (Strata family-authoring
  investigation, RSS/graph-RAG tool decisions).
- `grill-with-docs`: to design the next experiment thread (news-summarization or
  incumbent-upgrades) against `GLOSSARY.md` conventions.
- `handoff`: re-run before ending any session with in-flight background work.
- `retro`: after the next build phase, if new friction patterns appear.
