# lesson-author — tuning log

The canonical record of this thread: provenance of every run, verdicts, current
findings. Newest work at the bottom. Run dumps live in `runs/<UTC>-<label>/` with a
`SETUP.md` each (machine-written by the runner where possible).

## Label registry

Labels are claimed here before use; the run dir + SETUP.md carry the specifics.

| label | status | what it is |
|---|---|---|
| L1 | done (superseded) | incumbent Qwen4-35B-A3B, single-shot, **Urban Cycling** fixture — kept as datapoint; topic superseded same day |
| L2 | planned | incumbent reference row re-run: same model + conditions, **Coffee Culture** fixture (matches gold's topic) |
| L3 | planned | reference row: Inkling-2-Mini SQ-10, same single-shot conditions (needs its container back) |
| L4 | planned | quick screen: **Qwen3.5-9B** (shortlist #1) via ollama |
| L5 | planned | quick screen: **Bielik-11B-v3.2-Instruct** (shortlist #2) via llama.cpp |
| L6 | planned | quick screen: **Gemma 4 12B** (shortlist #3) via ollama |
| L7+ | unclaimed | further screens / full matrix on survivors |

Decision 2026-12-13: eval topic switched from Urban Cycling to Coffee Culture — same
subject as the gold pack — so the interim human eyeball (the only quality instrument
until the judge exists) compares like with like. Contamination risk (anchoring on
gold's choices) is handled by candidates never seeing gold and blind judging later.
Fixture content will not match gold's web sources; compare structure and pedagogy.

## Current findings (updated 2026-12-13)

1. **Pipeline works end to end**: single-shot Author eval (prompt assembly → local
   Strata API → design.md dump) ran clean on the incumbent.
2. **Speed**: L1 34.0 / L2 29.2 tok/s — clears the ≥15 tok/s bar; the cloud
   reference row is now permissible per the sequencing decision (not yet run).
3. **Quality**: no verdict yet. L2 (Coffee Culture, same topic as gold) awaits Pete's
   eyeball; structure conformant in the same way as L1 (complete metadata, KB
   citations, correct H1). No cross-model comparison exists.
4. **Comparability warning**: the gold pack is **not** a fair comparator (see
   `gold/README.md`): different topic, spec version (1.1 vs fixture 1.4), class size
   (3 vs 1), sourcing (web vs KB-only), pipeline (agentic + 2 review rounds vs
   single-shot), and model (cloud vs local).

## Runs

| run | model | mode | decode | verdict |
|---|---|---|---|---|
| L1 (20261213T095216Z) | Qwen4-35B-A3B UD-Q4_K_XL (incumbent) | single-shot | 34.0 tok/s | Urban Cycling datapoint (topic superseded) |
| L2 (20261213T112741Z) | Qwen4-35B-A3B UD-Q4_K_XL (incumbent) | single-shot | 29.2 tok/s | pending Pete eyeball + judge |

### L2 — 2026-12-13, `runs/20261213T112741Z-L2/`

Same conditions as L1 (see its block), changed: **Coffee Culture fixture** (3 KB docs
synthesized to match gold's subject; content differs from gold's web sources by
design), topic per overlay. Cold prefix cache — the honest timings: 29.2 tok/s decode,
prompt 10,196 tokens prefill, wall 136.0s. Output: design.md 10,573 chars, cites all
three KB files.

### L1 — 2026-12-13, `runs/20261213T095216Z-L1/`

Setup (also in the run's `SETUP.md`):

- Container `strata-qwen4-mtp-on` (preset `docker-mtp-on`, port 8080), model
  `qwen4-35b-a3b-ud-q4_k_xl`, temperature 0, thinking off, max_tokens 4096.
- Mode: **single-shot** — verbatim author prompt v6 + inlined run-env files + task
  overlay; 44,035 bytes ≈ 10.2k prompt tokens; 2,216 output tokens (design.md
  8,835 chars).
- Conditions: KB-only sourcing (3 fixture files, cited by filename — confirmed in
  output), no web, no reviews, design-only.
- Variables per task overlay: topic Urban Cycling, date 261213, shape default-6-phase,
  **class size 1**. Divergence note: the fixture `lesson-defaults.json` says class
  size 3; the overlay overrode it to 1 (carried from the group-repo defaults —
  unintentional, but now the documented eval condition). Keep it fixed at 1 for all
  future runs so candidates stay comparable; flag in any comparison against gold.

Caveats:

- The first attempt (09:49) failed with HTTP 400 during engine warmup right after
  "healthy"; retried clean at 09:52. Allow a post-healthy settle before measuring.
- Prefix cache was warm (the debug call minutes earlier used the identical prompt), so
  L1's wall time and reported `prompt_n` (5) do **not** reflect real prefill cost;
  the 34.0 tok/s decode is unaffected.

## Open items

- Pete's eyeball verdict on L1 design quality.
- Scoring machinery: scriptable spec-conformance checks; blind judge
  (GLM-5.3-flash via opencode), position-swapped pairwise per survey §judge.
- L2: Inkling SQ-10 reference row (needs an Inkling container — compose service
  commented out; see README "Managing the containers").
- Survey shortlist review → agree quick-screen list.
