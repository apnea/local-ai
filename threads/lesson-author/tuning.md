# lesson-author — tuning log

The canonical record of this thread: provenance of every run, verdicts, current
findings. Newest work at the bottom. Run dumps live in `runs/<UTC>-<label>/` with a
`SETUP.md` each (machine-written by the runner where possible).

## Label registry

Labels are claimed here before use; the run dir + SETUP.md carry the specifics.

| label | status | what it is |
|---|---|---|
| L1 | done | incumbent reference row: Qwen4-35B-A3B (MTP-on stack), single-shot, design-only |
| L2 | planned | reference row: Inkling-2-Mini SQ-10, same single-shot conditions (needs its container back) |
| L3+ | unclaimed | quick screens / full matrix per the survey shortlist |

## Current findings (updated 2026-12-13)

1. **Pipeline works end to end**: single-shot Author eval (prompt assembly → local
   Strata API → design.md dump) ran clean on the incumbent.
2. **Speed**: L1 decoded at **34.0 tok/s** — clears the ≥15 tok/s bar; the cloud
   reference row is now permissible per the sequencing decision (not yet run).
3. **Quality**: no verdict yet. L1's design looks structurally conformant (correct H1,
   complete metadata, KB citations, 15 B1 vocab terms) but has **not** been eyeballed
   by Pete nor judged. No cross-model comparison exists (one run, one model).
4. **Comparability warning**: the gold pack is **not** a fair comparator (see
   `gold/README.md`): different topic, spec version (1.1 vs fixture 1.4), class size
   (3 vs 1), sourcing (web vs KB-only), pipeline (agentic + 2 review rounds vs
   single-shot), and model (cloud vs local).

## Runs

| run | model | mode | decode | verdict |
|---|---|---|---|---|
| L1 (20261213T095216Z) | Qwen4-35B-A3B UD-Q4_K_XL (incumbent) | single-shot | 34.0 tok/s | pending Pete eyeball + judge |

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
