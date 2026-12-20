# lesson-author thread

**Question**: which local model is the sweet spot for the **Author role** of the
teaching repo's lesson production system (`~/src/teaching`) — writing English lesson
designs with Polish glossing (CEFR B1) grounded in text/yaml knowledge-base material —
on this box (GTX 1070 8GB, 64GB RAM)?

Goal: survey-then-adopt. The survey (`survey.md`) produces the
candidate list; quick screens cut it; full matrices decide. The **incumbent** is the
Qwen4-35B-A3B stack; Inkling SQ-10 runs as a second reference row. The cloud author
model (opencode default, believed to be zai GLM-5.3-flash — unverified) is a deferred
reference row: reconsider once a local incumbent clears the speed bar.

## Method

- **Eval unit**: one `design.md` (the format-neutral lesson contract, ~200 lines) for a
  fixed topic — structured, spec-bound, bilingual elements, small enough to judge whole.
- **Run environment** (`run-env/`): mirrors a lesson repo exactly as the Author prompt
  names it — `lesson-spec.md`, `lesson-spec-shapes/`, `lesson-defaults.json`,
  `reference/cv2020-descriptors.csv`, `knowledge_base/` (synthesized fixture texts on
  Coffee Culture, labeled as such; real spec changes must be re-copied from the
  sandbox), empty `lessons/`. Topic matches the gold pack deliberately (see
  `gold/README.md`); the original Urban Cycling fixture was superseded 2026-12-13 and
  its L1 run kept as a datapoint.
- **Author prompt** (`author-prompt.md`): verbatim copy of the sandbox's Lesson Author
  agent prompt (`~/src/teaching/sandbox/.opencode/agent/lesson-author.md`, v6,
  2026-12-10); re-copy when teaching updates it.
- **Task overlay** (`task-overlay.md`): the controlled eval condition — orchestrated
  framing, all variables supplied, `design.md` only, knowledge-base-only sourcing (no
  web), single-shot return.
- **Runner** (`run-eval.sh`): assembles prompt + inlined files + overlay, one
  temperature-0 call to the local Strata API, dumps to `runs/<UTC>-<label>/`.
  Single-shot mode; the incumbent e2e (agentic, via opencode) comes later.
- **Gold packs** (`gold/`): a finished sandbox lesson (Coffee Culture) kept for
  format/quality calibration of humans and judges — never given to candidates as input.
- **Scoring** (pending survey §judge): scriptable spec-conformance checks first; blind
  LLM judge (GLM-5.3-flash via opencode) for quality; Pete tie-breaks. Judge never sees
  which candidate produced what.
- **Speed bar**: ≥15 tok/s sustained write on a full pack-sized output; below that is
  batch-only.

## Status

Current state of findings: **`experiment-log.md`** (canonical — provenance per run, verdicts,
open items). This README is the method charter; it only says how to work, not what was
found.

- [x] Survey (2026-12-13) → `survey.md`
- [x] Run environment + author prompt + overlay + runner v0 scaffolded
- [x] Incumbent e2e: L1 (`runs/20261213T095216Z-L1/`, 34.0 tok/s)
- [ ] Survey reviewed; candidate shortlist agreed
- [ ] Scoring machinery (conformance checks + judge wiring)
- [ ] Inkling SQ-10 reference row (L2)
- [ ] Quick screens; full matrix on survivors

Run labels: `L1, L2, …` in `runs/`. Conclusions land in
`experiment-log.md` (created at first measurement).
