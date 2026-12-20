# local-ai

Experiments in local LLM inference on one modest desktop (GTX 1070 8GB, 64GB RAM).
Each exploration is an **experiment thread**; conclusions land in the thread's
**experiment log**, raw evidence in run dumps. A downstream consumer of this repo's conclusions is
the **teaching repo's** lesson production system (`~/src/teaching`).

## Language

### Experiment threads

**Experiment thread**:
One self-contained exploration: a question, its own **measure script** or eval fixtures,
its own **experiment log** in `threads/<thread>/`, and its own **run label** letter;
closed when the experiment log records its conclusion. Cross-thread material belongs in
`surveys/`, not in any thread.
_Avoid_: project, phase (Phase A/B was the pre-glossary name for the first two threads)

**Experiment**:
One measured attempt within a thread: a config or method change, its runs, and its
verdict in the experiment log. A thread contains many experiments; threads have
status, experiments have verdicts.
_Avoid_: trial, phase

**Run**:
One execution of a measure script; raw dumps to the thread's `runs/`. A full matrix
is three runs of one experiment's config. The run label names the config, not the run.
Executions that emit no dump — seam tests, fixture scoring during development — are
not Runs.
_Avoid_: execution

**Run label**:
The short per-thread prefix+number naming a config variant in run dumps and results
(R = Inkling thread, Q = Qwen thread; new threads get a fresh letter). Claimed in the
thread's experiment log before use.
_Avoid_: run id, experiment number

**Experiment log**:
The per-thread record at `threads/<thread>/experiment-log.md`: iteration matrix,
per-step results, verdicts, open items, and an end-of-thread summary. The canonical
thread state, open items included; run dumps are only evidence. Entries are dense —
tables and bullets, not narrative; git history keeps the prose.
_Avoid_: notes file, journal, tuning log (the name before non-tuning threads adopted it)

**Thread status**:
`active` / `paused` / `closed`, carried by the README thread index. `closed` when the
experiment log records the thread's conclusion; `paused` for work stopped with open
items and no conclusion.
_Avoid_: dormant, wip, done

**Handoff**:
A dated snapshot of repo and machine state written when a session ends with work in
flight; a starting pointer for the next session, never canonical — the experiment log
is.
_Avoid_: state file, summary

**Measure script**:
A thread's repeatable measurement harness: fixed prompts/tasks, fixed methodology,
engine-reported numbers, temperature 0, warmup discarded, raw dumps to the thread's `runs/`.
_Avoid_: benchmark script, tester

**Harness**:
The shared quality-test instrument (`harness/`): the same coding task given to a local
stack and to an OpenCode agent, blind-scored against pre-written tests. The instrument
belongs to the repo root; its results belong to the ordering thread's `runs/`.
_Avoid_: benchmark, eval suite

### Measurement discipline

**Quick screen**:
A single run of a candidate, used only to cut the shortlist before decision-grade
measurement.
_Avoid_: smoke test

**Full matrix**:
Three runs per config, decided by the keep rule: keep a change only on >5% decode
improvement, re-run if within noise; deliberate deviations must be documented.
_Avoid_: final test, A/B (reserved for pairwise quality comparison, not speed)

### Model evaluation

**Candidate**:
A model under consideration for adoption, drawn from the **survey**.
_Avoid_: contender, option

**Survey**:
The research step that produces the **candidate** list: online sources plus local Strata
docs, constrained to what this box can serve.
_Avoid_: research note (that's the artifact a survey writes)

**Baseline**:
A thread's own starting configuration — the point its experiments compare against
(e.g. Q0 out-of-box). Thread-relative by definition; a thread has exactly one.
_Avoid_: using it for external comparison models (that's a reference)

**Reference**:
A model or stack measured for comparison that is neither a candidate nor the
thread's baseline; it sets the quality bar, never wins. A thread trying to replace
a stack that currently does a job must run that stack as a reference — no replacing
without measuring what's being replaced.
_Avoid_: reference row, incumbent (old names)

**Judge**:
The model or human scoring output quality when checklists can't; blind where feasible.
_Avoid_: grader, evaluator

**Variant**:
A sweep-only derivation of a frozen **corpus**, made client-side by the measure script's
`variants` subcommand (fixed-window re-chunking or metadata-header strip; ticket 08).
Unit ids are content hashes of the derived text; each unit carries `parent_id` plus
`window_index` or `stripped_header`. The plugin owns the original chunking; variants
never feed back into it.
_Avoid_: rechunk (as a noun), synthetic corpus
