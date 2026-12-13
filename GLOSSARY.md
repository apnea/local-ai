# local-ai

Experiments in local LLM inference on one modest desktop (GTX 1070 8GB, 64GB RAM).
Each exploration is an **experiment thread**; conclusions land in the thread's **tuning
log**, raw evidence in run dumps. A downstream consumer of this repo's conclusions is
the **teaching repo's** lesson production system (`~/src/teaching`).

## Language

### Experiment threads

**Experiment thread**:
One self-contained exploration: a question, its own **measure script** or eval fixtures,
its own **tuning log** in `threads/<thread>/`, and its own **run label** letter; closed
when the tuning log records its conclusion. Cross-thread material belongs in
`surveys/`, not in any thread.
_Avoid_: project, phase (Phase A/B was the pre-glossary name for the first two threads)

**Run label**:
The short per-thread prefix+number naming a config variant in run dumps and results
(R = Inkling thread, Q = Qwen thread; new threads get a fresh letter). Claimed in the
thread's tuning log before use.
_Avoid_: run id, experiment number

**Tuning log**:
The per-thread record at `threads/<thread>/tuning.md`: iteration matrix, per-step results,
verdicts, and an end-of-thread summary. The canonical conclusion; run dumps are only
evidence.
_Avoid_: notes file, journal

**Measure script**:
A thread's repeatable measurement harness: fixed prompts/tasks, fixed methodology,
engine-reported numbers, temperature 0, warmup discarded, raw dumps to the thread's `runs/`.
_Avoid_: benchmark script, tester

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

**Reference row**:
A model measured for comparison but not adoptable here (e.g. the cloud model that
currently does the job locally-impossible); it sets the quality bar, never wins.
_Avoid_: baseline (reserved for a thread's own starting config)

**Incumbent**:
The local stack currently doing a job by default; the setup a thread's **candidates**
are trying to beat on quality or cost. Every incumbent also runs as a **reference row**
in its own replacement thread.
_Avoid_: default, champion

**Judge**:
The model or human scoring output quality when checklists can't; blind where feasible.
_Avoid_: grader, evaluator
