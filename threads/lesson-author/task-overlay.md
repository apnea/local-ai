# Task overlay — lesson-author eval

Not sent to candidates as-is: `run-eval.sh` splices this after the author prompt and
the inlined run-env files, substituting `{{DATECODE}}`. It defines the controlled
condition: single-shot, orchestrated framing, design-only, KB-only sourcing.

---

## Run-time context

In this run you cannot read files, use tools, or search the web. The contents of the
repository files your prompt references are inlined above, each under a `### FILE:`
header naming its path. Treat those headers as the file paths.

## Task (from the controller)

This is an **orchestrated run**. Variables supplied by the controller — do not ask:

| Variable | Value |
|---|---|
| Topic | Coffee Culture |
| Date code | {{DATECODE}} |
| Class size | 1 |
| Shape | default-6-phase |
| Level | B1 (from `lesson-defaults.json`) |

Produce **`design.md` only** (your Phase 3). The embodiment (`plan.md`,
`materials.md`) is a separate later task. Scope adjustments for this run:

- Skip Phase 0: the spec set, level reference, and defaults are inlined above.
- Skip Phase 1: all variables are supplied above; validate silently.
- Phase 2, restricted: **no web access this run** — the only sources are the
  `knowledge_base/` files inlined above. Cite them in the design's content-source
  section by filename with today's access date. Do not label KB content INVENTED; you
  may still label your own teaching devices INVENTED per the spec.
- Skip Phases 4–6: no embodiment, no reviewer invocation, no subagents.

Return, as your entire reply: the **complete `design.md` content** — the exact file
content, starting with the H1 `[{{DATECODE}}]_B1_EN_Urban_Cycling — Design` — followed
by a two-line summary (per orchestrated-run rules). No explanations of what you are
doing; no markdown code fences around the design.
