# Quality test: local Qwen4-35B-A3B vs OpenCode agent (2026-12-09)

Question: is the final Phase B setup (`strata-qwen4-mtp-on`, KV int8, MTP drafter,
`vram-reserve-mib=256`) good enough for small, well-specified coding tasks compared
against an OpenCode agent (GLM-5.3-Flash)?

## Method

`harness/run-harness.sh <task>` runs the same task text through two contestants and
scores both blindly:

- **Local**: OpenAI-compatible call to the container — temperature 0, thinking off,
  one greedy shot, no tools.
- **Agent**: `opencode run --archived --auto`, single-shot mode (no execution, no
  research, first complete answer is final) — deliberately mirroring the local model's
  condition rather than its agentic strength.
- **Scoring**: test suites written and committed *before* generation, each sanity-checked
  against a reference implementation first (all three suites passed the reference 100%).
  Per-test PASS/FAIL, no prose judgement.

## Results

| task | what it exercises | local | agent |
|---|---|---|---|
| rate-limiter | exact sliding-window semantics, half-open boundaries | 12/12 | 12/12 |
| log-parse | strict parsing: 17 edge cases (unclosed quotes, duplicate keys, junk after quotes, tabs in quoted values, garbage inputs) | 17/17 | 17/17 |
| flatten-refactor | rewrite given buggy code to an exact contract: non-mutation, cycles vs shared subtrees, empty-container omission, non-str keys | 17/17 | 17/17 |

**46/46 on both sides — full tie.** Raw answers, per-test output and verdicts in
`threads/qwen/runs/20261209T*-qwen-final/`; summary table in
`threads/qwen/runs/harness-contests.md`.

## Observations

- Code size (submitted solutions, lines) varied by task type: on the exact-contract
  rewrite (flatten) the local model's answer was roughly half the agent's
  (38 vs 73); on the other two it was comparable, marginally longer
  (rate-limiter 29 vs 27, log-parse 94 vs 83). Both sides matched the exact
  contract, including the subtle rules (denied requests never entering the
  window; diamond-shared sub-objects not being cycles).
- Decode on the final config: 32–43 tok/s across the tasks; the largest answer
  (701 tokens of parser) took 19s.
- Both contestants chose the same canonical algorithms (deque windows, positional
  field scanning, seen-set cycle detection) — no exotic-but-correct solutions on
  either side.

## Caveats

- n=3 tasks, one run each: this is a correct/incorrect smoke test, not a benchmark.
  Tasks were well-specified and testable by design; open-ended tasks would likely
  differentiate more.
- The agent ran single-shot to mirror the local model's condition. An agentic run
  (execute/fix loop) answers a different question — how far the local one-shot setup
  is from a daily-driver workflow — and was deliberately not measured here.
- The agent model (GLM-5.3-Flash) is itself not a frontier model; this comparison
  says nothing about e.g. Claude/GPT-class performance.

## Re-run / extend

New contest = one task file in `harness/tasks/<task>.md` (with `expected_file` /
`max_tokens` metadata) + one test suite in `harness/tests/<task>/tests.py`, then:

```
harness/run-harness.sh <task> --out threads/<thread>/runs [--port 8080] [--container <name>] [--label L] [--mode single|agent]
```

Any OpenAI-compatible container on this host can be the local contestant; results
belong to the ordering thread — `--out` is required, the instrument keeps none.
