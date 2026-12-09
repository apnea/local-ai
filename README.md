# local-ai

Experiments running local LLMs on a modest desktop: Intel i5-14400F, 64GB DDR4-2133,
NVIDIA GTX 1070 8GB (Pascal, sm_61), Linux + Docker.

## Contents

- `docker-compose.yml` — [Strata](https://github.com/Niko1221/Strata) inference server
  (`cuda12` engine flavor for Pascal) with GPU passthrough, memlock ulimit, and a
  loopback-only OpenAI/Anthropic-compatible API. The API key is read from `.env`
  (`STRATA_API_KEY=...`, never committed). Two containers, one shared volume:
  `strata-qwen4-mtp-on` (port 8080, MTP draft layer) and `strata-qwen4-mtp-off`
  (port 8081, baseline); run one at a time.
- `inkling/measure-inkling.sh` — Phase A measurement script (Inkling-2-Mini SQ-10):
  fixed prompts (chat / code / ~1k-token prefill) at temperature 0, engine-side
  tok/s + draft acceptance, raw dumps to `notes/runs/<UTC>-<label>/`.
- `qwen/measure-qwen.sh` — Phase B measurement script (Qwen4-35B-A3B), following the
  "Six small GPUs" test-sheet methodology: one 10k-token empty-cache prefill +
  4×500-token writes (2 prose / 2 code), mean of the four.
- `harness/` — generic quality-test harness: same coding task to the local container
  and to an OpenCode agent, both scored against pre-written tests.
  Run: `harness/run-harness.sh <task> [--port 8080] [--label L]`.
- `notes/` — tuning logs (`inkling-tuning.md`, `qwen4-tuning.md`), research notes
  (`model-candidates.md`, `embedding-serving.md`), raw run dumps (`runs/`).

## Context

The Qwen4-35B-A3B class of MoE models runs on small GPUs by keeping most expert weights
in system RAM, which makes RAM bandwidth and engine tuning the interesting variables.
See `notes/` for the measurements and conclusions so far.
