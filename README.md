# local-ai

Experiments running local LLMs on a modest desktop: Intel i5-14400F, 64GB DDR4-2133,
NVIDIA GTX 1070 8GB (Pascal, sm_61), Linux + Docker.

## Contents

- `docker-compose.yml` — [Strata](https://github.com/Niko1221/Strata) inference server
  (`cuda12` engine flavor for Pascal) with GPU passthrough, memlock ulimit, and a
  loopback-only OpenAI/Anthropic-compatible API on port 8080. The API key is read from
  `.env` (`STRATA_API_KEY=...`, never committed).
- `scripts/measure.sh` — measurement harness: sends fixed prompts (chat / code / ~1k-token
  prefill) at temperature 0, reports engine-side tok/s + draft acceptance, dumps raw
  request/response as plain text to `notes/runs/<UTC-timestamp>-<label>/`.
- `notes/inkling-tuning.md` — resumable tuning log: one flag change per step, measured
  against baseline, keep-if->5% decision rule.

## Context

The Qwen4-35B-A3B class of MoE models runs on small GPUs by keeping most expert weights
in system RAM, which makes RAM bandwidth and engine tuning the interesting variables.
See `notes/` for the ongoing measurements. Model: currently Inkling-2-Mini SQ-10
(stack-test); Qwen4-35B-A3B UD-Q4_K_XL benchmarks are planned next.
