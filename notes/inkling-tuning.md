# Inkling-2-Mini SQ-10 tuning log (Phase A extension)

Machine: i5-14400F, 64GB DDR4-2133 (all 4 DIMMs rated 2133 — no XMP headroom), GTX 1070 8GB, driver 580.196.07
Stack: Docker `ghcr.io/niko1221/strata:latest-cuda12` (Strata 0.2.28, engine 0.1.73 cuda12), compose: `~/src/local-ai/docker-compose.yml`
Model: Inkling-2-Mini SQ-10 (native .strata pack, 11.1GB, hybrid fit: 8GB VRAM + RAM spill)
Measure: `scripts/measure.sh` — engine-reported tok/s, temperature 0; warmup request discarded per run.
Restart between steps: `docker compose up -d` after editing the `environment:` block; wait for `(healthy)`.

## Iteration matrix

| Step | Change | Status |
|---|---|---|
| R0 | baseline (CONTEXT=32k, KV=fp16, DRAFTING=auto→off) | done |
| R1 | `STRATA_SET=vram-reserve-mib=256` | pending |
| R2 | R1 + `KV=int8` | done — neutral |
| R3 | best + `CONTEXT=8k` | pending |
| R4 | best + `DRAFTING=dflash2`, `DRAFT_VOCAB=en` | pending |
| R5 | best + `STRATA_INK_DYNAMIC_PINNED_MIB=1024` (via STRATA_SET) | pending |
| R6 | + `STRATA_EXCHANGE_ROTATE=1` (via STRATA_SET) | pending |
| R7 | + `STRATA_DENSE_F32=1` (via STRATA_SET) | pending |
| R8 | best + `TUNE=thorough`, `RETUNE=1` | pending |

Decision rule: keep a flag on >5% decode improvement (re-run if within noise); discard otherwise.

## Results

### R0 — baseline (config: CONTEXT=32k, KV=fp16, DRAFTING auto → off)

| run | chat decode | code decode | prefill (≈1k prompt) | wall |
|---|---|---|---|---|
| 1 | 9.4 | 9.6 | 129.0 | — |
| 2 | 9.4 | 9.5 | (cached run, discarded) | — |
| 3 | 9.4 | 9.5 | (cached run, discarded) | — |
| 4 (after cache-nonce fix) | 10.1 | 10.1 | 143.7 | — |
| 5 (instrumented, 2026-12-08T08:17:45Z → 08:18:38Z) | 9.4 (wall 21.6s) | 9.4 (wall 21.5s) | 139.4 (wall 8.6s) | 52.8s |

**Baseline: decode ≈ 9.4–10.1 tok/s, prefill ≈ 129–144 tok/s.** Run-to-run decode variance ≈ ±0.5 tok/s, so the 5% keep-threshold (~0.5 tok/s) is near the noise floor — borderline results get re-runs.
Note: all 4 DIMMs rated 2133 MT/s (dmidecode max-speed field = configured) → no XMP headroom; the DDR4 wall is the hardware.

### R1 — `STRATA_SET=vram-reserve-mib=256` (2026-12-08, 08:42–08:47 UTC)

| run | chat decode | code decode | prefill (≈1k) | total wall |
|---|---|---|---|---|
| 1 (08:42:57Z) | 9.8 | 8.5 | 134.6 | 54.2s |
| 2 (08:43:52Z) | 9.4 | 9.4 | 125.8 | 56.1s |
| 3 (08:44:49Z) | 6.2 *(outlier, transient)* | 8.7 | 135.0 | 66.9s |
| 4 (08:46:02Z) | 9.4 | 9.8 | 143.4 | 52.1s |
| 5 (08:46:55Z) | 9.7 | 9.8 | 143.7 | 51.2s |

**Verdict: neutral — no >5% gain (chat ≈ 9.4–9.8 vs baseline 9.4–10.1).** The freed 256MB is small against the ~3.5GB weight spill; as expected, marginal here. Dropping it from the config stack per the decision rule — but harmless; worth keeping on Phase B's Qwen4 config where the doc's tuned rows all used it.

### R2 — `KV=int8` (2026-12-08, 21:35–21:38 UTC; R1 flag dropped → clean baseline+int8 comparison)

| run | chat decode | code decode | prefill (≈1k) | total wall |
|---|---|---|---|---|
| 1 (21:35:36Z) | 9.3 | 9.4 | 126.0 | 53.8s |
| 2 (21:36:32Z) | 9.3 | 9.3 | 126.4 | 54.7s |
| 3 (21:37:28Z) | 9.3 | 9.3 | 126.4 | 54.4s |

**Verdict: neutral — no >5% gain (chat 9.3 across all 3 runs vs baseline 9.4–10.1; prefill 126.0–126.4, at the low end of the baseline 129–144 range).** Very low run variance (±0.1), so this is a solid no-gain result, not noise. Note: int8 KV is a quality tradeoff as well as a perf knob — with no speed upside there's no reason to accept it. Dropping from the stack per the decision rule. Same Phase B caveat as R1: int8 KV halves KV cache VRAM, which only becomes interesting once CONTEXT grows past 32k (inference, not tuning).

---
*Next step: R3 (`CONTEXT=8k`). Resume: set `CONTEXT: 8k` (keep `KV: fp16`, no STRATA_SET) in the compose `environment:`, `docker compose up -d`, wait healthy, run `scripts/measure.sh R3` 3x, log below. Raw outputs in `notes/runs/*-R2/`.*
