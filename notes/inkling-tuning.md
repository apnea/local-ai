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
| R4 | best + `DRAFTING=dflash2`, `DRAFT_VOCAB=en` | done — **keep, +59–173% decode** |
| R5 | best + `STRATA_INK_DYNAMIC_PINNED_MIB=1024` (via STRATA_SET) | done — neutral |
| R6 | + `STRATA_EXCHANGE_ROTATE=1` (via STRATA_SET) | done — neutral |
| R7 | + `STRATA_DENSE_F32=1` (via STRATA_SET) | done — neutral |
| R8 | best + `TUNE=thorough`, `RETUNE=1` | skipped by decision (2026-12-09) |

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

**Verdict: neutral — no >5% gain (chat 9.3 across all 3 runs vs baseline 9.4–10.1; prefill 126.0–126.4, at the low end of the baseline 129–144 range).** Very low run variance (±0.1), so this is a solid no-gain result, not noise. Note: int8 KV is a quality tradeoff as well as a perf knob — with no speed upside there's no reason to accept it. Dropping from the stack per the decision rule. Same Phase B caveat as R1: int8 KV halves KV cache VRAM, which only becomes interesting once CONTEXT grows past 32k (inference, not tuning). *(Correction 2026-12-09: the engine preset kept `--vram-reserve-mib 256` from R1 — presets persist settings — so this ran as R1+int8, not a clean baseline+int8. R1 itself was neutral, so the verdict stands.)*

### R3 — `CONTEXT=8k` (2026-12-09, 04:53–04:56 UTC; KV=fp16, no STRATA_SET in env)

| run | chat decode | code decode | prefill (≈1k) | total wall |
|---|---|---|---|---|
| 1 (04:53:49Z) | 9.4 | 9.5 | 127.7 | 53.0s |
| 2 (04:54:42Z) | 9.7 | 9.6 | 128.5 | 52.7s |
| 3 (04:55:35Z) | 9.6 | 9.5 | 127.9 | 53.0s |

**Verdict: neutral.** KV working set at 32k is small enough that halving it changes nothing on the decode path. Reverted to 32k. *(All post-R1 runs also carry the preset-persisted `--vram-reserve-mib 256`; see R2 correction.)*

### R4 — `DRAFTING=dflash2`, `DRAFT_VOCAB=en` (2026-12-09, 04:57–05:05 UTC)

First start (plain `DRAFTING=dflash2`): the engine **vetoed loading the drafter** — *"it would move part of the model off the card (the experts need 8.0 GiB, 0.7 GiB fit with the drafter's 1069 MiB, 1.8 GiB without it)"* — and the 3 runs measured at baseline level (chat 9.6–9.7, code 9.6): effectively a neutral re-run of R0.

Second start with engine env `STRATA_INK_DRAFTER=dflash2` added (the compose env path into the engine, per docs/INTEL_ARC.md): **drafter loaded** — weights 443 MiB + scratch 21 MiB, 540 MiB GPU taken, codebooks host-mapped. The veto's 1069 MiB estimate appears conservative vs the actual 540 MiB (codebooks on host + `en` vocab subset); whether the force-flag bypasses the fit check or just changes the estimate, the drafter loads reliably with it. Raw numbers:

| run | chat decode | code decode | prefill (≈1k) | draft accept (chat / code) |
|---|---|---|---|---|
| 1 (05:03:54Z) | 15.8 | 24.3 | 123.4 | 125/190 · 163/188 |
| 2 (05:04:31Z) | 14.9 | 25.9 | 123.0 | 119/201 · 165/189 |
| 3 (05:05:08Z) | 15.9 | 24.1 | 122.9 | 122/187 · 157/184 |

**Verdict: KEEP — the big one.** Chat decode **+59–69%** (15.5 avg vs 9.4 baseline), code decode **+154–173%** (24.7 avg vs 9.5), draft acceptance ~62–65% chat / ~85% code. Prefill pays ~5–14% (≈123 vs ≈129–144) as the drafter shares the exchange; irrelevant next to the decode gain. The engine's own fit-veto is too conservative on this hybrid spill setup — the doc heuristic underestimates how cheap the host-mapped drafter is against RAM-expert reads.

### R5 — `STRATA_INK_DYNAMIC_PINNED_MIB=1024` (2026-12-09, 05:06–05:08 UTC; on top of R4 stack)

| run | chat decode | code decode | prefill (≈1k) |
|---|---|---|---|
| 1 (05:06:52Z) | 15.5 | 25.5 | 123.8 |
| 2 (05:07:29Z) | 14.7 | 23.4 | 123.8 |
| 3 (05:08:05Z) | 16.0 | 24.5 | 123.4 |

**Verdict: neutral.** Engine log confirms the host expert arena pinned (8.60 GB, "under 45% of the available RAM"), but decode is unchanged. Dropped.

### R6 — `STRATA_EXCHANGE_ROTATE=1` (2026-12-09, 05:09–05:11 UTC)

| run | chat decode | code decode | prefill (≈1k) |
|---|---|---|---|
| 1 (05:09:33Z) | 15.9 | 22.9 | 124.1 |
| 2 (05:10:08Z) | 16.4 | 24.0 | 124.0 |
| 3 (05:10:45Z) | 15.4 | 23.7 | 123.9 |

**Verdict: neutral.** Dropped.

### R7 — `STRATA_DENSE_F32=1` (2026-12-09, 05:12–05:14 UTC)

| run | chat decode | code decode | prefill (≈1k) |
|---|---|---|---|
| 1 (05:12:13Z) | 15.3 | 24.4 | 124.1 |
| 2 (05:12:48Z) | 15.7 | 26.2 | 124.0 |
| 3 (05:13:25Z) | 15.5 | 24.7 | 123.9 |

**Verdict: neutral.** Dropped. R8 (`TUNE=thorough`, `RETUNE=1`) skipped by decision — the Qwen Phase B work takes priority and a full retune was judged not worth the hours on a near-noise-floor config.

## Summary (end of Phase A)

**Final stack: `CONTEXT=32k`, `KV=fp16`, `DRAFTING=dflash2`, `DRAFT_VOCAB=en`, `STRATA_INK_DRAFTER=dflash2`** (compose committed; `STRATA_SET` empty/absent).

| metric | baseline R0 | final R4 stack | delta |
|---|---|---|---|
| chat decode | 9.4 tok/s | ~15.5 tok/s | **+65%** |
| code decode | 9.5 tok/s | ~24.7 tok/s | **+160%** |
| prefill (≈1k) | ~130–144 tok/s | ~123 tok/s | −8–14% |
| wall per run | ~53 s | ~35 s | −34% |

What mattered: **DFlash 2 speculative decoding, forced past the engine's VRAM-fit veto** via `STRATA_INK_DRAFTER=dflash2`. Everything else (vram-reserve, KV int8, 8k context, pinned arena, exchange rotate, dense F32) was neutral on this machine. The DDR4-2133 RAM-spill wall caps dense throughput; drafting sidesteps it because the drafter is tiny and mostly host-mapped, so each accepted draft token reads no spilled expert.

Caveat: the forced-on drafter contradicts the engine's fit heuristic — if a future engine update tightens the veto, re-check that `STRATA_INK_DRAFTER=dflash2` still forces it. Acceptance is temperature-sensitive: these numbers are temperature 0; at higher temperatures acceptance (and the gain) will shrink.

---
*Raw outputs in `notes/runs/*-R*/`. Next: Phase B — Qwen4-35B-A3B (see `notes/qwen4-tuning.md`).*
