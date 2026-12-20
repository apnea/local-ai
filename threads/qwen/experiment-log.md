# Qwen4-35B-A3B UD-Q4_K_XL experiment log (Phase B)

Machine: i5-14400F, 64GB DDR4-2133 (49.7 GB available to the engine), GTX 1070 8GB (Pascal, sm_61), driver 580.196.07
Stack: Docker `ghcr.io/niko1221/strata:latest-cuda12` (Strata 0.2.28, engine 0.1.73 cuda12), compose: `~/src/local-ai/docker-compose.yml`
Model: Qwen4-35B-A3B Unsloth UD-Q4_K_XL (2 shards, 34.6 GB), local files at `models/qwen4-35b-a3b/UD-Q4_K_XL/`, bind-mounted read-only (`MODEL_PATH=/models`); family `qwen4-35b-a3b`, MODEL `UD-Q4_K_XL` (plan-verified).
MTP sidecar downloaded alongside (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, 1.9 GB) — the Docker path fetches and prepares its own draft layer (1.0 GB) per the plan output; the sidecar is a fallback and is not expected to be picked up by the container.

Hardware notes (from `~/src/Strata/docs/QWEN4_35B.md`):
- Qwen4 **DFlash2 needs sm_75+** — not available on this sm_61 card. **MTP is the only drafter** here (measured on pre-Turing sm_70 V100s in the docs, so no architectural ban).
- Qwen4 has only 10 full-attention layers (2 KV heads × 256): per token 10,560 B int8 / 20,480 B fp16 → 32K context ≈ 0.32 / 0.62 GiB. KV choice is about prompt-processing speed and quality, not memory pressure at 32k.
- Doc-recommended defaults for this path: **KV int8** (fastest prompt processing, tiny KL), MTP on (Control default `--spec 3`), `--prefill 4096` (Control), LOOP off.
- A/B matrix (per plan): Q0 doc baseline (MTP on, int8) → Q1 MTP off → Q2 KV fp16 → Q3 best + `vram-reserve-mib=256`. Decision rule as in Phase A: keep a flag on >5% decode improvement.

Measure: `qwen/measure-qwen.sh` — doc-methodology profile at 32k context (per the
"Six small GPUs with Qwen 4 35B-A3B: the test sheet", Weights & Wonders,
https://drive.google.com/file/d/1QZ0lNw2ffv-vqKfHJu4O2fH627Dfntvv/view
[vid](https://www.youtube.com/watch?v=IDbTaNZjEfA) — the source of
the methodology, the comparable per-card numbers, and the flag rows): one **≈10k-token
unique-prompt prefill** (synthetic records, protocol-style), then **4 × 500-token writes**
as conversation continuations (cached 10k prefix), engine-reported timings, temperature 0,
warmup discarded, raw dumps to `runs/<UTC>-Qn/`.

## Iteration matrix

| Step | Change | Status |
|---|---|---|
| Q0 | "before tuning": KV=fp16, drafting off, mtp off (lookup drafts remain, per the sheet's out-of-the-box rows) | done — 32.2 tok/s write |
| Q1 | "best 16-bit": MTP on, `vram-reserve-mib=256` | done — **keep, +12.7%** |
| Q2 | Q1 + `KV=int8` (sheet's "8-bit") | done — decode +3.9% (under rule), prefill +12%; kept for prefill (see note) |
| Q3 | Q2 + `prefill=8192` (sheet's 8GB best rows) | done — neutral, dropped |

Decision rule: keep a flag on >5% decode improvement (re-run if within noise); discard otherwise.

## Results

### Q0 — before tuning (KV=fp16, draft layer off; 2026-12-09, 09:33–09:37 UTC)

Config (from the live preset, dumped per run): `--kv fp16 --spec 2 --max-context 32768 --prefill 4096 --vram-reserve-mib 512 --expert-cache auto`, no `--mtp` (draft layer absent), lookup drafting active.

Methodology note: the first Q0 attempt used a 20,949-token prompt (record token estimate was 2x off); the script was corrected to 525 records ≈ 10,025 tokens and Q0 re-run clean. The 21k runs (`runs/20261209T09{2710,2959?}Z-Q0`) agree with the clean runs on decode.

| run | prefill @10k (tok/s) | write mean (tok/s) | writes (ind.) |
|---|---|---|---|
| 1 (09:33:08Z) | 532.9 | 32.1 | 31.9 / 31.9 / 32.5 / 32.1 |
| 2 (09:34:29Z) | 533.1 | 32.3 | 31.7 / 31.7 / 32.6 / 33.1 |
| 3 (09:35:50Z) | 532.7 | 32.2 | 31.8 / 31.8 / 32.5 / 32.6 |

**Q0 baseline: write ≈ 32.2 tok/s, prefill ≈ 533 tok/s.** Run variance ±0.1 tok/s — far below the 5% threshold.

Sheet comparison (out-of-the-box, 16-bit KV): GTX 1660 Super 6GB 29.6 / 132; GTX 1080 Ti 11GB 49.8 / 827; RTX 4060 8GB 56.7 / 1296. Our 1070 lands near the 1660S on write despite 8GB — Pascal sm_61 and DDR4-2133 dominate over VRAM size here; prefill sits between the 1660S and 1080 Ti.

### Q1 — MTP on + vram-reserve 256 (2026-12-09, 09:57–10:01 UTC)

Getting the draft layer loaded took three stages, all now documented for reproducibility:
1. The engine's own installer (`strata install --family qwen4-35b-a3b --model UD-Q4_K_XL --gguf-dir /models --gguf-file mtp=/models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --mtp on --vision none --yes`, with `STRATA_INSTALL_DIR=/opt/strata/terminal` set) built the drafter runtime into the volume at `prepared/UD-Q4_K_XL/mtp-rt` (BF16-route tensors, ~1GB fetch from the pinned Qwen repo). Docker's normal first start skips this build.
2. Compose env `STRATA_SET: "vram-reserve-mib=256"` (the exec-launch-line approach from the test sheet does NOT persist here — the container's entrypoint supervises the engine and re-launches from env-derived config, overwriting exec'd settings within seconds).
3. Engine env `STRATA_MTP_KEEP: "1"` — on the 8GB card the fit check found 2.5–2.7 GiB free vs ~2.92 GiB needed for layer+head+working cache and silently dropped the draft layer; KEEP forces it (it trimmed the conversation cache 10752→10496 MiB to fit). **Without this env the drafter silently never loads.**

Resulting engine start line (ground truth, engine log): `--kv fp16 --max-context 32768 --vram-reserve-mib 256 --mtp <prepared>/mtp-rt --spec 3 --spec-min-p 0.5`; draft layer loaded, 962 MiB VRAM.

| run | prefill @10k (tok/s) | write mean (tok/s) | MTP accept (code) |
|---|---|---|---|
| 1 (09:57:38Z) | 469.4 | 36.4 | 298/348 ≈ 86% |
| 2 (09:58:59Z) | 466.5 | 36.1 | 294/348 ≈ 84% |
| 3 (10:00:18Z) | 469.3 | 36.4 | 297/344 ≈ 86% |

**Verdict: KEEP — write +12.7% (36.3 vs 32.2), prefill −12% (469 vs 533).** MTP acceptance ~81% prose / ~85% code. Note: the measure dumps show the preset-file args (no `--mtp`); the engine log is ground truth for the loaded drafter, and per-request `draft=n/m` counters confirm it is live. Sheet deltas were larger (+22–26% on 8GB cards) — plausibly the slower PCIe/RAM here makes verify windows relatively dearer. Also: our shard 1 hashes `df7f699…` vs the sheet-era pin `c70ce39…` (Unsloth updated the files after the sheet; Strata accepts as-is) — small model-revision confound vs the sheet's numbers.

### Q2 — KV=int8 (2026-12-09, 10:0x–10:1x UTC; on the full Q1 stack incl. MTP)

| run | prefill @10k (tok/s) | write mean (tok/s) | writes (ind.) |
|---|---|---|---|
| 1 | 525.8 | 37.8 | 36.6 / 36.1 / 39.6 / 39.0 |
| 2 | 524.9 | 37.8 | 37.0 / 35.6 / 39.3 / 39.1 |
| 3 | 525.2 | 37.4 | 36.8 / 35.1 / 39.2 / 38.6 |

**Verdict: decode +3.9% — under the strict >5% keep rule; prefill +12% (525 vs 469), consistent to ±0.5.** Decision: **kept**, as a deliberate, documented deviation from the rule — the prefill gain is real and matters for the RAG-oriented use case, int8 KV is the doc-recommended default for this model (KL 0.0070, QWEN4_35B.md:88), and the sheet's own "best setup" rows kept 8-bit despite similar sub-5% decode deltas (3070: 76.9→80.1 = +4.2%). Code writes gain more than prose (39.6 vs 38.0 on code_1).

### Q3 — prefill=8192 (2026-12-09, ~10:2x UTC; on the Q2 stack)

| run | prefill @10k (tok/s) | write mean (tok/s) |
|---|---|---|
| 1 | 533.7 | 38.5 |
| 2 | 525.8 | 38.4 |
| 3 | 525.8 | 38.4 |

**Verdict: neutral — write +1.9%, prefill +0.5% vs Q2. Dropped** (back to prefill 4096). The sheet's 3070-row gain from `--set prefill=8192` presumably shows on longer prompts than our 10k fixture.

## Summary (end of Phase B)

**Final config: `CONTEXT=32k`, `KV=int8`, MTP drafter on (`--spec 3`), `vram-reserve-mib=256`, `STRATA_MTP_KEEP=1`, prefill chunk 4096, vision off** — all compose-expressible; container `strata-qwen4-mtp-on` on port 8080.

| metric | Q0 out-of-box | final (Q2 stack) | delta |
|---|---|---|---|
| write (mean of 4×500) | 32.2 tok/s | 37.7 tok/s | **+17%** |
| prefill @10k | 533 tok/s | 525 tok/s | −1.5% |
| MTP acceptance | — (lookup only) | ~81% prose / ~85% code | — |
| cold container start → healthy | ~220–240 s | same | — |

What mattered: **the MTP draft layer, once actually loaded** — it took (a) the installer building `mtp-rt` into the volume (`--mtp on` at setup; Docker's normal first start skips it), and (b) `STRATA_MTP_KEEP=1`, without which the engine's VRAM fit check silently drops the drafter on this 8GB card (~2.5–2.7 GiB free vs ~2.92 needed). KV int8 bought prefill +12% and a little decode. vram-reserve 256 enabled the fit; prefill 8192 did nothing here.

Caveats: our shards hash `df7f699…` (Unsloth's post-sheet update) vs the sheet's `c70ce39…` pin; VRAM stays resident by design while the container runs (unload happens at `docker stop`, within the 120s grace). If a future engine update changes the fit math, re-check that the drafter still loads (look for `draft layer loaded` in the engine log).

## Addendum: quality contest vs an OpenCode agent (2026-12-09)

The final stack ran the shared harness (generic coding tasks, blind scoring against
pre-written tests committed before generation): **rate-limiter 12/12, log-parse
17/17, flatten-refactor 17/17 — tied with the OpenCode agent on all three.** Full
dumps in `runs/20261209T*-qwen-final/`, summary table in `runs/harness-contests.md`.