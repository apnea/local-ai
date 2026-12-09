# local-ai plan

## Goal
Optimize local LLM inference on the GTX 1070 (8GB, sm_61) via the Strata cuda12 container, then benchmark Qwen4-35B-A3B.

## Current state
- Stack validated: Strata 0.2.28 (engine 0.1.73 cuda12) serving Inkling-2-Mini SQ-10 on 127.0.0.1:8080
- Baseline measured: decode 9.4-10.1 tok/s, prefill 129-144 tok/s (notes/inkling-tuning.md)
- R1 (vram-reserve-mib=256): neutral, dropped
- Published: github.com/apnea/local-ai

## Remaining Phase A iterations (one change per step, measure 3x, keep if >5% decode gain)
1. R2: `KV=int8` — halves KV VRAM, frees space for weights
2. R3: R2 + `CONTEXT=8k` — max weight headroom
3. R4: `DRAFTING=dflash2` + `DRAFT_VOCAB=en` — raise draft acceptance over the 1.10x bar
4. R5: `STRATA_INK_DYNAMIC_PINNED_MIB=1024` — pinned-RAM expert cache
5. R6: `STRATA_EXCHANGE_ROTATE=1` — fewer host copies on expert swap
6. R7: `STRATA_DENSE_F32=1` — FP32 cuBLAS dense GEMMs (Pascal hypothesis)
7. R8: `TUNE=thorough`, `RETUNE=1` — sm_61 kernel autotune
- After each step: log results + timestamps in notes/inkling-tuning.md, commit, push

## Phase B (after A concludes)
- Download unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL + MTP draft (~38GB), verify sha256 vs test doc
- Run container with MODEL_PATH bind mount; doc-methodology measurement (10k prefill, 4x500 writes, 32k ctx)
- Fast-profile A/B: MTP on/off, kv int8, vram-reserve-mib=256
- Optional: large-window probe (262k/524k) with 64GB RAM
