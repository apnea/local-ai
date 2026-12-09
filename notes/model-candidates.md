# Model candidates for this box (research note, 2026-12-09)

Machine: i5-14400F, 64GB DDR4-2133 (49.7GB usable), GTX 1070 8GB (Pascal sm_61, PCIe 3.0), Linux + Docker.
Stacks available: Strata (docker, cuda12 flavor) and ollama; this note was researched by a background
agent from the local Strata docs (`~/src/Strata/docs/`) plus current web sources (Dec 2026), with inline
sources. Numbers marked **E** are extrapolations to this exact box, not measurements — the local
comparables are RTX 3060 12GB + DDR4-3200 (26–27 tok/s Flash-Next hybrid w/ MTP, `bench-results/2026-10-09-community-rtx-3060-0141`)
and Qwen3.6-35B-A3B UD-Q4_K_XL hybrid (59.7–64 tok/s w/ MTP, MODELS.md:244), scaled ~0.6–0.75 for our
slower RAM and smaller VRAM.

Hard constraints applied: decode on spill-heavy setups is RAM-bandwidth-bound (~25–30GB/s effective);
MTP drafting works on sm_61 (measured on sm_70 V100s, QWEN4_35B.md:186-189); DFlash2 needs sm_75+
(QWEN4_35B.md:297-322) — unavailable here; Hy4-Flash SQ-64 excluded (needs 64GB RAM, MODELS.md:290);
DeepSeek V4.1-Flash dropped by Strata 0.2.13 (DEEPSEEK41.md:3-5).

## 1. RAG / embeddings + retrieval
1. **qwen3-embedding:0.6B** (ollama, 639MB) — MTEB multilingual 64.33 vs nomic's 62.28 English, 32K ctx
   vs nomic's ~8K, MRL-truncatable dims (maximem.ai RTEB tables, 2026-11-23; morphllm.com). Top open
   embedding; the RTEB #1 is the 8B variant, but 4B/8B (2.5/4.7GB) compete with the LLM for VRAM.
   Trivial fit, CPU or 1070. **Top RAG pick.**
2. **Qwen3-Reranker-0.6B** (Apache-2.0) — companion reranker; no native ollama/Strata serving path,
   needs a small llama.cpp harness. Flag: extra plumbing.
3. **bge-m3** — only if multilingual/hybrid sparse retrieval is needed (ollama serves dense-only).
4. Generator: **Qwen4-35B-A3B** (owned) is already ideal — 1M context, tiny KV (int8: 0.32GiB @32K,
   5.0GiB @256K, QWEN4_35B.md:85-86). Keep nomic-embed as fast English default.

## 2. Agentic orchestration (many small calls, tool use)
1. **Qwen3.6-35B-A3B UD-Q4_K_XL** (Strata `--family qwen36`, 22.9GB file, ~32GB RAM; MODELS.md:226) —
   the only family with documented multi-slot batching (`--parallel` 1–8, QWEN36.md:58-85); 1.1–1.6x
   aggregate on concurrent small calls. Solo ~64 tok/s w/ MTP on the 3060-hybrid → **~25–35 tok/s E**.
2. **Nemotron-3-Nano-30B-A3B UD-Q4_K_XL** (unsloth GGUF; ~15–17GB Q4 E) — 30B total / 3.5B active,
   128+1 experts, 1M ctx, "built for always-on agents" (NVIDIA dev blog; LCB 68.3, AIME 89.1 per
   onyx.app). → **~20–30 tok/s E**; Nemotron-3 on sm_61 is **unverified — test first**.
3. **Qwen3.5-4B** (ollama, ~2GB Q4, 262K ctx) — dense, fully VRAM-resident, **~35–55 tok/s E**; best
   latency tier for trivial calls (MMLU-Pro 79.1, onyx.app).
4. Caution: **Inkling-2-Mini** is strong at single-shot tool work (MCP Atlas 82.7) but weak at
   multi-turn constraint-following (MultiChallenge 50.0, ComplexConstraints 33.4 — thinkingmachines.ai)
   → keep for extraction-style calls, not long agent loops.
5. **Ornith-1.5-35B-A3B Q4_K_M** (`--family ornith`, 21.7GB, MIT; MODELS.md:252-266) — same engine/arch
   as Qwen3.6; quality vs Qwen undocumented in Strata docs → swap-in alternative, unverified.

## 3. Coding
1. **Coder IQ1_M** (Strata `--family coder`, shard 1 29.6GB, ~40GB RAM; MODELS.md:107-120) — 91% of
   Flash-Next SWE-bench Verified, 99% LiveCodeBench with half the experts; 8GB-card datapoint RX 5700 XT
   18–23 tok/s (OLDER_GPUS.md:334) → **~12–18 tok/s E**. Best coding-per-GB on Strata; weak outside
   code/CJK (MODELS.md:115).
2. **Inkling-2-Mini SQ-15** (14.3GB, MODELS.md:319) — SWE-bench Verified 79.2% (best sub-100B open
   model per mindstudio.ai/lmstudio.ai). No DFlash2 on Pascal → undrafted; consider `--turbo-max`
   tail-skip (+9–21% on 8–12GB cards, KL ~1.3e-2, INKLING_TURBO.md:28-37).
3. **Qwen4-35B-A3B GSQ-RCO-IQ2_S** (13.4GB, 2.75bpw; engine ≥0.1.76) — frees ~20GB RAM vs the
   UD-Q4_K_XL; in-file MTP block (0.5GB VRAM); 129 tok/s w/ MTP on R9700 (QWEN4_35B.md:398) →
   **~20–30 tok/s E**. Quality of Qwen4 GSQ quants is unpublished — **unverified**.

## 4. Text extraction / rewriting / classify
1. **Inkling-2-Mini SQ-10** (owned) — OmniDocBench 92.8% (best in its table, thinkingmachines.ai);
   vision reader runs on CPU on <24GB cards (~1–2s/picture at ~10 threads; QWEN36.md:50-54,
   MODELS.md:92-94). Keep as extraction default.
2. **Gemma 4 12B Q4** (ollama, ~7.3GB E) — dense, text+image+audio input, 256K ctx (benchlm.ai);
   fits wholly in 8GB VRAM → **~15–22 tok/s E**; frees all RAM; the only easy local audio input.
3. Qwen3.6-35B-A3B / Ornith for high-quality rewriting; **Ling-3.2-Air** for max-quality batch jobs.

## 5. Other: big quality / long context
- **Ling-3.2-Air SQ-96** (`--family ling-3.2-air`; inclusionAI 104B-A7.4B, 512 experts, 82.5GB file,
  ling32_family.py:3) — tier B/C on this box (~44GB RAM budget); measured tier C is 5–9 tok/s on a
  16GB budget (ling32_fit.py:24-25) → **~5–8 tok/s E** with ~44GB. MTP sidecar won't load in tier B
  below 32GB/s host link and is off ≤12GB cards (SETTINGS.md:861). Batch-only quality ceiling.
- Long context: Qwen4-35B-A3B (1M, cheapest KV) > Inkling (1M native, but Strata's 1M-elastic path is
  RTX-50-only, SETTINGS.md STRATA_INK_ELASTIC_1M / INKLING_SM120.md) > Gemma 4 12B (256K, KV tight
  in 8GB — E).

## Top picks (max 6)
1. **qwen3-embedding:0.6B** (ollama) — immediate RAG quality lift, zero cost.
2. **Qwen3.6-35B-A3B UD-Q4_K_XL** (Strata qwen36) — orchestrator: parallel slots + MTP, ~25–35 tok/s E.
3. **Nemotron-3-Nano-30B-A3B UD-Q4_K_XL** (ollama) — agentic small-MoE complement; verify sm_61 first.
4. **Coder IQ1_M** (Strata) — best coding-per-GB on this box.
5. **Inkling-2-Mini SQ-15** (Strata) — quality upgrade of the owned SQ-10 for coding/extraction.
6. **Gemma 4 12B Q4** (ollama) — multimodal (image+audio) transform workhorse, fully VRAM-resident.

## Ecosystem gaps
- No serving path for Qwen3-Reranker (rerank must be hand-rolled via llama.cpp).
- Dense mid-tier (Qwen3.6/3.8-27B) unusable here: dense 27B Q4 ≈ 16GB → RAM-bound ~2 tok/s E.
- Strata's docker `FAMILY` docs list omits `ling-3.2-air` (DOCKER.md:142) though the CLI accepts it.
- Inkling's DFlash2 drafter and 1M-elastic never engage on Pascal.
- Nemotron-3.5-Lightning (30B/3B, "always-on agents") has no confirmed GGUF yet — watch it.
