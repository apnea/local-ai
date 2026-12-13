# Lesson-author model candidates (research note, 2026-12-13)

Machine: i5-14400F, 64GB DDR4-2133 (49.7GB usable), GTX 1070 8GB (Pascal sm_61, 256GB/s, PCIe 3.0), Linux + Docker.
Stacks: Strata (docker, cuda12 flavor) and ollama; plain llama.cpp allowed where a candidate has no Strata family.
Workload (from the consumer repo): the model is the **Author** agent of the lesson production system
(`~/src/teaching/groups/aldona/.opencode/agent/lesson-author.md`): reads `lesson-spec.md` + shape rules + CEFR
descriptor CSV + markdown knowledge base, then writes long-form structured markdown — English (target) materials
with Polish translations/glosses, plan in English, CEFR B1, 15 vocabulary items, 3 functional structures,
6 ordered phases, timings summing to 60min, sourcing appendix (`lesson-author.md:95-99,113-150,173-201`;
`lesson-defaults.json`). A full author round moved ~79K tokens in / ~11.5K out per call chain
(`~/src/teaching/groups/aldona/COSTS.md:9`); per-call prompts stay well under 32K. It is NOT coding and NOT chat:
strong instruction-following on a large structured prompt, bilingual EN/PL generation, reliable markdown/table/card
formatting. Numbers marked **E** are extrapolations to this box, scaled from the local comparables in
`surveys/model-candidates.md:7-14` (RTX 3060 12GB + DDR4-3200 = Qwen3.6-35B-A3B hybrid 59.7 tok/s w/ MTP,
QWEN36.md:243-246) and the P40 sm_61 datapoint (decode 37-38 tok/s IQ3_S, OLDER_GPUS.md:328), at ~0.6-0.75 for our
slower RAM; spill-heavy decode is RAM-bandwidth-bound (~25-30GB/s effective).

Hard constraints applied: Pascal runs Strata's CUDA 12 engine, BF16 through fp32, expert mode 8 (OLDER_GPUS.md:26,65-70);
MTP drafting works on sm_61 (measured on sm_70 V100s, QWEN4_35B.md:184-191, acceptance 40.3%); DFlash2 needs sm_75+
in Strata — pre-Turing falls back to MTP (QWEN4_35B.md:297-322); Hy4-Flash SQ-64 needs 64GB RAM (MODELS.md:288-292) — out;
dense 27B/31B classes spill to RAM at ~2 tok/s (surveys/model-candidates.md:81) — out except as batch tiers;
upstream llama.cpp still compiles for sm_61 under CUDA 12/13 but prebuilt binaries often omit it (docker/model-runner
issue #970, github.com/docker/model-runner) — local builds must set `-DCMAKE_CUDA_ARCHITECTURES=61`.

## 1. Judge methodology (how to score lesson quality locally)

1. Pairwise blind comparison + rubric, not absolute scores: EQ-Bench Creative Writing v3 uses 32 prompts ×3 runs
   @ temp 0.7/min_p 0.1, a 21-dimension rubric scored by one judge, then sparse pairwise matchups → Elo, anchored
   to fixed models (DeepSeek-R1=1500, ministral-3b=200); pairwise was adopted because "a scoring rubric alone"
   lost discrimination at the top (eqbench.com/about.html; github.com/EQ-bench/creative-writing-bench).
2. Position/verbosity bias are the known judge failure modes; mitigations: swap answer order and require
   consistency, penalize length preference, blind model IDs (MT-Bench, arxiv.org/abs/2306.05685; JudgeLM,
   arxiv.org/abs/2310.17631). EQ-Bench also scores slop/repetition directly from text without an LLM —
   cheap, judge-free checks worth porting (Ozan card methodology, huggingface.co/arbazsiddiqui/Ozan-v1-12B-GGUF).
3. Judge model choice matters and provider-claimed eval numbers don't transfer: Scale's MultiChallenge is judged
   by Gemini 2.5 Pro (update note of 2026-02-03, labs.scale.com/leaderboard/multichallenge), and the gap between
   lab-reported and board scores is large (Qwen3.5-4B: 49% lab vs 25.1% board — benchmark-almanac.vercel.app/benchmarks/multichallenge).
   Trust independent runs over vendor claims (benchleader.com/benchmarks/scale_multichallenge: GPT-6.1 Sol 82.0 leads,
   Oct 2026).
4. The box's judge would be **GLM-5.3-Flash** (zai, 320B/18B-active MoE, 1M ctx, ~$0.15/$0.50 per 1M —
   huggingface.co/zai-org/glm-5.3-flash; build.nvidia.com/z-ai/glm-5-3-flash/modelcard; requesty.ai model page).
   Writing competence of the GLM line is excellent: GLM-5.3 sits 7th on EQ-Bench CW v3 at 2078 (benchleader mirror,
   2026-12-12; above Claude Opus 5.5 and Grok 4.7), and GLM-5.2 was the top open-weight Elo at 1745.8 (featherless.ai/blog/best-ai-for-creative-writing-2026).
   No published judge-benchmark for the Flash variant; z.ai's own model card used GPT-5.6-luna (medium) as judge for
   HLE — evidence they benchmark with LLM judges, not that Flash judges well (hf.co/zai-org/glm-5.3-flash footnotes).
   Polish competence of GLM is undocumented — calibrate before trusting it on PL-glossed material.
5. Better judge alternatives via API, all with judging provenance: Claude Sonnet 4.6 (the EQ-Bench judge since
   2026-03-01, eqbench.com/about.html), Gemini 2.5 Pro and successors (the MultiChallenge judge,
   labs.scale.com/leaderboard/multichallenge), GPT-5.6-luna (z.ai's judge). Judge suitability here is testable
   against the existing Lesson Reviewer reports as ground truth (`~/src/teaching/groups/aldona/.opencode/agent/lesson-reviewer.md`,
   reports/round-0N.md) — the repo's own A/B-severity rubric is the calibration set.

## 2. Candidates — dense, fully-VRAM-resident (Q4 ≤ ~8GB file)

1. **Qwen3.5-9B** (ollama `qwen3.5:9b`, 6.6-7.6GB, 262K ctx; unsloth MTP GGUFs exist) — best instruction-following
   evidence in class: IFEval 91.5, IFBench 64.5, **MultiChallenge 54.5**, INCLUDE 75.6, WMT24++ 72.6, MMLU-Pro 82.5
   (official card, huggingface.co/Qwen/Qwen3.5-9B). Hybrid linear attention → small KV. Qwen's Polish is mid:
   PLCC 53.17 for Qwen3.8 (syntalith.ai/en/blog/qwen3-8-vs-bielik-and-pllum, Dec 2026). MTP drafting on a 1070 is
   benchmarked by the sm_61 patch suite ("Qwen3.5-9B-MTP" on GTX 1070 FE, github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations).
   → **18-28 tok/s E**; not a Strata family (families: DOCKER.md:142) — serve via ollama/llama.cpp.
2. **Bielik-11B-v3.2-Instruct** (llama.cpp; official GGUF, Q4_K_M — on disk 2026-12-13: **6.41 GB** (6412.6M), settling the
   conflicting 6.7GB (llmconfigurator.com/en/models/bielik/bielik-11b-v3-2) vs 8.9GB (krakowiak.eu/frontier-labs/bielik/bielik-11b-v3.2-instruct) claims) —
   the Polish ceiling: PLCC **77** (2026-12-02) vs incumbent Qwen4-35B-A3B's 59.67 and Qwen3.8's 53.17
   (syntalith.ai, same page); 56 languages, Polish-focused CPT on 500B tokens, SFT 26M + GRPO RL
   (hf.co/speakleash/Bielik-11B-v3.2-Instruct); 32K context budget (card's vLLM/decision sections); Apache-2.0; the
   main model repo is gated, but the GGUF repo (`Bielik-11B-v3.2-Instruct-GGUF`, gated: false, verified 2026-12-13)
   downloads anonymously — shipped a **DFlash2 drafter GGUF** for llama.cpp
   `--spec-type draft-dflash` (hf.co/speakleash/Bielik-11B-v3.2-DFlash2-GGUF) — whether llama.cpp's dflash path
   runs on sm_61 is **unverified** (Strata's needs sm_75+, QWEN4_35B.md:299). → **18-25 tok/s E**. Risk: English
   prose/spec-compliance unbenchmarked (IFEval not published); 5th place overall of 150 models on a 20-task Polish
   suite in Q8_0 (redai.pl/lab/modele-obslugujace-jezyk-polski-rtx-5090).
3. **Gemma 4 12B** (ollama `gemma4:12b`, 7.7-8.0GB, 256K ctx, Apache-2.0 — Gemma 4 relicensed from the old Gemma
   terms, huggingface.co/google/gemma-4-12B; aiwiki.ai/wiki/gemma_terms_of_use) — multilingual generalist: MMMLU 83.4
   (12B, ollama.com/MobiusDevelopment/gemma-4-12B-it-qat-q4_0-gguf benchmark table), 140+ languages (ollama library
   readme). No published IFEval/MultiChallenge for the 12B; family's EQ-Bench CW datum is the 31B at 16.01 rubric
   (featherless.ai, 2026). → **15-22 tok/s E** (matches surveys/model-candidates.md:59). Also the base for
   the writing fine-tunes below.
4. Excluded from this tier: **Qwen3.5-4B** (IFEval 89.8 / MultiChallenge 49.0, hf.co/Qwen/Qwen3.5-9B table) —
   plausible but a strict quality subset of the 9B for +5 tok/s E; **PLLuM-12B-chat-2512** (PLCC 41.17,
   syntalith.ai) and **Nemotron-3-Nano-30B** (dense-ish MoE but post-training covers only 6 languages, no Polish —
   hf.co/unsloth/Nemotron-3-Nano-30B-A3B-GGUF card; sub-4-bit quants known-bad, repo discussion #4).

## 3. Candidates — MoE spill tier (30B-class, 3-4B active, RAM ~20-35GB)

1. **Incumbent: Qwen4-35B-A3B** (owned, Strata, MTP works on sm_61) — PLCC 59.67, the reference row every candidate
   must beat blind (GLOSSARY.md:58-67). Speed band from sibling survey: **25-35 tok/s E** w/ MTP.
2. **Qwen3.6-35B-A3B UD-Q4_K_XL** (Strata `--family qwen36`, 22.9GB, MODELS.md:224-228) — predecessor
   Qwen3.5-35B-A3B scored independent MultiChallenge 60.0 (scholarcompass.net/en/tasks/long-context/benchmarks/multichallenge;
   provider numbers run higher — Qwen3.5-397B claims 67.6, ollama.com/library/qwen3.5:9b-q4_K_M table); same engine path as
   Ornith (MODELS.md:252-266). Only worth testing if it outscores Qwen4 on the local rubric; **25-35 tok/s E**.
3. **Gemma 4 26B A4B** (ollama `gemma4:26b`, 16-19GB tags, 256K ctx) — 25.2B total / **3.8B active**, 128 experts 8+1,
   MMMLU 86.3, MRCR-128K 44.1 (ollama.com/library/gemma4 readme + model info table). Best "quality per active-param"
   MoE that fits; no MTP → no drafting. → **15-25 tok/s E**; llama.cpp MoE on Pascal got +40% from CUDA graphs
   (PR #27721, github.com/ggml-org/llama.cpp) — verify ollama's build picks it up.
4. **Nemotron-3.5-Lightning-30B-A3B** (unsloth GGUF day-zero, UD-Q4_K_XL ~20GB 4-bit, 1M ctx;
   unsloth.ai/docs/models/nemotron-3.5) — ships MTP **and** DFlash/DSpark drafters (same doc); sibling survey's
   sm_61 warning applies (surveys/model-candidates.md:33,74: Nemotron on sm_61 unverified). Agentic numbers
   trail Qwen3.6 on the Bolt-74B comparison table (GDPVal-AA-V2 18.26 vs 25.75; unsloth
   hf.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF) and Polish is unproven → low priority. **20-30 tok/s E**.

## 4. Writing-specialized fine-tunes (explicitly surveyed)

1. **gemma-4-12b-crownelius-writer** (SFT of gemma-4-12b-it, Unsloth, 3 epochs on ~1.8k Crownelius prose samples,
   Apache-2.0; hf.co/ewald1976/gemma-4-12b-crownelius-writer; GGUFs by mradermacher) — "mature, grounded" style shift;
   inherits Gemma 4 multilinguality; tiny SFT set → overfit and PL-drift risks. → **15-22 tok/s E**, same file class as Gemma 4 12B.
2. **Ozan-v1-12B** (QLoRA SFT ~17k low-slop examples + Gutenberg anti-slop DPO on **Mistral-Nemo-2407**;
   hf.co/arbazsiddiqui/Ozan-v1-12B-GGUF) — measured, not marketed: slop 5.30 / repetition 3.21 (lowest of the 12B
   field), craft ≈ 58.8/100 (+11.8 over base) on the EQ-Bench rubric (same card). Risks for THIS workload: 2024
   base → dated instruction-following, weak Polish, uncensored-data caveat (card "Notes"). Q4_K_M 7.5GB → **15-22 tok/s E**.
   Same-tier community fine-tunes it beat (Magnum-v4-12b, Gemma-3-Glitter/Starshine) are older-base — skip.
3. **Mistral-Small-Creative-24B** (slop 4.25 in Ozan's table) — dense 24B Q4 ≈ 14GB → RAM-bound ~2-3 tok/s E here; out.
4. Verdict: fine-tunes are **style overlays for the English materials step**, not author replacements — none
   publishes bilingual or spec-compliance evidence; test as a second pass on `materials.md` prose, not as the Author.

## 5. Batch-only quality tiers (minutes per lesson, not interactive)

1. **Ling-3.2-Air SQ-96** (`--family ling-3.2-air`, inclusionAI 104B-A7.4B; ling32_family.py:20) — MTP sidecar is off ≤12GB
   cards and never in tier C (SETTINGS.md:861); tier C measured 5-9 tok/s at a 16GB budget (ling32_fit.py, P2-RESULTS
   block) → **~5-8 tok/s E** with our ~44GB budget (surveys/model-candidates.md:64-66). Keep as the
   max-quality batch ceiling for overnight packs.
2. **Qwen3.5-122B-A10B** (81GB, 10B active, localaimaster.com/blog/qwen3-5-local-setup; MultiChallenge 60.0
   independent) — active-param read ~6GB/token Q4 → **~4-6 tok/s E**; only if Ling disappoints on quality. Disk-risky.

## Shortlist (ranked; verify locally before trusting any row)

1. **Qwen3.5-9B Q4_K_M** (ollama) — strongest measured instruction-following per byte in class, 262K ctx, MTP GGUFs
   proven on a 1070. Verify: PL gloss quality vs incumbent; KV at 32K in 8GB; ollama build's sm_61 kernel path.
2. **Bielik-11B-v3.2-Instruct Q4_K_M** (llama.cpp) — PLCC 77 doubles the incumbent's Polish score; the only
   Polish-first dense in range. Verify: exact GGUF size/quant, English spec compliance, gated-repo download,
   `--spec-type draft-dflash` on sm_61 (else run undrafted).
3. **Gemma 4 12B Q4** (ollama) — multilingual base with the richest fine-tune ecosystem; native system role +
   controllable thinking (ollama library readme). Verify: IFEval-class behavior on the lesson spec; long-prompt
   retention (MRCR 43.4 for 12B, MobiusDevelopment table) at 16-32K on 8GB VRAM.
4. **Gemma 4 26B A4B** (ollama) — MoE quality step-up at 4B-active speed. Verify: hybrid placement speed on Pascal,
   CUDA-graphs benefit, Polish gloss quality.
5. **crownelius-writer 12B** (llama.cpp/ollama hf.co pull) — cheap style overlay on the same VRAM budget as #3;
   test blind against plain Gemma 4 12B on materials prose only.
6. **Incumbent Qwen4-35B-A3B** (Strata, reference row) — every candidate must beat it pairwise-blind under the
   calibrated judge; also the latency incumbent at ~25-35 tok/s E.
7. **Ling-3.2-Air SQ-96** (Strata, batch tier) — overnight max-quality lane; ~5-8 tok/s E; only if judge ranks it
   above Qwen4 on full packs.

## Open questions (only local measurement settles these)

- Decode tok/s per shortlisted quant on THIS box (all **E** above), including ollama-vs-llama.cpp delta and whether
  ollama's CUDA build includes sm_61 (docker/model-runner issue #970 suggests prebuilts may not).
- Polish gloss/translation quality of Qwen3.5-9B, Gemma 4 12B/26B and the writer fine-tunes vs Bielik — no
  leaderboard covers bilingual EN→PL materials generation; needs the pairwise blind harness on real lesson packs.
- Whether Bielik's 32K budget and Gemma/Qwen KV footprints hold the full spec+KB prompt at 16-32K inside 8GB VRAM
  without spilling (KV math per model differs; hybrid-attention Qwen3.5 vs full-attention Bielik).
- sm_61 status of llama.cpp's dflash drafter (Bielik DFlash2 GGUF) and of Nemotron-3.5's DFlash/DSpark drafters —
  Strata's DFlash2 gate is sm_75+ (QWEN4_35B.md:299); llama.cpp's is undocumented for Pascal.
- Quant sensitivity of Bielik v3.2 (official Q4_K_M vs Q6_K) on PLCC-style tasks — the field shows Polish degrades
  faster than English under quantization (redai.pl: Bielik Q8 7.23 vs Q4 6.80 average).
- Whether GLM-5.3-Flash judges Polish-containing lesson material consistently (position-swap agreement rate)
  against the existing reviewer reports before it arbitrates the A/B comparisons.

## Appendix: candidate links (added 2026-12-13 for exploration)

| Candidate | Model / download page | Evidence & extras |
|---|---|---|
| Qwen3.5-9B | huggingface.co/Qwen/Qwen3.5-9B (card carries IFEval/MultiChallenge/INCLUDE tables) · ollama `qwen3.5:9b` | MTP GGUFs benchmarked on a GTX 1070 FE: github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations |
| Bielik-11B-v3.2-Instruct | huggingface.co/speakleash/Bielik-11B-v3.2-Instruct (gated) · DFlash2 drafter GGUF: huggingface.co/speakleash/Bielik-11B-v3.2-DFlash2-GGUF | PLCC leaderboard: huggingface.co/spaces/sdadas/plcc · size conflict: llmconfigurator.com/en/models/bielik/bielik-11b-v3-2 vs krakowiak.eu/frontier-labs/bielik/bielik-11b-v3.2-instruct · Polish suite: redai.pl/lab/modele-obslugujace-jezyk-polski-rtx-5090 · terms: bielik.ai/en/terms/ |
| Gemma 4 12B | huggingface.co/google/gemma-4-12B · ollama `gemma4:12b` | benchmark table incl. MRCR: ollama.com/MobiusDevelopment/gemma-4-12b-it-qat-q4_0-gguf |
| Gemma 4 26B A4B | ollama.com/library/gemma4 (readme has MMMLU/MRCR table) | llama.cpp CUDA-graphs +40% on Pascal MoE: github.com/ggml-org/llama.cpp/pull/27721 |
| crownelius-writer 12B | huggingface.co/ewald1976/gemma-4-12b-crownelius-writer (GGUFs by mradermacher) | base card: Gemma 4 12B above |
| Qwen4-35B-A3B (incumbent) | huggingface.co/Qwen/Qwen4-35B-A3B · github.com/QwenLM/Qwen4 | PLCC row measured 2026-12-05 on the sdadas/plcc leaderboard |
| Ling-3.2-Air SQ-96 | inclusionAI family on HF; Strata family docs local: `~/src/Strata/docs/ling32_family.py` | fit lines: `~/src/Strata/docs/SETTINGS.md:861`, `ling32_fit.py` |
| Ozan-v1-12B (rejected; slop methodology) | huggingface.co/arbazsiddiqui/Ozan-v1-12B-GGUF | slop/repetition measurement — cheap judge-free checks worth porting |

Benchmark / judge sources: PLCC leaderboard huggingface.co/spaces/sdadas/plcc ·
EQ-Bench CW v3 methodology eqbench.com/about.html + github.com/EQ-bench/creative-writing-bench ·
MultiChallenge labs.scale.com/leaderboard/multichallenge + benchleader.com/benchmarks/scale_multichallenge ·
EN/PL comparison syntalith.ai/en/blog/qwen3-8-vs-bielik-and-pllum ·
ollama sm_61 prebuild risk github.com/docker/model-runner/issues/970 ·
MT-Bench arxiv.org/abs/2306.05685 · JudgeLM arxiv.org/abs/2310.17631

Licensing flag (2026-12-13): Bielik's terms of use (v1.1, bielik.ai/en/terms/) ban
processing personal data and cover fine-tuned versions. Harmless for this thread's
fixtures; a wall if a Bielik-authored pipeline ever touches real student context.
