# Strata capabilities deep dive — what the engine can still give this box (research note, 2026-12-13)

Machine: i5-14400F, 64GB DDR4-2133 (49.7GB usable), GTX 1070 8GB (Pascal sm_61, 256GB/s, PCIe 3.0), Linux + Docker.
Stack: Docker `ghcr.io/niko1221/strata:latest-cuda12`, Strata **0.2.28**, engine 0.1.73 (`threads/inkling/experiment-log.md:4`,
`threads/qwen/experiment-log.md:4`). Local Strata docs describe release **v0.2.29** (2026-12-08, engine 0.1.74;
`~/src/Strata/docs/data/release.json`), so anything landed in 0.2.29/0.2.30 needs an image update first — 0.2.30
shipped 2026-12-12 with new Qwen4 engines 0.1.79 (github.com/Niko1221/Strata/releases/tag/v0.2.30).
Primary sources are the local docs (`~/src/Strata/docs/`, cited path:line); web only for releases and model cards.
Numbers marked **E** are extrapolations to this box, scaled from the local comparables in
`surveys/model-candidates.md:7-9` (RTX 3060 12GB + DDR4-3200 hybrid rows), at ~0.6-0.75 for our slower RAM.

Already used (do not re-litigate): VRAM-reserve, KV int8, CONTEXT, DFlash2 forced via `STRATA_INK_DRAFTER=dflash2`,
DRAFT_VOCAB=en (Inkling), MTP `--spec 3` + `STRATA_MTP_KEEP=1` (Qwen4), pinned-expert-arena, exchange-rotate,
dense-F32, TUNE/RETUNE — final stacks and verdicts in `threads/inkling/experiment-log.md:116-129` (chat 15.5 / code 24.7
tok/s) and `threads/qwen/experiment-log.md:88-99` (write 37.7 tok/s, prefill 525 tok/s).

Engine defaults already on for sm_61 (no action needed): wide dequantization, expert mode 8, the interleaved-matvec
`kIlRows_61` table (`OLDER_GPUS.md:249-254`), the prefill CPU share for chunks under 3,072 tokens on one CUDA GPU
(`DETAILS.md:1218`), and the PCIe-share-from-CPU-speed rule (`DETAILS.md:1222`). GP100-only opt-ins
(`STRATA_Q8_SM60`, `STRATA_DOWN_WS`, `STRATA_PATTN_SM60`, `STRATA_SELECT_LONG`, `STRATA_EXPERT_NIBBLE`) are cc 6.0
only, not sm_61 (`OLDER_GPUS.md:170-193,200-231`).

## A. Overlooked engine capabilities, ranked by expected mileage

### A1. DRAFT_VOCAB for the Qwen4 drafter — the Polish fix (likely the cheapest real win)

The MTP drafter can only propose tokens from a vocabulary subset; Docker's default is "picked from the container's
languages, else **cjk**" (`DOCKER.md:151`) — and a bare container has no locale signal, so our Qwen4 drafter is
almost certainly proposing from the CJK subset. Measured on an RTX PRO 5000: Polish 188.4 → 203.2 tok/s with
`latin`, English unchanged (265.2 → 266.0) (`DETAILS.md:390`); `latin` "adds German, Spanish, French and Polish
together". For the lesson-author workload (Polish glosses/translations on every lesson) this is a one-env-var fix:
`DRAFT_VOCAB=latin` in compose. Pascal: not a factor — this is a drafter-vocab table, measured working through MTP
on this class of setup. Expected: acceptance recovery on PL-heavy output; English neutral. **Measure locally:**
MTP accept-rate and tok/s on a Polish-gloss lesson fixture, cjk vs latin vs en.

### A2. STRATA_ROUTE_TAIL_SKIP=7 on Qwen4 — the spill-box speed switch we never tried

A missed expert routed at rank ≤7 by every token of a verify window is neither copied nor computed. Applies on
CUDA with one GPU, **not** when experts all fit VRAM, not with `--batch` (`DETAILS.md:1244-1247`) — i.e. exactly
our hybrid-spill case. Measured on UD-Q4_K_XL (RTX 5090, DFlash2): decode ×1.29 mean (×1.16-1.40 by kind) with all
experts in RAM, ×1.24 with a 40GiB resident budget; KL against exact routing 0.0126-0.0133, top-1 agreement
97.2-97.3% (`DETAILS.md:1258-1271`). It is deliberately forced off: setup writes `=0` into Unsloth run configs and
Docker states "the route tail skip ... is off in the container, as everywhere" (`DOCKER.md:161`); our own env must
set it (`STRATA_SET="STRATA_ROUTE_TAIL_SKIP=7"`). The quality cost is real (KL ~1.3e-2, same order as Inkling turbo-max)
— this is a **daily-driving/draft-lane** lever, and a candidate to A/B on the lesson rubric before trusting it
for Author work. Pascal: not architecture-gated (CUDA + gfx1200/1 only).

### A3. Qwen4 Loop adapter (2-step recurrent depth) — the quality lane on the incumbent

`LOOP` is documented as a Docker env, "Qwen4-35B-A3B only: `on` runs the model's recurrent-depth pass twice per
word (the Loop file, 147 MB, is downloaded once)" (`DOCKER.md:150`). The launcher row describes it as "performance
will be slower but the quality of response will be higher with much less thinking" (`SETTINGS.md:882`); the
engine gates it per build/backend via `LOOP_READY` — in the 0.2.29 tree `("gguf","cuda"): True`, i.e. our
UD-Q4_K_XL on CUDA is Loop-ready (`terminal/strata_control/qwen4_family.py:203-204`), with the engine flags
`--loop-adapter FILE --loop-passes 2 --loop-coda universal` (`SETTINGS.md:890,895` — the run-config row also
  notes "the UD-Q4_K_XL build also starts without the draft layer while Loop is on"; the generic loop machinery —
zero weight duplication, ~268 MiB adapter VRAM at T=2, per-request `loop_passes` control — is
`LOOPED_ADAPTER.md:7-26,50-61`). Hard trade-offs: **the draft layer is off while Loop is on** and **Loop runs one
request at a time** (`qwen4_family.py:205-206`), and it re-reads the core layers twice, so decode roughly halves
**E** (~18-20 tok/s from our measured 37.7). Note the SETTINGS table still labels the launcher `--loop` row
"COMING SOON (not in this release)" (`SETTINGS.md:882`) while the family table + Docker row say it ships — treat
availability on our 0.2.28 image as **unverified**; check for the Loop download/`--loop-adapter` in the engine
start line. Use case: the lesson Author lane, where quality per call matters more than latency.

### A4. `--prefill-head-alias` — built for 8 GB cards, unmeasured off-Windows

Lends the output head's VRAM to the prompt path so the prefill chunk can double: on an 8 GB card, 29.8K-token
prefill went 292.5 → 667.1 tok/s (chunk 512 → 2048), and in a 2,649-request agent loop prefill median +125%,
decode median +19% (+6% against the default's fast stretches) (`PREFILL_HEAD_ALIAS.md:16-27,116-127`;
`DETAILS.md:1289` lists it as "For 8 GB cards"). Costs ~0.6-0.75 s on short reads (`PREFILL_HEAD_ALIAS.md:54-66`).
Constraints: `--serve`, one GPU, `--mtp`, no `--batch`/layer-split/pipeline-windows, native output head
(`PREFILL_HEAD_ALIAS.md:48-50`). **Explicitly not tested: Linux, and models other than Flash-Next IQ3_XXS**
(`PREFILL_HEAD_ALIAS.md:164-170`) — a genuine experiment for our Qwen4 (does the UD build's head qualify?) and
Inkling. If it ports, the lesson-author's 10-32K prefills (currently 525 tok/s) are the direct beneficiary.

### A5. Speculative/verify-window tuning on Qwen4 we never measured

- `STRATA_SPEC_COST=1` (cost-aware MTP window): +2.4-4.9% decode on Qwen4 GSQ builds, "text identical in all 10
  starts"; Control writes it into GSQ-RCO-IQ2_S/IQ3_S run configs **only** — "the UD builds ... are untouched"
  (`QWEN4_35B.md:429-431`). Free to try on our UD stack.
- In-file blk.40 drafter: the published files carry the MTP block (`blk.40`, Q4_K, 0.49 GB) and Control packs it
  with `qwen4_mtp_rt.py --gguf <file> --out mtp-rt-blk40 --experts native` at **545-576 MiB VRAM**
  (`QWEN4_35B.md:379-381`), vs the 962 MiB our prepared sidecar took (`threads/qwen/experiment-log.md:58`). ~400 MiB back
  on an 8 GB card is real expert-cache room. The recipe is written for the GSQ files; running it against the UD
  shard's blk.40 is **unverified**.
- `--spec` depth: Control default `--spec 3` measured best of 2/3/4 on one R9700 (`QWEN4_35B.md:402-405`); our
  stack uses 3 already. `STRATA_MTP_STAGE0=1` pins the drafter on the first card (`QWEN4_35B.md:182`).
- KV variants beyond int8: fp8 (KL 0.0080), k8v4 (0.0101, 23% less KV memory), q4_0 (0.0113) exist
  (`QWEN4_35B.md:85-89`, `DETAILS.md:250-252`). At 32K the whole KV is 0.32 GiB int8, so the win is ~70-230 MiB
  of VRAM for expert slots — marginal, but free. int8 stays the prefill-fastest; do not expect decode movement.

### A6. Inkling-specific levers never measured on this box

- **KV FP8**: `--kv auto` picks **FP8 on every CUDA card** (KL 0.005 vs FP16, half the bytes; "at most 1-3%
  slower on cards without native FP8") (`INKLING_KV.md:8`). Our tuning only measured fp16 vs int8 (both neutral,
  `threads/inkling/experiment-log.md:52-60`) and pins `KV=fp16`; FP8 frees ~250 MiB at 32K — room the drafter veto
  (`threads/inkling/experiment-log.md:74`) competes for.
- **turbo-max / cold=1 tail skip**: on 8 GB cards plain decode +18-21% (RTX 5060 8GB), +9% (3070 8GB) at KL
  ~1.3e-2-2.6e-2 (`INKLING_TURBO.md:33,36-37`); the advanced `cold=1` variant (skip only off-card experts) gave
  **+4-6% on 8 and 12 GB cards at KL 2e-3-4e-3** (`INKLING_TURBO.md:59-61`) — a much better quality/price point.
  Gains were measured **plain decode**; interaction with our forced DFlash2 is unmeasured.
- **Cold-expert lane probe**: the engine times CPU-lane vs copy-in lane per start (0.2.26 rule: three rounds,
  median, CPU kept when < 0.95× copy-in; `INKLING_KV.md:83-97`). Our experiment logs never recorded which lane won.
  On DDR4-2133 + 16 threads, `STRATA_INK_THREADS` and the lane choice are the difference between the 0.2.26
  reporter's 16 vs 18.3 tok/s on a quota-limited 3070 box (`INKLING_KV.md:91-96`). **Measure locally:** read the
  lane lines in the engine log; A/B `STRATA_INK_EXACT=0/1`.
- **Elastic expert pool + VMM KV** (0.2.25): hybrid loads went 4.5 → 20.5 tok/s at 128K on Rams-short cards
  (`INKLING_KV.md:52-61`) — relevant only if we raise Inkling context past 32K; at 32K "short contexts are
  unchanged".
- **Thinking effort is a quality dial**: Inkling is trained with numeric effort 0-0.99 (default low=0.2), with
  per-level budget caps and request-level overrides (`MODELS.md:375-406`). The lesson Author lane never measured
  effort ≥ medium; Claude Code's default 31,999-token budget is held to 8,192 (`MODELS.md:398-401`).

### A7. Arena/adaptive-tier opt-ins (cheap A/Bs, P100/A4000-class evidence)

All opt-in, one GPU, no batch (`DETAILS.md:1279-1307`): `STRATA_ADAPT_OVERLAP=1` (+4.4-8.3% on A4000/P100 arenas,
6/6 pairs; loses on fast Windows cards — `DETAILS.md:1769`), `STRATA_ADAPT_LAG=2` (+3.5% P100; +7.9% on a
DDR3/Xeon + PCIe 3.0 x8 box — `DETAILS.md:1768`), `STRATA_PCIE_BALANCE=1` (+5.6% A4000 arena, 5/5; −1.6% 3060
resident — `DETAILS.md:1770`), `STRATA_ADAPT_FETCH=1|2` (+5.0-10.2% with a small cache + pcie-frac;
`DETAILS.md:1283`), `STRATA_EMB_REUSE_ACCOUNT=1` (prompt +3.9% on a 3060 — `DETAILS.md:1772`),
`STRATA_PF_GROUP_SCRATCH=1`+`STRATA_PF_HC_REGION=1` (+7-11% prompt on an emulated 8 GB card with CPU share off —
`DETAILS.md:1299`), `STRATA_PREFILL_ROUTED_STREAM=1` (5-20% faster fresh reads, byte-identical replies in the
deterministic lane — `DETAILS.md:1343-1355`). None is Pascal-excluded; all are single-machine measurements —
ours is exactly the machine class (small VRAM, slow host link, big RAM) that the positives came from.

### A8. Prompt/prefix caching for the lesson pipeline

The Author call chain moves ~79K tokens in per round (`threads/lesson-author/survey.md:10`) against a largely
**shared** prefix (spec + shape rules + CEFR CSV + KB). Levers: `--prompt-cache`/`--prompt-cache-every` plus the
opt-in near-tail checkpoint `--prompt-cache-tail` (`PROMPT_CACHE_TAIL.md:1-15`); `STRATA_CACHE_MESSAGE_BOUNDARY=1`
saves a checkpoint at the previous turn boundary (prefixes ≥8,192 tokens, first-edit time −33% in the reporter's
combined arm — `MESSAGE_BOUNDARY_CACHE.md:15-17,35-50`); a two-agent test with the conversation cache went 0% →
91% prefix reuse and 11 s → 3 s follow-ups (release-notes-0.2.3.md:13). The last two carry draft-PR caveats
("keep as draft until validated" — `MESSAGE_BOUNDARY_CACHE.md:57-66`). `--lookup-max-t` (prompt-lookup windows to
16 while MTP stays) is **on by default at 12** in the serve engine on one GPU without DFlash2/batch
(`DETAILS.md:1298`) — verify it is actually on in our logs; file-rewrite turns gained +11-18%.

### A9. Niche but real

- `--deterministic` (≈3% decode cost) makes temperature-0 runs byte-stable by pinning expert placement and window
  sizes (`DETERMINISTIC.md:13-17,36`) — the right mode for the pairwise-blind judge harness
  (`threads/lesson-author/survey.md:25-51`), not for daily use.
- `logit_bias` (CUDA/HIP/Metal, works with MTP verification; the draft model is not biased, so large ban-lists
  cost acceptance — `LOGIT_BIAS.md:3-6,72-75`) can hard-ban markdown-breaking tokens per request. Not available on
  the qwen36 engine path (`QWEN36.md:135-136`); Qwen4 availability unverified.
- `expert_profile_save` persists the learned routing profile across restarts — "a profile learned from one kind of
  text speeds that kind up" (`DETAILS.md:444-449`). The lesson workload's routing is consistent; one profile per
  workload is the documented pattern.
- `STRATA_L3_PF=1` router-prefetch by CPU workers: +5.8-6.0% decode on a 3090/DDR4 box, one machine, needs a
  native pack with experts in RAM + AVX2 (`DETAILS.md:1288`) — plausibly our case, unverified for GGUF builds.
- Ling-3.2-Air batch lane has unmeasured caps: `--cpu-coexec N` (CPU threads on off-card experts, **answers stay
  identical**), `--expert-skip medium` (+9-11% in tiers B/C, ~1 word in 60 differs), `--turbo-ssd`
  (`SETTINGS.md:845-847`).
- Ops: `--idle-unload`, `--min-free-vram-mib`, `POST /unload`, lazy start give the 8 GB back between sessions
  (`DETAILS.md:410-435`); `"vram_elastic": true` shrinks/grows the expert cache per request
  (`DETAILS.md:437-442`, VRAM_ELASTIC.md).

### A10. Documented but Pascal-excluded or N/A here (do not spend time)

- **DFlash2 for Qwen4** needs sm_75+; pre-Turing falls back to MTP (`QWEN4_35B.md:299-322`) — known. (Inkling's
  DFlash2 does run on sm_61 — our own R4 — so the gate is per drafter geometry, not per feature.)
- **KVA** fast-prompt approximation is Flash-Next-shaped only (48 layers/512 experts; other shapes log "NOT
  applied"; `STRATA_KVA_ANY_MODEL=1` is research-only) (`KVA.md:43-54`) — but it **was measured on a Tesla P100**
  (sm_60): prompt +12% @14K, +20% @30K, split 36 (`KVA.md:31-33`). If we adopt Flash-Next (B1), KVA is the
  lesson-prefill accelerator; single GPU, no DFlash2, no batch (`KVA.md:51`).
- **EXPDEC** (`STRATA_EXPDEC=1`, bitwise expert-decode kernel, +1.1% end-to-end — `EXPERTDEC.md:3-6,105-108`) is
  documented under "CUDA opt-in kernels (sm_80 and newer)" (`DETAILS.md:1309-1318`) and measured on sm_75/sm_86;
  its format list (IQ2/IQ3 gate-up, Q2_0 down) doesn't cover our UD-Q4_K_XL's K-quants anyway. Pascal: unverified,
  low value.
- **GDN fast paths** (tensor-core/chunked recurrence) are sm_80+; Pascal gets the fallback kernels, and the
  extra knobs act only in `STRATA_EXPERIMENTAL_SM60` builds on cc 7.0 (`GDN_CONTRACT.md:62-72`). N/A.
- **KV_PREFETCH** (5.3% prefill @32K when KV lives in RAM) and **DISJOINT_EXPERT_CACHE** (needs a helper GPU) and
  **BATCHED_DMA** (experimental, +1.3% transfer, Linux untested) — draft-PR status or inapplicable
  (`KV_PREFETCH.md:15,44-57`; `DISJOINT_EXPERT_CACHE.md:4-15`; `BATCHED_DMA.md:45-63,105`).
- **NVFP4**: NVIDIA-only and non-RTX-50 cards "run NVFP4 at 8-bit precision" (`MODELS.md:197-198`) — no benefit
  on Pascal; ~80 GB RAM anyway.
- `STRATA_IQ_STAGE_TABLES=1`: Pascal-listed but showed no end-to-end change on P100 and 3-13% *slower* on a
  3090 Ti (`OLDER_GPUS.md:137,167-169`). Skip.

## B. Runnable-but-unsurveyed models

Full family list (Docker `FAMILY` + family modules + docs): `qwen` (Qwen3.8-Flash-Next ISTA packs), `swift`,
`coder`, `unsloth`, `gyro`, `nvfp4`, `orca` (manual), `qwen36`, `ornith`, `hy4-flash`, `inkling-2-mini`
(`DOCKER.md:142`), plus `qwen4-35b-a3b` and `ling-3.2-air` (SETTINGS.md Qwen4/Ling sections, lines 834-899;
`custom_models.py:11-15` maps all twelve). The Docker `FAMILY` row itself omits `ornith`, `qwen4-35b-a3b` and
`ling-3.2-air` — a docs gap, consistent with the one noted in `surveys/model-candidates.md:82`.
Already surveyed: qwen36, ornith, coder, ling-3.2-air, inkling (all builds), qwen4 GGUF+GSQ-RCO-IQ2_S
(`surveys/model-candidates.md`, `threads/lesson-author/survey.md`).

**Not surveyed, plausible on this box (ranked):**

1. **Qwen3.8-Flash-Next ISTA packs (`--family qwen`)** — the engine's flagship and the biggest unsurveyed lane.
   Q2_0 needs 37.6 GB RAM+VRAM and IQ2_XS 39.2 GB; "with 64 GB of RAM every size fits" (`MODELS.md:40-46,76`);
   shard 1's experts go to RAM, the 29 GB PLE lookup stays on SSD (`MODELS.md:62-66`). Model: 125B-A6B + 51B
   n-gram + 4B MTP, 512 experts/10+1 active, 48 layers (36 GDN + 12 QSA), 262K→1M ctx
   (huggingface.co/Qwen/Qwen3.8-Flash-Next). Quality: beats Qwen3.7-Plus (397B) and DeepSeek-V4-Flash on agentic
   coding (DeepSWE 58.7, SWE-bench Pro 62.5 — same card). Speed comparable: Q2_0 on an RTX 3060 12 GB decoded
   65.5-67.1 tok/s (`GYRO.md:74-77,296-298`) vs qwen36's 59.7 (`MODELS.md:244`) → **~38-45 tok/s E with MTP draft
   4** on this box — i.e. possibly *faster than our measured Qwen4 37.7 at higher quality*. Risks: PLE rows are
   read per token from SSD (`GYRO.md:39-40`) — our drive class is unrecorded; download 66-76 GB
   (`MODELS.md:87`); IQ3_XXS (47 GB, `MODELS.md:44`) does not fit 49.7 GB with an OS. Flash-Next's DFlash2 pack
   ships in 0.2.29 assets (`docs/data/release.json`) but its sm-floor on Pascal is undocumented; MTP is the
   default drafter.
2. **Qwen4-35B-A3B .strata builds: Compact / Balanced / Ultra** (`SETTINGS.md:884`) — never surveyed; we only ran
   the Unsloth GGUF. Same-next-word as the original: Compact 89.3%, Balanced 96.8%, Ultra 97.6% (36 prompts,
   strata-engine HF card via airunlab.com/en/local-ai/strata/). Sizes 11.49/22.64/28.08 GB; in-file MTP drafter
   (576 MiB, `SETTINGS.md:885`); PLE table Q4/Q8 chosen by RAM fit (`SETTINGS.md:883`). 0.2.28's engine gave
   Balanced 1.35× decode (1.52× with draft) and 1.96× 16K-prompt vs the prior engine on an RTX 3060 (v0.2.28
   release notes, github.com/Niko1221/Strata/releases/tag/v0.2.28); 0.2.30 ships v3 files and makes the
   main-engine route the default when the tier doesn't fit the card on NVIDIA
   (github.com/Niko1221/Strata/releases/tag/v0.2.30). Balanced v3 (24.9 GB) on our 49.7 GB is the natural A/B
   against the UD-Q4_K_XL incumbent.
3. **Qwen4 GSQ-RCO-IQ3_XXS / IQ3_S** (`QWEN4_35B.md:352-377`) — the surveys only priced IQ2_S. IQ3_S (16.61 GB,
   3.50 bpw) with the in-file drafter + default-on `STRATA_SPEC_COST` measured 145.9/127.4 tok/s (code/prose) on
   an R9700 (`QWEN4_35B.md:407-418`) → **~22-30 tok/s E** here, at higher fidelity than IQ2_S; frees ~18 GB RAM
   vs the UD pair.
4. **Swift 1.5 (`--family swift`)** — Flash-Next fine-tune that "thinks much shorter before answering, with about
   the same quality"; same RAM/speed as the same ISTA size (`MODELS.md:122-130`). Strata's own check: 8/8
   reasoning questions, 1,234 output tokens in 28 s vs the original's 2,682 in 46 s (`DETAILS.md:1828-1829`).
   For agent-ish workloads the shorter thinking is an *effective* speed multiplier no decode number captures.
   IQ2_XS fits our RAM like Q2_0/IQ2_XS above → **~38-45 tok/s E, fewer emitted thinking tokens**.
5. **Gyro-S / Gyro-M (`--family gyro`)** — trellis-coded experts; weights 27.6 / 35 GB (`GYRO.md:33-37`) — fits.
   Gyro-M ≈ IQ3_XXS quality (KL 0.157 vs 0.157) with ~20% less GPU memory (`GYRO.md:66`); on an RTX 3060 Gyro-M
   decoded 54.8 vs Q2_0's 65.5 (`GYRO.md:74-77`) → **~33-41 tok/s E**. Pascal: the cc 6.0 trellis variant
   (`STRATA_TQ_STAGE`) gave +30% on a P100 and lives in the CUDA 12 packages (release-notes-0.2.2.md:37;
   `GYRO.md:96`); sm_61 itself unmeasured. Risks: the 28 GB n-gram table is read row-by-row from SSD per token
   (`GYRO.md:39-40`); Gyro-M's dense Q8_0 matvecs are 26% of decode GPU time (`GYRO.md:79-81`).
6. **Unsloth Flash-Next UD-IQ4_XS..Q8_0** (72-136 GB RAM for experts, `MODELS.md:140-146`) and **NVFP4**
   (~80 GB RAM, `MODELS.md:197`) — out on 49.7 GB. **Hy4-Flash SQ-64** (64 GB planning, `MODELS.md:290`) — out.
   **OrcaRouter Uncensored IQ3_XXS** (`MODELS.md:211-214`) — manual conversion; only if an uncensored lane is
   ever needed.
7. Quant formats Strata runs: native `.strata` SQ-* (SF4+MX8), ISTA GSQ-RCO (per-tensor type choice),
   Unsloth UD K-quants, agentionai Gyro trellis (TQ2_T/TQK6/TQK7 + Gyro-L pair-trellis, `GYRO.md:42-45`),
   NVIDIA NVFP4, plain Q4_K/Q6_K/Q8_0/IQ1_M GGUF. Nothing newer added by 0.2.29/0.2.30 — both releases change
   Qwen4 files/engines only; "other engine families (Flash-Next, Ling, Inkling, HY4, DeepSeek) are carried over
   unchanged" (github.com/Niko1221/Strata/releases/tag/v0.2.30). DeepSeek V4.1-Flash remains dropped
   (DEEPSEEK41.md:3-5).

## C. Adapting a model Strata doesn't list

Two tiers, with different cost:

- **Tier 1 — custom builds (no code):** any fine-tune, merge, or third-party quantization of a family the engines
  already run. Point `strata launch --model-path` (or the app's local-files screens) at the files; Strata writes
  one run config `strata-<family>-custom-<name>.json` with `"custom": true` and never touches the files
  (`custom_models.py:3-15`; release-notes-0.2.23.md: "Your own model files ... `.gguf` for Qwen3.8-Flash-Next and
  Qwen3.6-35B-A3B, `.strata` for HY-4 Flash, both for Inkling-2-Mini"). The gate is the **file's architecture
  tag**: it must be one the engine parses (e.g. `qwen4exp`, `qwen35moe`), and every quant type in the file must
  have kernels — the GSQ enablement shows the pattern (IQ2-class down experts and IQ1_S gate/up needed dedicated
  kernel PRs, `QWEN4_35B.md:369-374`). Consequence for our shortlists: Bielik-11B (dense llama arch) and
  Gemma-4-26B-A4B (non-family MoE) stay ollama/llama.cpp-only; a *Qwen4-35B-A3B fine-tune* or *Qwen3.6-arch
  merge* would run day-one as a custom build.
- **Tier 2 — a new architecture:** needs (a) engine shape support — Qwen4 entered as a geometry build
  (`-DSTRATA_GEOMETRY=q4_lite`, `QWEN4_35B.md:10-13`) and ships as its own engine package per family
  (`CAPABILITIES.md:9`; per-family engine programs listed in the appinn table,
  appinn.com/strata-0-2-30), (b) a family module in `terminal/strata_control/` — the existing ones
  (`qwen4_family.py`, `inkling_family.py`, `ling32_family.py`, `hy4_family.py`) show the required surface:
  FAMILY id, pinned MODEL_FILES with sizes/SHA-256, `offered_builds`/`default_build_for` fit rules, engine-flag
  plumbing for MTP/Loop/vision (`qwen4_family.py:24,181,113-121,212-240`), and (c) kernel coverage on the sm
  floor — ready-made CUDA 12 packages cover sm_60/61, CUDA 13 dropped Pascal (`OLDER_GPUS.md:25-26,65`).
  There is **no dedicated "author a family" doc**; the documented entry points are the source checkout
  (`MODELS.md:414` → SOURCE_INSTALL.md) and the conversion-tool pattern (`qwen4_split_gguf.py` +
  `iq_pack.py --compat-bf16` + `mtp_*_rt.py`, `QWEN4_35B.md:19-35,169-182`). Feasibility verdict: adapting a
  *quant* of a known arch = minutes; adapting a new architecture = an engine project (kernels + geometry +
  family module + drafting), not a config exercise.

## D. Extra mileage on the two owned models

**Inkling-2-Mini SQ-10** (final stack: DFlash2 forced, fp16 KV, 32K — `threads/inkling/experiment-log.md:118`):

| Lever | Evidence | Expected |
|---|---|---|
| `KV=fp8` (auto default) instead of pinned fp16 | `INKLING_KV.md:8` (KL 0.005, half bytes; ≤1-3% slower sans native FP8) | ~250 MiB VRAM back at 32K; may matter to the drafter fit-veto; decode ~neutral |
| `cold=1` tail skip (advanced) | `INKLING_TURBO.md:59-61` (+4-6% on 8/12 GB, KL 2-4e-3) | small decode win at low quality cost; unmeasured with DFlash2 on |
| `--turbo-max` | `INKLING_TURBO.md:33,36` (+18-21% on 8 GB cards, KL 1.3e-2-2.6e-2) | daily-driving lane only |
| SQ-15 instead of SQ-10 | `MODELS.md:319` (14.3 GB "flagship quality"); SWE-bench 79.2% per `surveys/model-candidates.md:47-49` | quality up; more spill → decode down **E**; already shortlisted |
| effort ≥ medium for Author calls; budget caps | `MODELS.md:375-406` | quality dial never measured on this workload |
| lane probe / `STRATA_INK_THREADS` audit | `INKLING_KV.md:83-97` | confirm CPU vs copy-in lane on our RAM/PCIe |

**Qwen4-35B-A3B UD-Q4_K_XL** (final stack: MTP `--spec 3`, KV int8, vram-reserve 256 — `threads/qwen/experiment-log.md:90`):

| Lever | Evidence | Expected |
|---|---|---|
| `DRAFT_VOCAB=latin` | `DOCKER.md:151`, `DETAILS.md:390` (Polish +8% measured) | PL-gloss decode up, EN neutral |
| `STRATA_ROUTE_TAIL_SKIP=7` | `DETAILS.md:1258-1271` (×1.24-1.29, KL ~1.3e-2) | fastest lane; quality-gated |
| Loop adapter (MTP off, serial) | `DOCKER.md:150`, `SETTINGS.md:882,897`, `qwen4_family.py:203-207` | quality lane; ~½ decode **E**; availability on 0.2.28 unverified |
| `STRATA_SPEC_COST=1` | `QWEN4_35B.md:429-431` (+2-5%, text identical; not written into UD configs) | free small win |
| blk.40 in-file drafter (576 MiB) | `QWEN4_35B.md:379-381` vs our 962 MiB (`threads/qwen/experiment-log.md:58`) | ~400 MiB VRAM for experts; recipe unverified on UD |
| KV fp8/k8v4/q4_0 | `QWEN4_35B.md:85-89` (KL table) | 70-230 MiB VRAM; decode ~flat |
| prefill chunk 1024/2048 (down, not up) | hybrid chunk table `QWEN36.md:100-113` (3060: chunk 4096 read +5% prompt, **decode −13%**) | our Q3 only tested 8192 up (`threads/qwen/experiment-log.md:78-86`) |
| `.strata` Balanced v3 or GSQ-RCO-IQ3_S | section B2/B3 | candidate replacement, not just a knob |
| `--parallel 2` for side calls | hybrid evidence: aggregate ~neutral with MTP (0.99-1.15×, `QWEN36.md:206-218`) but "a second user starts at once" | latency, not throughput |
| `expert_profile_save` | `DETAILS.md:444-449` | persistent hit-rate for lesson routing |
| `--effort off` for extraction-style calls | `SETTINGS.md:880` | faster trivial calls in agent loops |

## Ranked opportunity list

| # | Opportunity | Expected gain / feasibility | What to measure locally |
|---|---|---|---|
| 1 | `DRAFT_VOCAB=latin` on Qwen4 | PL decode +~8% E; one env var | MTP accept + tok/s on a Polish-gloss fixture (cjk vs latin) |
| 2 | Try Qwen3.8-Flash-Next Q2_0/IQ2_XS (family `qwen`) | ~38-45 tok/s E at flagship quality; 66-76 GB disk, PLE-on-SSD risk | decode/prefill vs Qwen4; SSD read behavior (`--ple-io`, `--stats` file-tier lines); lesson-rubric quality |
| 3 | `STRATA_ROUTE_TAIL_SKIP=7` on Qwen4 | ×1.2-1.3 decode E; one env var; KL ~1.3e-2 | tok/s + judge score on real lesson packs; keep for daily lane if rubric-neutral |
| 4 | Qwen4 `.strata` Balanced (v3) / GSQ-RCO-IQ3_S as incumbent replacement | quality-per-tok/s up; in-file drafter frees ~400 MiB | head-to-head vs UD-Q4_K_XL: decode, prefill, RAM, rubric |
| 5 | Qwen4 Loop adapter for the Author lane | quality up, ~½ decode E; needs image ≥ loop-ready build | rubric score vs MTP stack at temperature 0; confirm LOOP env engages on 0.2.28 |
| 6 | `--prefill-head-alias` (Qwen4) | prefill up to +125% E on 8 GB; Linux untested | 10-32K prefill tok/s, short-read penalty, stability over a day |
| 7 | Inkling: KV fp8 + `cold=1` + lane audit | small, cheap, independent | decode + drafter-veto behavior; engine-log lane lines |
| 8 | Arena opt-ins batch (A7 list) | +4-8% E each on P100/A4000-class evidence | interleaved A/B pairs per switch, decode + prefill |
| 9 | Prompt-cache stack for the lesson pipeline (`--prompt-cache-tail`, boundary cache, lookup-max-t verify) | turns 79K-in chains into partial rereads E | reused-token % in `/metrics` across a real author round |
| 10 | Swift 1.5 IQ2_XS (short-thinking Flash-Next) | same speed class as #2, fewer emitted tokens E | end-to-end wall time on agentic chains, quality parity check |

## Open questions (only local measurement settles these)

- Does the 0.2.28 image engage `LOOP` for UD-Q4_K_XL, and what does Loop do to decode/RAM on sm_61 + spill?
- Is the Qwen4 blk.40 in-file drafter packable from the UD shards (`qwen4_mtp_rt.py --experts native`), and does
  it pass the fit check `STRATA_MTP_KEEP=1` currently satisfies?
- Which cold-expert lane (CPU vs copy-in) did Inkling pick here, and does `STRATA_INK_THREADS` move it?
- Does `--prefill-head-alias` run on Linux + Qwen4 (head present? graphs stable?) — the doc tested only
  Windows + Flash-Next IQ3_XXS (`PREFILL_HEAD_ALIAS.md:164-170`).
- What is our drive class under the PLE-per-token read pattern (Flash-Next/Gyro), and does `--ple-io ram` ever
  fit alongside 37.6 GB of weights on 49.7 GB?
- Do the arena opt-ins (A7) behave on sm_61 as on the P100/A4000 comparables, and does `STRATA_L3_PF` accept a
  GGUF build at all?
- Does `logit_bias` work on the Qwen4 GGUF path (documented refused on qwen36, `QWEN36.md:135-136`), and how much
  MTP acceptance do formatting ban-lists cost (`LOGIT_BIAS.md:72-75`)?
- Polish quality of Flash-Next and of Qwen4 `.strata`/GSQ builds vs the UD incumbent — no leaderboard covers
  bilingual EN/PL materials generation; the pairwise blind harness is the only arbiter
  (`threads/lesson-author/survey.md:143-156`).
- Does the sm_75 DFlash2 gate have a Flash-Next exception on Pascal (Inkling's DFlash2 demonstrably runs on
  sm_61 — `threads/inkling/experiment-log.md:72-84`), or is the qwen3.8 DFlash2 pack likewise Turing-only?
