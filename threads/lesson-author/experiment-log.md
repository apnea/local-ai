# lesson-author — experiment log

The canonical record of this thread: provenance of every run, verdicts, current
findings. Newest work at the bottom. Run dumps live in `runs/<UTC>-<label>/` with a
`SETUP.md` each (machine-written by the runner where possible).

## Label registry

Labels are claimed here before use; the run dir + SETUP.md carry the specifics.

| label | status | what it is |
|---|---|---|
| L1 | done (superseded) | incumbent Qwen4-35B-A3B, single-shot, **Urban Cycling** fixture — kept as datapoint; topic superseded same day |
| L2 | planned | incumbent reference row re-run: same model + conditions, **Coffee Culture** fixture (matches gold's topic) |
| L3 | planned | reference row: Inkling-2-Mini SQ-10, same single-shot conditions (needs its container back) |
| L4 | **done** | quick screen: **Qwen3.5-9B** (shortlist #1) via ollama, `qwen3.5:9b-16k` (num_ctx 16384 — 32k KV/compute tipped ollama into CPU-heavy splits; 16k fits the 10k prompt + 4k output) |
| L5 | **done (3 attempts)** | quick screen: **Bielik-11B-v3.2-Instruct Q4_K_M** via llama.cpp server (:8082); drafter dflash2-Q4_K_M downloaded, unused — llama.cpp's dflash on sm_61 never reached |
| L6 | running | quick screen: **Gemma 4 12B** (shortlist #3) via ollama, `gemma4:12b-16k` (num_ctx 16384) |
| L7+ | unclaimed | further screens / full matrix on survivors |

Batch: `batch-screens.sh` runs L4 → L6 → L5 unattended (stops the Strata incumbent
for GPU room, restores it after; per-run conformance via `check-design.py` →
`tests.txt` in each run dir). Screens are single runs; survivors get full matrices.

Decision 2026-12-13: eval topic switched from Urban Cycling to Coffee Culture — same
subject as the gold pack — so the interim human eyeball (the only quality instrument
until the judge exists) compares like with like. Contamination risk (anchoring on
gold's choices) is handled by candidates never seeing gold and blind judging later.
Fixture content will not match gold's web sources; compare structure and pedagogy.

## Current findings (updated 2026-12-13, post-L4)

1. **Placement law discovered**: ollama/llama.cpp placement is decided **at model-load time** from then-free VRAM. On a lived-in desktop (~2.0 GB baseline: browser, editor, compositor) Qwen3.5-9B@16k placed 63% GPU → decode **9.3 tok/s measured**; after reboot (448 MiB floor) the same model placed **100% GPU → 24.5 tok/s measured**. ~2.6× from placement alone. The batch must stop all ollama models (incl. nomic-embed, which auto-reloads when session apps request embeddings) and load candidates with VRAM actually free.
2. **Bandwidth model validated**: two-bandwidth prediction (resident@256 GB/s + spilled@~27 GB/s, Q4 efficiency 0.5–0.6) predicted 20–26 tok/s at 100% GPU; measured **24.5**. Predictions for Bielik (~12–16) and Gemma 12B (~8–11, partial resident) are credible until measured.
3. **L4 quality signal (Qwen3.5-9B, single-shot, think off)**: conformance **10/24** — H1 naming wrong, metadata as bullets not table, **10/15 vocabulary terms**, phase headings drift, objectives unmapped, and Polish glosses lazy (loanword copies, one misspelling). Spec discipline and bilingual glossing are its weak spots, matching the survey's warnings. Speed: decode 24.5 tok/s, wall 65.8 s (1604 output tokens). ollama's reported prefill (82k tok/s) is physically impossible — ignore ollama prefill stats for this hybrid-arch model; decode stats are engine-count-based and trustworthy.
3b. **L6 quality signal (Gemma 4 12B)**: conformance **13/24** — but the failures are almost all *format drift* (vocabulary as numbered list not pipe table, H1 with literal brackets, metadata layout, objectives unmapped), while the **Polish glosses are real translations** (Brewing→Parzenie, Roast→Prażenie, Tradition→Tradycja) — the best bilingual glossing of the three models screened. Decode 15.9 tok/s at partial residency — beat the 8–11 prediction (KV smaller than estimated or more layers fit). Gemma = quality-polish candidate; needs format-discipline pressure (few-shot or stronger instruction) to be competitive.
4. **Eval conditions locked**: single-shot, think off (Strata: `chat_template_kwargs`; ollama: native `think:false` — the OpenAI endpoint hides reasoning from `content` entirely and `/no_think` is NOT honored by Qwen3.5-9B via ollama), temp 0, max_tokens 4096, KB-only sourcing.
5. **Incumbent reference unchanged**: L2 29.2 tok/s, 24/24 conformance.
6. **Comparability warning**: the gold pack is **not** a fair comparator (see
   `gold/README.md`): different topic, spec version (1.1 vs fixture 1.4), class size
   (3 vs 1), sourcing (web vs KB-only), pipeline (agentic + 2 review rounds vs
   single-shot), and model (cloud vs local).

## Runs

| run | model | mode | decode | verdict |
|---|---|---|---|---|
| L1 (20261213T095216Z) | Qwen4-35B-A3B UD-Q4_K_XL (incumbent) | single-shot | 34.0 tok/s | Urban Cycling datapoint (topic superseded) |
| L2 (20261213T112741Z) | Qwen4-35B-A3B UD-Q4_K_XL (incumbent) | single-shot | 29.2 tok/s | 24/24 conformance; quality eyeball vs gold pending |
| L4 (20261213T131714Z) | Qwen3.5-9B (ollama, 100% GPU after reboot) | single-shot | 24.5 tok/s | 10/24 conformance — spec discipline + Polish glossing weak; quality judge pending |
| L6 (20261213T132412Z) | Gemma 4 12B (ollama gemma4:12b-16k) | single-shot | 15.9 tok/s | 13/24 conformance — **Polish glosses genuinely good** (real translations); format drift: numbered list not table, literal brackets in H1, objectives unmapped |
| L5 (20261213T133135Z) | Bielik-11B-v3.2 (llama.cpp) | single-shot | — | FAILED: server could not read the GGUF — **SELinux permission denied** on the `:ro` bind mount; fixed with `:ro,z` relabel |
| L5 (20261213T134648Z) | Bielik-11B-v3.2 (llama.cpp, `-ngl 34`, KV q8, ctx 17408) | single-shot | 5.4 tok/s | **fails the ≥15 tok/s bar** — see L5 block below; design truncated-short, Polish glosses absent in every attempt |

### L2 — 2026-12-13, `runs/20261213T112741Z-L2/`

Same conditions as L1 (see its block), changed: **Coffee Culture fixture** (3 KB docs
synthesized to match gold's subject; content differs from gold's web sources by
design), topic per overlay. Cold prefix cache — the honest timings: 29.2 tok/s decode,
prompt 10,196 tokens prefill, wall 136.0s. Output: design.md 10,573 chars, cites all
three KB files.

### L1 — 2026-12-13, `runs/20261213T095216Z-L1/`

Setup (also in the run's `SETUP.md`):

- Container `strata-qwen4-mtp-on` (preset `docker-mtp-on`, port 8080), model
  `qwen4-35b-a3b-ud-q4_k_xl`, temperature 0, thinking off, max_tokens 4096.
- Mode: **single-shot** — verbatim author prompt v6 + inlined run-env files + task
  overlay; 44,035 bytes ≈ 10.2k prompt tokens; 2,216 output tokens (design.md
  8,835 chars).
- Conditions: KB-only sourcing (3 fixture files, cited by filename — confirmed in
  output), no web, no reviews, design-only.
- Variables per task overlay: topic Urban Cycling, date 261213, shape default-6-phase,
  **class size 1**. Divergence note: the fixture `lesson-defaults.json` says class
  size 3; the overlay overrode it to 1 (carried from the group-repo defaults —
  unintentional, but now the documented eval condition). Keep it fixed at 1 for all
  future runs so candidates stay comparable; flag in any comparison against gold.

Caveats:

- The first attempt (09:49) failed with HTTP 400 during engine warmup right after
  "healthy"; retried clean at 09:52. Allow a post-healthy settle before measuring.
- Prefix cache was warm (the debug call minutes earlier used the identical prompt), so
  L1's wall time and reported `prompt_n` (5) do **not** reflect real prefill cost;
  the 34.0 tok/s decode is unaffected.

### L4 — 2026-12-13, `runs/20261213T131714Z-L4/`

First candidate screen. Backend: ollama `qwen3.5:9b-16k` (native `/api/chat`,
`think:false` — see eval-conditions finding 4), 43,721-byte prompt, cold cache.
**Placement history matters**: attempt 1 (12:34, desktop session live) placed 63% GPU
→ killed; attempt 2 (12:44, same) → killed; final attempt (13:08, after reboot, 448 MiB
floor) placed **100% GPU** → measured. `timings.json` + `tests.txt` in the run dir;
raw_answer.txt is 0 bytes for the pre-patch attempts because ollama's OpenAI endpoint
keeps reasoning out of `content`.

### L5 — 2026-12-13, `runs/20261213T134648Z-L5/` (3 attempts: SELinux mount fix → `-ngl 99` KV OOM → tuned)

Bielik-11B-v3.2 Q4_K_M via llama.cpp server. Config on the measured attempt:
`-ngl 34 -c 17408 --flash-attn on -ctk q8_0 -ctv q8_0`. Measured: prompt **12,478
tokens** (Bielik's tokenizer inflates the same fixture ollama-tokenizes at 10,182 — a
22% prompt-tax that also costs KV), prefill 172 tok/s, decode **5.4 tok/s** over 1374
output tokens (design.md only 4,391 chars — abbreviated; 12/24 conformance).

Findings:

- **Fails the ≥15 tok/s speed bar** even optimistically configured. Why the bandwidth
  model over-predicted (~12–16): Bielik is a 40-layer dense with a heavy KV at this
  context; 34 layers + q8 KV still left enough spill (plus prefill at 172 tok/s) to
  cap it at ~5. Layer placement was not logged (container removed by cleanup) — the
  band is 5–9 tok/s on this box, CPU-only was 2.5.
- **No Polish glosses in any attempt** — English definitions instead, despite the
  prompt's explicit translation-language instruction. The PLCC-77 credential does not
  transfer to glossed-material generation in this single-shot setting.
- Serving history: attempt 1 blocked by SELinux (`:ro` mount → `:ro,z` fixed);
  attempt 2 `-ngl 99` OOM'd the KV allocation; attempt 3 measured. llama.cpp server
  defaults to **0 GPU layers** — `-ngl` must always be explicit.

Verdict: **no further investment on this serving path.** Adoption would need either a
much smaller quant + context, or a Strata family adaptation (see
`surveys/strata-capabilities-deep-dive.md` §C).

## Open items

- Pete's eyeball verdict on L2 (incumbent, Coffee Culture) vs gold/ design quality.
- Quality judge (GLM-5.3-flash via opencode), position-swapped pairwise per survey
  §judge — wiring is the next scaffolding step.
- L3: Inkling SQ-10 reference row (needs an Inkling container — compose service
  commented out; see README "Managing the containers").
- Screens complete (L4/L5/L6): commit the day's scaffolding + runs; then quick-decision
  on whether any candidate earns a full matrix vs the incumbent.
- Incumbent quick-wins queued from `surveys/strata-capabilities-deep-dive.md`:
  `DRAFT_VOCAB=latin` (+8% decode, Polish-relevant) and `STRATA_ROUTE_TAIL_SKIP`
  (×1.24–1.29 in our spill regime) — one-env-var tests on the incumbent.
- Survey shortlist review → agree quick-screen list.
