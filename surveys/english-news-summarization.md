# English news summarization + graph-RAG (research note, 2026-12-13)

Machine: i5-14400F, 64GB DDR4-2133 (49.7GB usable), GTX 1070 8GB (Pascal sm_61, 256GB/s, PCIe 3.0), Linux + Docker.
Stacks: Strata (docker, cuda12 flavor), ollama, plain llama.cpp. Prospective pipeline (thread not yet created):
RSS → full-text articles → graph-RAG build (entity/relation extraction → KG → communities) → per-article summaries +
graph-grounded multi-article theme synthesis with citations. English-only. Interactive-ish preferred, batch acceptable.
Box speed bands used below: Qwen4-35B-A3B spill measured **29–37 tok/s**, dense 9B mostly-resident measured **22–25 tok/s**,
dense 24B+ RAM-bound **~2–3 tok/s** (parent-session brief); earlier extrapolations agree (surveys/model-candidates.md:30,59,81;
threads/lesson-author/survey.md:60,93-94). Dense 9–12B practical context ceiling on 8GB VRAM ≈ **16K**, MoE spill class goes
higher (parent-session brief); Qwen4-35B-A3B KV is tiny (int8 0.32GiB @32K, surveys/model-candidates.md:24-25).
Numbers marked **E** are extrapolations to this box, not measurements.

Hard constraints applied: decode on spill-heavy setups is RAM-bandwidth-bound (~25–30GB/s effective,
surveys/model-candidates.md:11); DFlash2 needs sm_75+ (QWEN4_35B.md:297-322); MTP drafting works on sm_61
(QWEN4_35B.md:184-191); upstream llama.cpp on sm_61 needs local build with `-DCMAKE_CUDA_ARCHITECTURES=61`
(threads/lesson-author/survey.md:22-23); gpt-oss MXFP4 is documented cc≥9.0 but measured working on Volta/Pascal
in llama.cpp (github.com/christopherrobertbrooks-tech/legacy-gpu-llm-notes — gpt-oss-20b 143–144 tok/s on V100).

## 1. Summarization stage — evidence and candidates

1. Independent English news-summarization boards are thin and metric-limited as of Dec 2026: EuroEval's
   English CNN/DailyMail task (chrF3++, 139 models, snapshot 2026-12-07) is topped by Ministral-3-14B-Base-2512
   (46.05), with Granite 4.0 Micro 45.11, EuroLLM-9B 45.09, SmolLM3-3B (non-reasoning) 44.49 — while Claude
   Sonnet 4.5 (thinking) sits at 43.73 and Llama 3.1 8B ties Llama 3.3 70B (43.69): the chrF overlap metric
   barely separates modern instruct models (theaggregate.ai/benchmark?slug=euroeval-english-summarization-cnn-dailymail,
   source euroeval.com). Treat it as a sanity floor, not a ranking.
2. The most informative independent news-summarization comparison including THIS box's candidate classes is a
   Finnish news→headline benchmark (229 cleaned articles 2026-06-10, pairwise judged by GPT-5.5):
   gemma-4-26b-a4b-it 3.94 > inkling-small 3.93 > qwen3.6-35b-a3b 3.77 > gpt-oss-120b 3.50 > gemma-3n-e4b 3.46
   > nemotron-3-nano-30b-a3b 2.55; note it is Finnish and headline-length, not English article-length
   (static.laiskiainen.fi/llm-benchmark/index.html). Directional only for our English workload.
3. Long-document summarization boards (paperswithcode-style) are still owned by pre-LLM PEGASUS/LongT5
   fine-tunes on XSum/CNN-DM/arXiv — not useful for choosing an instruct model
   (paperswithcode.co/tasks/summarization; scholarcompass.net/en/tasks/summarization).
4. **Qwen3.5-9B** (dense 9B, hybrid Gated-DeltaNet 3:1 with full attention, 262K native ctx) is the strongest
   measured all-rounder in the fully/partially-VRAM class: IFEval 91.5, IFBench 64.5, MultiChallenge 54.5,
   AA-LCR (long-context summarization-style) **63.0** vs gpt-oss-20b 30.7 and Qwen3-Next-80B 51.7, LongBench v2
   55.2 (hf.co/Qwen/Qwen3.5-9B card tables); independently RULER-128K 87.1 but MRCR v2 8-needle 128K AUC only 32.4
   (atlas.village.dev/models/qwen3-5-9b). 22–25 tok/s measured mostly-resident on this box (parent-session brief);
   **18–28 tok/s E** band (threads/lesson-author/survey.md:60). Not a Strata family — serve via ollama/llama.cpp.
5. **Gemma 4 12B** (dense, fully VRAM-resident Q4, 256K ctx) — multilingual generalist, MRCR 43.4 (12B, ollama
   MobiusDevelopment table, threads/lesson-author/survey.md:164), **15–22 tok/s E** (surveys/model-candidates.md:59).
   No published summarization-specific eval; slot as the "free RAM" alternative.
6. **Qwen4-35B-A3B** (owned, Strata, MoE spill) — the quality/latency incumbent at 29–37 tok/s measured; KV 0.32GiB
   @32K int8 makes 32–50K-token synthesis batches cheap (surveys/model-candidates.md:24-25). Sibling Qwen3.6-35B-A3B
   scores RULER 32K 97.08 and IFEval 93.8 (open-llm-radar.com/comparisons/qwen35-397b-a17b-vs-qwen35-9b-vs-qwen36-35b-a3b)
   — the family holds quality at exactly our synthesis batch sizes. Also the model LightRAG's docs suggest for
   local VLM/strong-model duty ("for local deployment, consider Qwen3.6-35B-A3B", github.com/HKUDS/LightRAG README).
7. **Gemma 4 26B A4B** (MoE 3.8B active, 16–19GB tags) — MRCR-128K 44.1, MMMLU 86.3
   (threads/lesson-author/survey.md:91-94); **15–25 tok/s E**; MRCR edge over Qwen at long ctx worth testing for
   synthesis, no drafting on Pascal.
8. **Qwen3.5-4B** — per-article headline/summary micro-service tier, fully resident, **35–55 tok/s E**
   (surveys/model-candidates.md:34); IFEval 89.8 / MultiChallenge 49.0 (hf.co/Qwen/Qwen3.5-9B table) — fine for
   plain prose summaries, NOT for JSON tasks (IFStruct 36.25, liquid.ai/blog/ifstruct-v1.0).
9. **Granite 4.0 Micro** (IBM, 3B) — second-best chrF in the small-dense class on EuroEval (45.11) and SOB
   structured-output 83.2 (interfaze.ai/leaderboards/structured-output-benchmark) — dark-horse all-resident
   summarizer; no ollama presence verified.
10. Verdict: no summarization-specialized fine-tune with current-news evidence surfaced (XSum/CNN-DM boards are
    pre-LLM artifacts, item 3); use general instruct models and spend effort on the prompt/verification loop.

## 2. Extraction stage — entity/relation extraction + JSON-schema adherence

1. JSON-parse is table stakes, value-accuracy is the gap: on the Structured Output Benchmark (SOB, 5,324 text
   records, temp 0, arXiv 2604.25359) every frontier/open model clears ~84–99% JSON Pass but best Value Accuracy
   is 83.0% (text), and schema-constrained decoding does NOT fix value accuracy
   (interfaze.ai/leaderboards/structured-output-benchmark; benchmarkalmanac.com/benchmarks/structured-output-benchmark).
2. Open-model SOB standings: Qwen3.5-35B 86.1 (best open overall), Qwen3-30B 84.2, **Nemotron-3-Nano-30B 84.1
   (JSON Pass 98.7, best in table)**, Gemma-4-31B 83.3, Schematron-8B 83.2, IBM-Granite-4.0 83.2, Phi-4 83.1,
   Ministral-3-14B 77.8, GPT-OSS-20B 73.2 (interfaze.ai leaderboard, same link).
3. IFStruct (Liquid, structure-only generative schema compliance): gemma-4-31B-it 95.90, gpt-oss-20b 91.95,
   Nemotron-3-Nano-30B-A3B 86.80, Qwen3-8B 79.75, gemma-4-E4B-it 76.65, granite-4.1-8b 68.45, Qwen3.5-4B 36.25;
   the skill is highly learnable by small models (LFM2.5-350M +RL hits 44.9 from 21.1 base)
   (liquid.ai/blog/ifstruct-v1.0). Qwen3.5-9B is reported at 89.2 in the LFM3-1.7B card comparison table
   (atlas.village.dev/models/qwen3-5-9b) — vendor-adjacent, verify locally.
4. GraphRAG's own hard requirement is JSON-schema adherence for community reports and search map-steps: "it must
   support returning structured outputs adhering to a JSON schema"; docs are gpt-4-series tested and warn local
   models show "malformed responses (especially JSON)"; graph extraction itself (3.3.0) uses a delimited tuple
   prompt, not JSON (github.com/microsoft/graphrag/blob/main/docs/config/models.md; analysis with quotes:
   particula.tech/blog/lightrag-vs-graphrag).
5. **The ~7B floor is empirically real for GraphRAG pipelines**: on GraphRAG v2.3.0 over EHR docs on a GTX 1070 Ti
   8GB (Ollama, Q4_K_M), Phi-4-mini 3.8B crashed indexing with FailedToGenerateValidJsonError (16 entities), Llama
   3.1 8B built the richest graph (1,172 entities) yet Qwen 2.5 7B gave the best answers (3.3/5) with the fewest
   entities (330) — indexing richness and query quality are DECOUPLED; authors state "a practical minimum model
   size of approximately 7B parameters for reliable GraphRAG operation" (arxiv.org/html/2605.20815v1).
6. LightRAG's README is explicit about roles: extraction must be a **non-thinking** fast model — "for local
   deployment, Qwen3-30B-A3B-Instruct is a reasonable minimum"; the query model should be *stronger* than the
   extractor; the keyword model must be non-thinking; extraction times out below ~50 tok/s output
   (github.com/HKUDS/LightRAG README, RoleSpecificLLMConfiguration). Community datapoint: qwen3:30b-a3b-instruct-2507
   -q4_K_M via Ollama gave "decent results" for extraction (github.com/microsoft/graphrag/discussions/2284).
7. 7–8B instruct models in GraphRAG extraction do work but leak: format corruption (wrong delimiters, missing
   relation descriptions) silently discarded by LightRAG, hallucinated descriptions, relation-direction errors;
   ≥20B class shows "almost never" corruption; ≥8192 ctx helps (note.com/takkunblue/n/nb2660bf52bf7, Japanese docs
   — language caveat for English claims is mild but real).
8. **Dedicated tiny extractors now exist and are current**: GLiNER2.5 (2026-08-24, Apache-2.0, 74M/0.2B/0.3B) does
   joint entity+relation extraction with a schema declared at inference; beam decoding guarantees the returned
   graph is well-formed by construction (no dangling relations/cycles), boundary-predicting architecture scales
   linearly in doc length, Few-NERD 55.14 F1 zero-shot (fastino.ai/blog/gliner2-5-span-free-information-extraction);
   GLiNER v0.2.30 (2026-11-02) adds a unified JSON serving API (/gliner/v1/process) and FP8 — FP8 needs cc≥8.9, so
   on this box run it as fp32/ONNX CPU (github.com/urchade/GLiNER/releases).
9. Absolute zero-shot RE numbers stay low for everyone: GLiNER-Relex paper reports zero-shot DocRED micro-F1 31.3
   (2,048-word truncation) vs GPT-5-mini 18.6 — news-domain schemas + thresholds must be evaluated on your own
   articles, not trusted from DocRED-style boards (sgtcho.com/en/paper/2026-05-13-gliner-relex-joint-schema-driven-extraction.html,
   reviewing arXiv paper by Knowledgator + IDfy, 2026-05-11).
10. **GraphRAG-format fine-tunes beat prompt-only small models decisively**: kg-triplet-sft LoRA on Qwen3-0.6B/1.7B/4B
    (3,349 passages, Microsoft GraphRAG extraction prompt as teacher) reached micro entity-F1 0.607/0.594/0.701
    (4B best; schema adherence 0.953, hallucination 0.084) vs untrained Qwen3-0.6B at 0.268 F1; end-to-end through
    LightRAG, the 0.6B graph shattered into 381 components (largest 26) vs 4B's 72 (gold 136) — graph coherence
    transmits extraction quality (github.com/Alex-tangt/kg-triplet-sft). Response-only loss masking was the fix
    (+0.13 F1). 4B trained overnight-class cost (≈4h on a 4090).
11. **ReLiK** (SapienzaNLP) is the fast RE/EL specialist (NYT micro-F1 95.0 vs REBEL 93.1, retriever+reader
    architecture) but licensed CC BY-NC-SA 4.0 — non-commercial; fine for a personal experiment, poison for anything
    else (github.com/SapienzaNLP/relik; license section).
12. **gpt-oss-20b** is the IFStruct-per-GB sleeper for extraction duty: IFStruct 91.95 (liquid.ai table), MXFP4
    proven on Pascal in llama.cpp (V100 143–144 tok/s, legacy-gpu-llm-notes; 3×GTX 1070 aggregate 41.4 tok/s,
    medium.com/@johnhosg, 2026-01-07), 12.0GB model data + 2.7GB buffers, KV 0.2GB/8K → total ~15.5GB @32K
    (github.com/ggml-org/llama.cpp/discussions/15396) → single-1070 spill class, **~15–30 tok/s E**; weak long-doc
    summarizer (AA-LCR 30.7, hf.co/Qwen/Qwen3.5-9B table) — keep it out of the synthesis seat.
13. Nemotron-3-Nano-30B-A3B (SOB 84.1 / IFStruct 86.80) is on-paper the best agentic extractor per active-param,
    but Nemotron on sm_61 is unverified (surveys/model-candidates.md:33) — test before trusting.

## 3. Embedding stage (graph-RAG retrieval)

1. **qwen3-embedding:0.6B still holds as the sub-1B open default and stays top pick**: MTEB(eng, v2) mean 70.47
   (#28 of 197) vs nomic-embed-text-v1 63.60 (#94); 596M params, 1024 dims, 32K ctx, instruction-tuned, ST-compatible
   (leaderboard.mteb.org/benchmark/MTEB-eng-v2; leaderboard.mteb.org/models). The official MTEB board has scored no
   new model after F2LLM-v2-80M (Mar 2026) per Epoch's tracker (benchmarkalmanac.com/benchmarks/mteb, read 2026-12-12).
2. Caveat to the earlier survey: on MTEB(eng, v2) the 500M–1B size-group leader is **infgrad/Jasper-Token-Compression-600M**
   at 74.75 (#2 overall), ahead of Qwen3-0.6B's 70.47 (leaderboard.mteb.org/benchmark/MTEB-eng-v2 size-group table);
   it is a token-compression model with no traceable serving price (undominated.ai/embeddings) — no ollama/Strata
   serving path verified → test only if qwen3-embedding retrieval quality disappoints on real feeds.
3. Owned nomic-embed-text is the known-good fallback for toolkit compatibility: the consumer-GPU GraphRAG study
   embedded both text units and entity descriptions with nomic-embed-text (274MB) on a GTX 1070 Ti and it was
   simply not the bottleneck (arxiv.org/html/2605.20815v1 §3.2). LightRAG embeds chunks, entities and relations and
   accepts ollama bindings (github.com/HKUDS/LightRAG README; aipractitioner.substack.com/p/graphrag-in-production-from-indexing).
4. Graph-RAG toolkits impose no special embedding requirement beyond 32K-class context and sane dims; the binding,
   not the model, is the constraint (LightRAG LLM_BINDING/EMBEDDING_BINDING env; GraphRAG via LiteLLM).

## 4. Long-context check (16–32K)

- Per-article inputs are 500–2,000 tokens; synthesis batches 10–50K — all shortlisted models clear this on paper;
  the binding factor on this box is KV-in-8GB for dense models (16K practical ceiling for dense 9–12B,
  parent-session brief), not benchmark quality.
- Quality at exactly 16–32K is strong for the Qwen line: Qwen3.5-9B RULER-128K 87.1 / LongBench v2 55.2
  (atlas.village.dev; hf.co/Qwen/Qwen3.5-9B), Qwen3.6-35B-A3B RULER-32K 97.08 (open-llm-radar.com), Gemma 4
  MRCR 43–44 (threads/lesson-author/survey.md:91-94,164). gpt-oss-20b is the only candidate clearly weak in the
  long-input regime (AA-LCR 30.7, LongBench v2 45.6, hf.co/Qwen/Qwen3.5-9B table).
- Hybrid-attention Qwen3.5-9B has the smallest KV of the dense candidates (3:1 DeltaNet:full-attention layout,
  hf.co/Qwen/Qwen3.5-9B card) — verify actual KV bytes at 16K in llama.cpp before believing the 16K ceiling is soft.

## 5. Graph-RAG architecture prior art (design grounding)

1. Microsoft GraphRAG standard pipeline: LLM does everything — entity extraction, relationship extraction,
   entity/relationship summarization, optional claims, Leiden community detection, per-community LLM reports;
   FastGraphRAG swaps LLM extraction for NLP noun-phrases (NLTK/spaCy) + co-occurrence relations with 50–100-token
   chunks, trading graph fidelity for cost; graph extraction ≈ 75% of indexing cost
   (microsoft.github.io/graphrag/index/methods/).
2. Defaults that matter: chunk 1200 tokens / overlap 100, prepend-metadata option; Leiden max_cluster_size 10,
   use_lcc; community reports capped max_input_length 8000 / max_length 2000
   (github.com/microsoft/graphrag/blob/main/packages/graphrag/graphrag/config/defaults.py; config docs
   microsoft.github.io/graphrag/config/yaml). Neo4j's integration notes confirm the 1200 default replaced 300
   (neo4j.com/blog/developer/microsoft-graphrag-neo4j).
3. LightRAG is the lighter substrate for local use: same chunk defaults (CHUNK_SIZE 1200 / overlap 100,
   github.com/HKUDS/LightRAG/blob/main/lightrag/lightrag.py), no community reports — entity/relation dedup +
   dual-level (low/high keyword) retrieval instead; JSON extraction is off by default
   (ENTITY_EXTRACTION_USE_JSON=false; example .env turns it on "costs latency but improves reliability");
   extraction timeouts documented below ~50 tok/s with sizing rule max-output < timeout × tok/s
   (particula.tech/blog/lightrag-vs-graphrag; HKUDS README).
4. Community-reported local practice: extraction on qwen3:30b-a3b Q4_K_M via Ollama is the recurring workable
   local config (microsoft/graphrag discussion #2284; LightRAG "reasonable minimum" Qwen3-30B-A3B-Instruct); 8B
   works with monkey-patching and post-processing (note.com/takkunblue); the ≥7B floor evidence is item 2.5.
5. Realistic size split for THIS box: extraction wants fast non-thinking output at volume → dense 9B mostly-resident
   (22–25 tok/s measured) or a fine-tuned 4B; synthesis/community reports want quality → owned Qwen4-35B-A3B spill
   (29–37 tok/s measured) with batch scheduling. Both roles are separately configurable in LightRAG
   (EXTRACT_LLM_MODEL vs query model roles).
6. Graph-grounded multi-article synthesis has current non-GraphRAG art worth borrowing: CAMS (2026-06-22) recasts
   MDS as extract–select–rewrite over atomic claims with token-level provenance — citation precision 84 / recall 81
   (independent evaluator), multi-source attribution 64% vs 38% span-first, 22 tokens/claim
   (arxiv.org/abs/2606.23989); MoA (training-free mixture-of-agents + knowledge graphs) leads Multi-News ROUGE-1 at 55
   (sota2.com/research/sota/news-summarization-on-multi-news-rouge-bartscore, 2026.06); multi-agent jury-style
   summarization (JURIS, IJCAI 2026) beats single-agent on news (doi.org/10.24963/ijcai.2026/23).
7. Known failure modes to design against: LLM summaries show a "consensus trap" (miss rare actionable details),
   majority bias toward frequent info, and unreliable citations for rare claims — best of six LLMs scored citation
   F1 only 49.6 in high-stakes MDDS (findings-aacl 2026.246, doi.org/10.18653/2026.findings-aacl.246); GPT-4-class
   models covered <40% of *diverse* information across 10 same-event articles (DiverseSumm,
   aclanthology.org/2024.naacl-long.32). Expect coverage/citation quality to need explicit per-cluster citation
   prompts and verification, not just a bigger model.

## 6. Pipeline plumbing (RSS → text → dedup)

1. **feedparser 6.0.14** (2026-07-30, BSD-2, Python ≥3.10) — universal RSS/Atom parser, healthy maintenance
   (OpenSSF Maintained 10/10; snyk: no vulns in latest) — pypi.org/project/feedparser; snyk.io/package/pip/feedparser.
2. **trafilatura 2.4.0** (2026-11-23, Apache-2.0) — actively maintained (5 releases in 2026), covers feed+sitemap
   discovery, download, main-text extraction with jusText-derived fallback, metadata incl. date via htmldate,
   built-in URL/content dedup, outputs JSON/MD/TXT — this one tool replaces the acquisition+cleaning plumbing
   (github.com/adbar/trafilatura/releases; pypi.org/project/trafilatura). 2.4.0 breaking changes: `--feed`/`--sitemap`
   semantics, JUSTEXT settings moved — pin the version.
3. **rss2email is stale**: last release 3.14 (2022-08), OpenSSF "Maintained 0/10" (0 commits/90 days as of 2026-08),
   though Debian still ships it (stable 1:3.14-1) — use only if you specifically want email as the bus
   (deps.dev/project/github/rss2email%2frss2email; pypi.org/project/rss2email; tracker.debian.org/pkg/rss2email).
4. Dedup reality on news feeds: in a 41.6k-item Google-Alerts SNAP corpus, 8.63% of items had a duplicated title
   and/or description (syndication-driven); exact-title matching alone caught 98.1% of the near-duplicates that
   MinHash LSH surfaced at Jaccard 0.95, while at 0.75 MinHash added ~1,000 partial dups exact match misses
   (laggingindicators.blog/posts/deduplicating-news-articles). Cheap ladder: exact title+outlet(+date) first, then
   MinHash LSH for partials.
5. MinHash LSH tuning is a real pitfall: datasketch's default `threshold=0.8` band selection gave 79.5% recall
   (56.6% for pairs at J 0.80–0.85) on a 113k-article run; explicit `params=(16, 8)` restored 99.2%/97.7% at modest
   extra candidate cost — confirm candidates with exact Jaccard (sevydevy.com/learn/near-duplicate-detection,
   measured 2026-10-27 on datasketch 2.0.0). text-dedup packages MinHash/SimHash/SuffixArray ready-made
   (github.com/ChenghaoMou/text-dedup).
6. Paywalled/snippet-only feeds change the dedup problem: on the NDD-NS paywalled-news benchmark, sentence-embedding
   (MiniLM) matching beat hashing (Weighted-F1 70.97 at cosine 0.6–0.7 vs MinHash-LSH 22.44 / SimHash 16.33) because
   LSH needs full text it can't get — if feeds give snippets, dedup on embeddings, not shingles
   (aclanthology.org/2025.naacl-industry.73; doi.org/10.1145/3701716.3715303).
7. Date normalization is solved by htmldate (trafilatura dependency) rather than feed metadata alone; trafilatura
   2.4.0 additionally gates metadata quality and adds language/article-image fields
   (github.com/adbar/trafilatura/releases v2.4.0). Clustering near-duplicates across outlets is the same MinHash/embedding
   similarity structure as dedup with a looser threshold (item 4–6); no turnkey OSS does cluster→representative
   selection — that's custom glue (same conclusion as the SNAP post's manual rules).

## Shortlist (ranked per stage, sized for THIS box; verify locally before trusting any row)

**Extractor (entity/relation → graph):**
1. **GLiNER2.5 base (0.2B) or multi (0.3B)** (Apache-2.0, llama.cpp-external CPU path) — schema-driven joint E+RE,
   graph well-formed by construction; costs ~0 VRAM, keeps the LLM free; verify English news-domain F1 vs item 2.9's
   low zero-shot baseline.
2. **Qwen3.5-9B Q4_K_M + ollama structured outputs (JSON schema)** — best general IF in class (IFEval 91.5,
   IFStruct ~89.2 reported), 22–25 tok/s measured mostly-resident; fine-tune path exists if quality insufficient
   (kg-triplet recipe proved 4B→0.70 F1).
3. **gpt-oss-20b MXFP4 (llama.cpp)** — IFStruct 91.95, Pascal-proven format, ~15–30 tok/s E spill; reasoning tags
   need plumbing; not for long inputs.
4. (Fallback) Nemotron-3-Nano-30B-A3B UD-Q4_K_XL — SOB/IFStruct leader per active-param; **sm_61 unverified**.
5. (Specialist, licensed) ReLiK large RE — NYT 95.0 F1; **CC BY-NC-SA — personal research only**.

**Summarizer (per-article + theme synthesis):**
1. **Qwen3.5-9B Q4_K_M** (ollama) — best IFEval×LongBench×AA-LCR combination in the resident class; 22–25 tok/s
   measured; per-article duty; verify KV at 16–32K in 8GB.
2. **Qwen4-35B-A3B (owned, Strata)** — synthesis/community-report seat: 29–37 tok/s measured spill, tiny KV @32K,
   batch-friendly; the model every candidate must beat.
3. **Gemma 4 26B A4B Q4** (ollama) — MRCR-128K 44.1 long-context edge, 15–25 tok/s E; test against #2 blind.
4. **Gemma 4 12B Q4** (ollama) — fully resident (frees all RAM), 15–22 tok/s E; third seat.
5. **Qwen3.5-4B** (ollama) — cheap per-article tier, 35–55 tok/s E; prose only (IFStruct 36.25).

**Embedder (graph-RAG retrieval):**
1. **qwen3-embedding:0.6B** (owned ollama pull, 639MB) — MTEB(eng,v2) 70.47, 32K ctx; confirmed still the right
   sub-1B ollama-served pick as of Dec 2026.
2. nomic-embed-text (owned) — toolkit-compatibility fallback (proven in the 1070-Ti GraphRAG study); ~7 pts MTEB.
3. Jasper-Token-Compression-600M — class leader (74.75) but no verified ollama path; only if #1 disappoints.

## Suggested minimal pipeline (text diagram)

```
RSS feeds ─▶ feedparser (poll, normalize entries)
              │
              ▼
        trafilatura (full-text + title/date/lang metadata + URL dedup)
              │
              ▼
        dedup ladder: exact title|outlet ─▶ MinHash-LSH (tuned b/r, exact-Jaccard confirm)
              │                                    (embedding fallback for snippet-only feeds)
              ▼
        per-article summary ──── Qwen3.5-9B (prose, resident)          [interactive tier]
              │
              ▼
        entity/relation extraction ─ GLiNER2.5 (CPU) + Qwen3.5-9B JSON-schema
              │                        (LightRAG tuple format; JSON mode on, verified)
              ▼
        graph store: entities+relations+chunk provenance (LightRAG substrate or hand-rolled
                     sqlite/kuzu + Leiden via graspologic)
              │
              ▼
        community reports ─── Qwen4-35B-A3B (Strata, batch)   [1200/100 chunks; 8000-in/2000-out caps]
              │
              ▼
        retrieval + synthesis ─ qwen3-embedding:0.6B (chunks/entities) ─▶ Qwen4-35B-A3B
              │                  theme summary, CAMS-style claim anchors → citations to article IDs
              ▼
        digest (per-article + theme level, every claim linked to ≥1 source)
```

Minimal viable slice (prove the loop before automating): trafilatura on 3 feeds → 50 articles → Qwen3.5-9B
summaries + JSON extraction → LightRAG index on qwen3-embedding → one theme query answered with citations.

## Open questions (only local measurement settles these)

- Real tok/s for gpt-oss-20b MXFP4 on a SINGLE GTX 1070 with llama.cpp spill (3×1070 aggregate 41.4 tok/s is the
  only Pascal datapoint; single-card is not derivable) — and whether ollama (not llama.cpp) serves gpt-oss acceptably
  on sm_61.
- ollama structured-output (JSON schema) reliability for Qwen3.5-9B at Q4_K_M on real articles — SOB warns parse
  rate ≄ value accuracy; measure schema-pass + field-level accuracy on 50 sampled articles (interfaze.ai methodology).
- GLiNER2.5 base throughput (CPU fp32/ONNX, no FP8 on Pascal) and English news F1 with a hand-written news schema
  vs Qwen3.5-9B prompt-only extraction — item 2.9 suggests both start low.
- KV-in-8GB reality at 16K/32K for Qwen3.5-9B (hybrid layout) and Gemma 4 12B — does the 16K dense ceiling hold,
  and does Qwen4-35B-A3B's 0.32GiB@32K int8 KV figure reproduce in Strata on Pascal?
- Nemotron-3-Nano-30B-A3B on sm_61 (runs at all? speed?) — its SOB JSON-Pass 98.7 makes it the best extractor IF it
  runs.
- Embedding A/B on actual feed data: qwen3-embedding-0.6B vs nomic-embed on article-retrieval recall@10 (MTEB deltas
  may not transfer to news), and whether Jasper-600M is servable at all here.
- Community-report quality at Qwen4-35B-A3B Q4 quant vs Qwen3.5-9B — the EHR study says richness decouples from
  answer quality; blind A/B on our graph is the only test.
- Dedup thresholds on OUR feeds: calibrate the MinHash b/r + Jaccard point and the snippet-embedding cosine cut on a
  labeled sample (items 6.4–6.6 give starting points, not answers).

## Design notes (discussion-derived, 2026-12-15 — NOT measured, no experiment thread yet)

Everything below came out of pipeline discussion, not runs. No run label claimed, no verdicts; treat as
candidate designs to be proven by the minimal-viable-slice above before anything is trusted.

### 7.1 Graph staleness — unaddressed failure mode for the accumulate-forever design

Two decay mechanisms the survey body does not cover:

1. **Hub condensation**: high-degree entities (Fed, named politicians) accrue edges from every article
   regardless of story relevance; Leiden partitions on connectivity, so mega-hubs weld unrelated
   story-clusters or bloat one community; similarity retrieval gets dominated by historically dense nodes.
   Structurally the graph-level version of §5.7's "majority bias toward frequent info".
2. **Fact staleness / no truth-maintenance**: GraphRAG and LightRAG assert relations with no versioning or
   expiry — "X is CEO of Y" extracted in 2024 sits next to the 2026 correction as two equally-weighted
   edges. Entity dedup merges names, never reconciles contradictions.

Mitigation sketch (design only): carry article date onto entities/relations as assertion-time (provenance
already requires article IDs); recency weighting at query time (cosine × recency prior or window filter);
Leiden + community reports over a recent window only, with the all-time graph reachable via entity-level
lookup; cold-archive entities/relations untouched for N days; hub damping (weighted Leiden / degree caps,
or exclude top-k degree nodes from community reports). Cheapest fixes need no reindexing.

### 7.2 Topic-list variant — no graph needed when topics are known in advance

A prior topic list or ontology replaces the community layer (a hand-curated partition is a manual Leiden):
keep stages 1–4 (ingest, full-text, dedup, per-article summary), add (a) a per-article topic router —
LLM multi-label classification with per-topic definitions + explicit "none" bucket (embedding cosine
routing is the free but blurrier alternative), (b) per-(topic, day) synthesis of cached per-article
summaries with CAMS-style claim anchors to article IDs. Stages 5–7 drop out of the digest path entirely.
Graph earns its keep only for emergent storylines outside the list, cross-topic entity throughlines, or a
true entity *schema* (which GLiNER2.5's inference-time schema maps onto directly). The "none" bucket is
the topic-list drift detector.

### 7.3 Ticker-tape idea (hourly, fully incremental, resident-only)

Hourly cron over the topic-list variant: pull feeds → **seen-set** filter (persistent URL-hash + title-hash
set; at hourly cadence feeds re-deliver items every poll, so exact matching does nearly all the work — the
MinHash ladder is mostly unnecessary here) → trafilatura on genuinely new items → topic router → one
one-liner summary per article (Qwen3.5-4B class, 35–55 tok/s E) → append a row to an append-only log:

`(arrival_ts, pub_date, topic, feed, title, url, one_liner, article_id, fulltext_cache_path)`

Display = rows ordered by time, one section per topic; "scrolling" is free. The whole hourly path runs on
the resident tier — the 35B/Strata model never swaps in. `article_id` + cached fulltext keep provenance so
the daily deep digest (group rows by topic+pub_date → one 35B call) or the full graph can be added later
without re-fetching. Retention is near-free (one-liner rows). Open decisions: busy-hour batch caps with
carry-over, timezone/day-boundary policy (show arrival time, bucket by pub date), snippet-feed tagging.

## Appendix: candidate links

| Candidate | Model / page | Evidence |
|---|---|---|
| Qwen3.5-9B | hf.co/Qwen/Qwen3.5-9B · ollama `qwen3.5:9b` | IFEval/AA-LCR/LongBench tables on card; RULER/MRCR/IFStruct via atlas.village.dev/models/qwen3-5-9b |
| Qwen4-35B-A3B (owned) | hf.co/Qwen/Qwen4-35B-A3B | KV figures: surveys/model-candidates.md:24-25; speed: parent-session brief |
| Gemma 4 26B A4B / 12B | ollama.com/library/gemma4 | MRCR rows: threads/lesson-author/survey.md:91-94,164 |
| gpt-oss-20b | hf.co/ggml-org/gpt-oss-20B-GGUF · llama.cpp discussion #15396 | MXFP4-on-Pascal: legacy-gpu-llm-notes (github.com/christopherrobertbrooks-tech/legacy-gpu-llm-notes); 3×1070 datapoint: medium.com/@johnhosg |
| GLiNER2.5 | fastino.ai/blog/gliner2-5-span-free-information-extraction · hf.co (Apache-2.0) | serving API: github.com/urchade/GLiNER/releases v0.2.30 |
| kg-triplet-sft (recipe) | github.com/Alex-tangt/kg-triplet-sft | LoRA Qwen3 0.6–4B, GraphRAG-format F1 tables |
| ReLiK (licensed) | github.com/SapienzaNLP/relik | NYT 95.0 F1; CC BY-NC-SA 4.0 |
| qwen3-embedding:0.6B | ollama `qwen3-embedding:0.6b` | leaderboard.mteb.org/benchmark/MTEB-eng-v2 (#28, 70.47) |
| Jasper-Token-Compression-600M | hf.co/infgrad/Jasper-Token-Compression-600M | #2 MTEB(eng,v2) 74.75, no serving path verified |
| LightRAG | github.com/HKUDS/LightRAG | role split, chunk defaults, 50 tok/s timeout rule |
| Microsoft GraphRAG | microsoft.github.io/graphrag | methods, defaults.py, JSON-schema requirement (docs/config/models.md) |
| Consumer-GPU GraphRAG study | arxiv.org/html/2605.20815v1 | GTX 1070 Ti, ≥7B floor, nomic embeddings |
| feedparser / trafilatura / rss2email | pypi (6.0.14 / 2.4.0 / 3.14) | health: snyk + deps.dev + github releases |
| Dedup refs | laggingindicators.blog/posts/deduplicating-news-articles · sevydevy.com/learn/near-duplicate-detection · aclanthology.org/2025.naacl-industry.73 | thresholds, datasketch tuning, paywall-snippet dedup |
| Synthesis prior art | arxiv.org/abs/2606.23989 (CAMS) · doi.org/10.18653/2026.findings-aacl.246 · aclanthology.org/2024.naacl-long.32 (DiverseSumm) | citation/coverage failure modes |
