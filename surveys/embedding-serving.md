# Embedding serving alternatives for ollama (research note, 2026-12-09)

Machine: i5-14400F, 64GB DDR4-2133, GTX 1070 8GB (Pascal sm_61). Current state: `ollama` docker
container, only model `nomic-embed-text` (274MB, 768-dim), used for RAG-style semantic search.
Researched by a background agent from current web sources (Dec 2026); sources inline. No local
benchmarks run yet — throughput numbers marked **E** are estimates from cited external tests.
Re-examined 2026-12-20 against the two quarantined feedback notes
([gemini](feedback/embedding-serving-gemini.md), [openai](feedback/embedding-serving-openai.md)) —
see [§5](#5-re-examination-2026-12-20); the benchmark methodology now lives in those companions.

## 1. Stack comparison (Pascal sm_61 context)

| Stack | 1070 GPU | CPU speed | Batching | OpenAI API | Docker effort | Footprint |
|---|---|---|---|---|---|---|
| **llama.cpp llama-server** | **Yes** — full CUDA path, community-verified on sm_61 ([nocthoughts sm_61 guide](https://nocthoughts.com/2026/12/03/pascal-sm61-cuda-optimizations-for-llama-cpp.html)). Caveat: stay on CUDA ≤12.9 (CUDA 13.0 dropped pre-Turing; [mrlatte](https://www.mrlatte.net/en/research/2026/08/23/gpu-support-window-vs-asset-life)) | Good, GGUF-quantized ([bigiron CPU test](https://www.bigiron.cc/guides/serving-embedding-models-ollama-does-not-have-llama-cpp-and-tei)) | Token-level continuous batching (`-b`/`-ub`, `-np` slots) ([multigrid guide](https://multigrid.ai/learn/llamacpp-embeddings-serving)) | Yes (`/v1/embeddings`) | Low (official `ghcr.io/ggml-org/llama.cpp:server-cuda`) | Tiny |
| **TEI (HF)** | **No GPU** — rejects CC <7.5, explicitly GTX 1000 series ([HF docs](https://huggingface.co/docs/text-embeddings-inference/en/supported_models)) | Best-in-class CPU (e5-large ~285 texts/s homelab test) | Best dynamic token batching, CPU-only relevance here | Yes | Low | Small |
| **infinity** | Likely yes, fp16 only (bf16 needs Ampere+) ([v3 docs](https://michaelfeil.eu/infinity/main/v3)); needs PyTorch CUDA ≤12.6 wheels for Pascal ([mrlatte](https://www.mrlatte.net/en/research/2026/08/23/gpu-support-window-vs-asset-life)) — **inference unverified on 1070** | OK (torch/CT2/ONNX backends) | Dynamic batching | Yes | Medium | GB-scale |
| **FastEmbed / ONNX** | Library, not server; CPU | Fast for small models (~100s docs/s MiniLM-class on 8 cores; results vary — [cemsina](https://github.com/cemsina/fasttextembed), [Crio](https://resources.criodo.com/tested/fastembed-benchmark)); 2026-12-20 re-check: footprint/cold-start win only, throughput loses to sentence-transformers in that same Crio test — skip for this box (§5) | Client-side only | No | N/A | Tiny |
| **vLLM** | **No** — hard floor CC 7.5 ([vLLM #963](https://github.com/vllm-project/vllm/issues/963)) | n/a | — | Yes | High | High |
| **Ollama (current)** | Yes (CC 5.0+ documented; [localaimaster matrix](https://localaimaster.com/blog/gpu-support-matrix-cuda-rocm)) | OK (llama.cpp underneath) | Sequential per-model queue ([see §2](https://computingforgeeks.com/ollama-vs-vllm-vs-llama-cpp)) | Partial (`/v1/embeddings` proxy; native `/api/embed` batch) | Lowest | Medium |

Pascal facts: fp16 works, no bf16 tensor support before Ampere; no FlashAttention-2 kernels ever shipped
for Pascal — TEI/infinity/vLLM flash paths are off the table; llama.cpp's ggml attention runs fine.

## 2. Ollama embedding-throughput limitations (evidence)

- Sequential per-model pipeline: aggregate throughput stays flat as concurrency rises — "a queue, not a
  batch" (39.1 tok/s at both 1 and 32 concurrent requests on a 4090; [ComputingForGeeks](https://computingforgeeks.com/ollama-vs-vllm-vs-llama-cpp)); ~6x throughput gap at 10 concurrent vs continuous-batching engines ([Sitepoint](https://www.sitepoint.com/ollama-vs-vllm-a-migration-guide-for-scaling-teams)).
- [ollama #7400](https://github.com/ollama/ollama/issues/7400): batched `/api/embed` measured ~2x slower
  than sentence-transformers on identical model/vectors.
- Downstream tools commonly hit the single-text endpoint and fan out one request per chunk
  ([openclaw #45944](https://github.com/openclaw/openclaw/issues/45944)).
- Uncertainty: no published Pascal-specific ollama-vs-llama-server embedding benchmark found; relative
  gains should track the numbers above, scaled down for a 1070.

## 3. Embedding model tiers (MTEB retrieval where known)

| Tier | Model | Size | Dims | Max ctx | MTEB eng v2 | Notes |
|---|---|---|---|---|---|---|
| Baseline | nomic-embed-text-v1.5 (current) | 137M | 768 | 8192 | 47.97 ([supermemory table](https://supermemory.ai/blog/best-open-source-embedding-models-benchmarked-and-ranked)) | weakest of the set |
| Small/fast | **EmbeddingGemma-300m** | 300M | 768 | 2048 | 69.67 ([futureagi](https://futureagi.com/blogs/best-embedding-models-2025)) | big quality jump, short ctx |
| Small/fast | snowflake-arctic-embed-m-v2.0 | 305M | 768 | 8192 | 58.41 / 54.83 multi | Apache-2.0, keeps 8k ctx |
| Higher quality | **Qwen3-Embedding-0.6B** | 0.6B | 1024 (MRL) | 32768 | 70.70 ([official GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF)) | Apache-2.0; needs instruction-prompt for queries |
| Higher quality | bge-m3 | 568M | 1024 | 8192 | strong multilingual | dense-only in llama.cpp upstream; hybrid multi-head in [PR #25109](https://github.com/ggml-org/llama.cpp/issues/25109) |
| Stretch | Qwen3-Embedding-4B / 8B | 4–8B | 2560/4096 | 32k | 74.60 / 75.22 | 8GB VRAM forces heavy quant — not recommended here |

CPU expectations: 137–300M BERT-class ≈ hundreds of texts/s on this i5 (from the bigiron 72–285 texts/s
range); 0.6B–568M ≈ tens of texts/s CPU, comfortably GPU-fast on the 1070. No direct 1070 embedding
benchmarks found — **estimate**.

## 4. Recommendation for this box

**llama.cpp `llama-server` (official CUDA docker) with:**
1. **Qwen3-Embedding-0.6B Q8_0 (~0.7GB)** — primary RAG pick: 70.70 vs nomic's ~48 MTEB eng v2, 32k ctx,
   trivial fit, llama.cpp-supported.
2. **EmbeddingGemma-300m or arctic-embed-m-v2.0** as fast 768-dim fallback if dimension compatibility
   with the existing corpus matters — otherwise re-embed once for Qwen3's 1024 dims.

Expected gains: quality is the headline; throughput over ollama is modest at concurrency 1 (same engine
underneath, ~0–15% E) and grows several-fold under concurrent indexing load (inference from the 6x/2x
cited evidence — **uncertain on Pascal specifically**). Migration: low-moderate — new container, endpoint
swap; `/v1/embeddings` is OpenAI-compatible so most clients need only a base-URL change. Keep the
580-driver legacy branch and a CUDA ≤12.9-based image. If the GPU must stay free for the LLM, TEI (CPU
build) is the best pure-CPU alternative.

Follow-up (2026-12-20): the FastEmbed CPU-only claim was investigated — resolved, see §5.

## 5. Re-examination (2026-12-20)

Both feedback notes reviewed against this note. Net effect: the serving recommendation (§4) stands
with wider consensus; the open question widens from "which server + model" to "model × chunking ×
retrieval × server per workload" ([openai](feedback/embedding-serving-openai.md) §1, §5); two claims
above are corrected or reframed.

**Resolved — FastEmbed follow-up (was §4 tail; [gemini](feedback/embedding-serving-gemini.md) §1):**
the Crio benchmark checks out as footprint/cold-start only (~63MB vs 3.14GB install, 0.47s vs 3.74s
cold start); on throughput sentence-transformers beat FastEmbed in the same test, so ONNX CPU is not
universally faster. Architectural killer: FastEmbed is an in-process library — with two consumers
(codebase indexer + GraphRAG) it means duplicate weights in RAM and per-process batching. **Skip
FastEmbed**; TEI (CPU build) remains the pure-CPU alternative.

**Confirmed by both notes:** llama.cpp `llama-server` (CUDA ≤12.9 image) as primary server;
Qwen3-Embedding-0.6B Q8 GGUF as primary model; nomic-embed-text kept as the measured baseline.

**Corrected / reframed:**
- **Ollama (§2, §4):** the queueing evidence stands, but per the openai note (§7.1) the engine is a
  baseline to measure, not an assumed bottleneck — the cited 6x/2x gaps are hypotheses until serving
  metrics (§6.3 of the openai note) exist on this box. Benchmark Ollama's native `/api/embed` batched
  and single-request paths before migrating.
- **MTEB column (§3):** numbers come from different blog suites; treat cross-row ordering as
  approximate (openai §4 warning: never compare across unrelated benchmark suites as one leaderboard).
- **EmbeddingGemma-300m (§3, §4):** 2048-token ctx is tight for large source files (gemini §2);
  snowflake-arctic-m-v2.0 keeps 8k ctx at the same 768 dims and is the safer 768-dim fallback.

**Added by feedback (extends §3):** papr-embed-code-1-0.6b (code specialist fine-tuned from
Qwen3-0.6B; ONNX int8 ~1.12GB, CPU path when the GPU is busy — but its published CoIR score is
in-domain: training included the CoIR train splits, so it is not a clean zero-shot comparison) and
jina-code-embeddings-0.5b (CC-BY-NC-4.0 — resolve licence terms before any use). Deployment caveats:
model-specific pooling/normalisation (e.g. last-token + L2 for Papr) must be validated against each
model's reference implementation before building a large index; index metadata must record model
revision, dims, template and chunker version, and any change is a re-indexing event.

**One model or two — apparent conflict, actually compatible:** gemini §2 says start with one unified
encoder (Option A), split containers only if evals show a win; openai §8's two-encoder architecture
(GPU generalist + CPU code specialist) is explicitly "a target to test". Sequence: benchmark Papr vs
Qwen3 on a fixed code query set first (openai Q2); adopt the split only on a measured win.

**GPU allocation — resolved 2026-12-20 (owner decision):** the 1070 is **dedicated to embeddings**;
openai §2's shared-GPU premise and its contention tests are dropped from the plan. CPU stays in as a
secondary arm because throughput claims exist there: TEI CPU build (its ~285 texts/s claim), Papr
ONNX int8 (needs a small HTTP wrapper for shared serving — FastEmbed itself stays skipped per
above), and a llama-server CPU-only GGUF run as a datapoint. Measure bulk-index throughput and
interactive latency separately; expectation: 0.6B-class on this i5 ≈ tens of texts/s **E** vs GPU
hundreds, so CPU suits incremental re-indexing, not full-corpus re-embeds.

**Methodology is owned by the companions:** gemini §3–4 is the fast deterministic screen (30-item
golden set → throughput/VRAM at concurrency 16–32 → Hit@K / MRR / cosine separation → Pareto
frontier; skip agentic harnesses); openai §6 + §9 is the full repeatable benchmark (labelled sets
per workload, Recall@10 / MRR@10 / nDCG@10, held-out subset, chunking and MRL-dimension tuning,
contention tests, 8-step sequence). This note's §4 recommendation is therefore explicitly a
hypothesis for that plan, not a conclusion.

**Phase-1 simplification (owner decision, 2026-12-20):** the model/chunking bake-off runs entirely
on ollama — all candidates are in the library (`qwen3-embedding:0.6b` 639MB/32K ctx,
`embeddinggemma:300m` 622MB/2K, `snowflake-arctic-embed2:568m` 1.2GB/8K; nomic already present).
The llama-server arm is deferred, not deleted: it enters only if ollama's sequential queue shows up
as a bottleneck at the indexer's real indexing concurrency. Papr Code stays in the ONNX/CPU arm
(no official GGUF per openai §4.2); a DIY GGUF conversion is feasible (Qwen3-Embedding
architecture) but pooling config would need validation — only worth it if the CPU-arm result
justifies a GPU serving slot. Caveat: model query instructions (Qwen3's) are applied client-side by
the eval harness, ollama does not add them. Discrepancy to resolve at pull time: §3 lists
arctic-m-v2.0 as 305M/768-dim but ollama's tag is `arctic-embed2:568m`/1.2GB — check the HF card
before comparing (uncertain which variant the tag maps to).