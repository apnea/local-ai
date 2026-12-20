# Embedding model selection & benchmarking methodology (research note, 2026-12-20)

Companion to `embedding-serving.md` (2026-12-09). Context: **i5-14400F, 64GB DDR4-2133, GTX 1070 8GB (Pascal sm_61)** — GPU **dedicated solely to embeddings**. Consumers: codebase indexer and GraphRAG / ontology knowledge graphs.

---

## 1. Follow-up: FastEmbed CPU-only claim

- **Source checked:** `https://resources.criodo.com/tested/fastembed-benchmark`
- **Findings:** FastEmbed has a tiny install footprint (~63 MB vs. 3.14 GB for Sentence-Transformers) and fast cold starts (0.47s vs. 3.74s). However, on actual throughput benchmarks (SciFact abstracts, Docker on M1 Pro), Sentence-Transformers outperformed FastEmbed—meaning ONNX CPU is not universally faster.
- **Architectural fit:** FastEmbed is an *in-process Python library*, not a shared HTTP server. With multiple consumers (codebase indexer + GraphRAG), each process loads duplicate weights into RAM and manages its own batching.
- **Verdict:** Skip FastEmbed. Since the GTX 1070 is dedicated to embeddings, run **`llama.cpp` `llama-server`** (CUDA $\le 12.9$) for shared `/v1/embeddings` serving with continuous batching. If pure-CPU serving is ever needed later, use Hugging Face **TEI (CPU build)** instead.

---

## 2. Consumer requirements & deployment strategy

### One container vs. two containers
Because the 8GB GTX 1070 is dedicated to embeddings and sub-1B models take only ~0.7–1.2 GB VRAM, running multiple pinned `llama-server` containers (e.g., `:8081` and `:8082`) is easy. However:
- **Start with Option A — One unified model (recommended):** A strong generalist like `Qwen3-Embedding-0.6B` or `bge-m3` embeds both code and natural language into the **same vector space**. This enables cross-modal search (plain-English GraphRAG query matching a code function) with simpler maintenance.
- **Split into Option B — Two containers** only if the codebase indexer and GraphRAG use completely separate vector DBs *and* local evals show a clear speed or accuracy win from specializing.

### Zero query-prefix hassle
`Qwen3-Embedding-0.6B` is instruction-aware (prepending a task instruction on the *query* side improves retrieval by ~1%–5%).
- **If clients support query prefixes:** Use `Qwen3-Embedding-0.6B` (32K context, strong on both MTEB-Code and GraphRAG STS/clustering; supports MRL truncation from 1024 down to 512/256 dims).
- **If zero prefix config is preferred:** Use **`bge-m3`** (568M, 1024-dim, 8K ctx, dense mode in `llama.cpp`) or **`snowflake-arctic-embed-m-v2.0`** (305M, 768-dim, 8K ctx, drop-in dimension match for `nomic-embed-text`). Note: `EmbeddingGemma-300m` is fast and strong on text, but its 2048-token context can be tight for large source files.

---

## 3. Benchmarking framework (what to use & what to skip)

- **Skip agentic harnesses (Terminal-Bench, Harbor):** Designed for full sandboxed coding-agent workflows (LLM + tool use + Docker). They add heavy overhead and measure agent harness performance rather than vector retrieval quality.
- **Use deterministic retrieval metrics first** (no LLM-as-a-judge noise, fast, free):

| Tool | Best For | Hassle | Notes |
|---|---|---|---|
| **Python script (`numpy` / `ranx`)** | Pure embedding & retrieval scoring (Hit@K, MRR, NDCG) | **Lowest** | Embed chunks + queries, compute cosine similarity, score directly. |
| **Ragas** | Batch RAG pipeline eval (context precision/recall) | Low | Apache-2.0 Python library; uses LLM-as-a-judge for end-to-end metrics. |
| **DeepEval** | CI/CD regression tests via `pytest` | Medium | Useful once a model is chosen to catch regressions across chunking changes. |
| **TruLens** | Live tracing & debugging | Medium | Local dashboard + OpenTelemetry to inspect failing GraphRAG queries. |

---

## 4. Concrete 4-step sweet-spot methodology

1. **Build a 30-item static golden dataset (`eval.json`)** from real data:
   - **15 Codebase pairs:** Natural-language question $\rightarrow$ exact target file/function chunk ID.
   - **15 GraphRAG/Ontology pairs:** Synonym/paraphrased entity labels that *should* cluster together, plus hard-negative near-misses that *should not*.
2. **Benchmark throughput & VRAM under concurrent load:**
   - Send ~1,000 real chunks at **concurrency 16–32** to `/v1/embeddings` on each candidate `llama-server` container.
   - Record **texts/sec** and **peak VRAM** (`nvidia-smi`) to verify headroom on the 8GB 1070.
3. **Score retrieval quality deterministically:**
   - Run `Qwen3-Embedding-0.6B` (with and without query prefix), `bge-m3`, `snowflake-arctic-embed-m-v2.0`, and `nomic-embed-text` (baseline). Optionally test quantized `Qwen3-Embedding-4B` since VRAM is free.
   - Measure **Hit@3 / Hit@5**, **MRR** (Mean Reciprocal Rank), and **Cosine Separation** for GraphRAG:
     $$\text{Separation} = \overline{\cos}(\text{true pairs}) - \overline{\cos}(\text{hard negatives})$$
4. **Plot the Pareto frontier:**
   - Eliminate dominated models (both slower and lower-scoring).
   - Pick the simplest unified model on the frontier—e.g., if a 300M model hits ~90–95% of `0.6B`'s Hit@5 at 2×–3× throughput, take the speed win; if `bge-m3` or `Qwen3` delivers noticeably wider cosine separation on ontology entities, take the quality win.