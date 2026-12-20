# Finding the sweet spot for local embedding models

**Date:** 2026-12-20  
**Status:** Research note and proposed evaluation plan  
**Companion note:** [`embedding-serving.md`](embedding-serving.md) — serving alternatives and the original Pascal/GTX 1070 investigation.

## 1. Purpose

This note extends the original serving investigation from *which server can run embeddings on this machine?* to the broader question: *which combination of embedding model, chunking strategy, retrieval method and serving engine gives the best quality/performance trade-off for the intended consumers?*

The target consumers are:

1. **Codebase indexers and code search** — natural-language-to-code, code-to-code, symbol/function lookup, implementation discovery and cross-file context.
2. **Text RAG and knowledge retrieval** — documentation, notes, architecture decisions and long-form technical material.
3. **GraphRAG / knowledge and ontology applications** — entity descriptions, aliases, source text units, relationships and community summaries.

The main recommendation is to benchmark at least two embedding paths rather than assume that one general-purpose model will be optimal for every workload:

- A general-purpose multilingual text embedding model for documents and graph-related text.
- A code-specialised embedding model for source-code retrieval, subject to a local benchmark proving its value.

The graph itself remains structured data. Embeddings support semantic candidate discovery; they do not replace entity resolution, typed relationships or graph traversal.

## 2. Hardware and baseline

The machine and current deployment are described in the companion note:

| Component | Current setup |
|---|---|
| CPU | Intel i5-14400F |
| RAM | 64 GB DDR4-2133 |
| GPU | GTX 1070, 8 GB VRAM, Pascal / compute capability 6.1 |
| Serving | Ollama in Docker |
| Current model | `nomic-embed-text`, 768 dimensions |
| Current use | RAG-style semantic search |

Important inherited constraints from the serving note:

- Treat the Pascal CUDA compatibility path as a deployment constraint. Pin a known-working CUDA/runtime and container combination rather than assuming the newest image will support the GTX 1070.
- TEI and vLLM GPU support are not suitable for this Pascal card according to the original investigation. TEI remains a possible CPU-serving option.
- The 8 GB VRAM budget may also be needed by the local generative model. Benchmark embeddings both in isolation and while that model is active.
- No local throughput benchmark has yet been run. All performance expectations should therefore be treated as hypotheses until measured on this machine.

## 3. Workloads should be evaluated separately

| Workload | Typical query | Retrieval unit | Main concern |
|---|---|---|---|
| Text retrieval | “Where is the deployment process explained?” | Paragraph / document chunk | Semantic relevance and terminology |
| Code retrieval | “Find the retry logic for failed HTTP calls” | Function, method, class or module | Ranking the correct symbol or implementation highly |
| Entity retrieval | “Find the service that owns billing” | Entity description / alias | Entity matching, aliases and disambiguation |
| Relationship retrieval | “What depends on the event processor?” | Graph edge and neighbouring nodes | Structured traversal and relationship semantics |
| Community/global retrieval | “What are the main architectural themes?” | Community report / summary | Coverage of high-level concepts |

These are related workloads, but they are not interchangeable. In particular, code retrieval often benefits from a specialist encoder and lexical retrieval, while GraphRAG needs both semantic retrieval and structured graph operations.

## 4. Model shortlist

The following is a deliberately small shortlist. Model-card facts are included to guide testing, not to predict local speed or quality. Model benchmark numbers should not be compared across unrelated benchmark suites as if they were a single leaderboard.

### 4.1 General-purpose text and knowledge

| Model | Parameters | Output dimensions | Maximum input | Licence / format notes | Role in the test |
|---|---:|---:|---:|---|---|
| `nomic-embed-text-v1.5` | 137M | 768 | 8,192 | Existing Ollama baseline | Control; preserve current results for comparison |
| `Qwen3-Embedding-0.6B` | 0.6B | Up to 1,024; configurable dimensions | 32K | Apache 2.0; GGUF distribution available | Primary general-purpose challenger |
| `EmbeddingGemma-300M` | 300M | 768; MRL options include 512/256/128 | 2,048 | Google Gemma licence; review its terms for the intended use | Smaller/short-context efficiency comparator |
| `snowflake-arctic-embed-m-v2.0` | 305M | 768 | 8,192 | Apache 2.0, per the original investigation | Optional alternative if longer input than Gemma is useful |

**Initial preference: Qwen3-Embedding-0.6B.** The model card lists 100+ languages, a 32K context window, up to 1,024 output dimensions, Matryoshka Representation Learning (MRL), and instruction-aware use. It is a useful candidate for a mixed technical corpus, but should still be tested against Nomic on the actual documents and queries.

**Efficiency control: EmbeddingGemma-300M.** Its 2,048-token limit is materially shorter than Qwen3's. It is worth testing for compact chunks and CPU-friendly operation, but is a weaker fit if the pipeline depends on long input segments.

### 4.2 Code retrieval

| Model | Parameters | Output dimensions | Maximum input | Licence / runtime notes | Role in the test |
|---|---:|---:|---:|---|---|
| `Qwen3-Embedding-0.6B` | 0.6B | Up to 1,024 | 32K | Apache 2.0; GGUF available | General-purpose baseline for code queries |
| `papr-embed-code-1-0.6b` | 0.6B | 1,024 | 8,192 | Apache 2.0; ONNX export; FastEmbed / ONNX Runtime path | First specialist code candidate |
| `jina-code-embeddings-0.5b` | 494M | 896 | 32K | CC-BY-NC-4.0; GGUF available | Optional specialist challenger; licence is non-commercial |

**Initial preference: benchmark Papr Code against the unmodified Qwen3 model.** Papr describes its model as Qwen3-Embedding-0.6B further trained for code retrieval. Its model card provides an ONNX int8 export and FastEmbed-compatible path, which makes it an interesting CPU-side candidate when the GTX 1070 is occupied by a generative model.

There are two important qualifications:

- Papr explicitly describes the model as code-focused, not a general-purpose upgrade. The model card reports weaker or flat results on some non-code tasks compared with its Qwen3 base model.
- Its published CoIR evaluation is substantially in-domain: the model card says the training data included the training splits of the CoIR tasks. Treat the published score as a useful implementation reference, not as a clean zero-shot comparison against unrelated models.

Jina Code Embeddings is a useful optional GGUF candidate if its licence is compatible with the intended use. The published licence is CC-BY-NC-4.0, so it should not be selected for commercial use without resolving those terms.

### 4.3 Shortlist to start with

Avoid testing every model at once. The first useful matrix is:

| Use case | Baseline | Challenger |
|---|---|---|
| Text RAG | Nomic | Qwen3 0.6B |
| Knowledge / graph text | Nomic | Qwen3 0.6B |
| Code search | Qwen3 0.6B | Papr Code 0.6B |
| Small-model efficiency | Nomic | EmbeddingGemma 300M |

Add Arctic Embed or Jina only if the first results leave a specific unresolved question.

## 5. Indexing and chunking strategy

Model comparisons are only meaningful if chunking and input preparation are controlled. Conversely, chunking should later be tested as an independent variable because it can have a large effect on retrieval quality.

### 5.1 Text and documentation

Start with three target chunk sizes, measured in tokens:

- 256 tokens — more precise retrieval, potentially less surrounding context.
- 512 tokens — a practical middle point.
- 1,024 tokens — more context per match, potentially less precise matching.

Use consistent overlap and preserve headings, section titles, source path and document metadata. Avoid splitting tables, code blocks or structured lists in ways that destroy their meaning.

### 5.2 Code

Prefer syntax-aware chunks to arbitrary fixed-size windows. A practical starting hierarchy is:

- Function or method as the primary retrievable unit.
- Class or type as a larger contextual unit.
- Module/file summary for broader context.
- Include symbol name, language, file path, enclosing type, imports and docstrings/comments as metadata or carefully constructed context.

Keep the original source span and line range so the retriever can return precise locations. Consider parent-child retrieval: retrieve the relevant function, then supply the containing class or module to the downstream model.

Do not rely on embeddings alone for identifiers. Combine vector retrieval with lexical search (exact symbol names, filenames, error strings and other identifiers) and, where available, language-server or AST-based symbol lookup.

### 5.3 Graph and ontology content

Keep graph-native data structured and embed selected textual representations:

| Collection | Suggested embedded content | Notes |
|---|---|---|
| `documents` | Original text units / chunks | Preserve source references and provenance |
| `entities` | Canonical name, aliases and concise description | Use a separate entity-resolution process after candidate retrieval |
| `communities` | Community summaries / reports | Useful for broad or global questions |
| `code` | Functions, methods, classes and module summaries | Use the code encoder and code-aware chunking |
| `relationships` (optional) | A textual rendering of selected typed edges | Supplement graph traversal; do not make vectors the source of truth for edges |

For example, an edge can be rendered as `Service A --depends_on--> Database B: short relationship description`. Keep its source edge ID, type, direction, properties and provenance in graph storage.

Microsoft GraphRAG's documentation illustrates why these representations should remain distinct: local search combines graph entities, related text units and community reports, while global search uses community reports to reason over the corpus as a whole. An embedding model assists with candidate selection; graph traversal and the query strategy do the rest.

## 6. Benchmark methodology

The goal is to create a repeatable local benchmark, not a one-off timing test.

### 6.1 Build labelled query sets

Create a small but representative evaluation set for each workload. An initial target is around 100 queries per workload, but a smaller manually labelled set is acceptable to get started.

For each query, record one or more relevant items (document IDs, symbol IDs, entity IDs, community report IDs). Include:

- Natural-language questions using domain-specific terminology.
- Exact identifier and filename lookups.
- Synonyms, abbreviations and aliases.
- Queries phrased differently from the source text.
- Code-to-code and natural-language-to-code queries.
- Graph questions that need a relationship or more than one hop.

Keep a held-out query subset for final comparison. Do not tune prompts, chunking and model-specific instructions against the entire test set and then report the same set as an unbiased result.

### 6.2 Quality metrics

Report metrics separately for each workload:

| Metric | Interpretation |
|---|---|
| Recall@10 | Whether relevant results appear within the first ten |
| MRR@10 | How high the first relevant result is ranked |
| nDCG@10 | Ranking quality when there are multiple graded relevant results |

For code search, pay particular attention to MRR and whether the correct function or symbol is in the first few results. For GraphRAG, also measure entity match accuracy, relationship retrieval, supporting-text retrieval and end-to-end answer grounding.

Do not use a generated answer's fluency as a proxy for retrieval quality. Evaluate the retrieved candidates separately from the downstream LLM answer.

### 6.3 Serving and resource metrics

Record the following for every model/runtime combination:

- Cold model-load time and warm-up time.
- Single-item latency and batch latency.
- p50 and p95 request latency.
- Documents/sec and input tokens/sec during bulk indexing.
- Sustained throughput at concurrency 1, 4 and 8.
- CPU utilisation, RAM use, GPU utilisation and peak VRAM.
- Throughput and latency while the local generative model is active.

Run at least one bulk-indexing test and one interactive-query test. Use the same input set and token budget when comparing runtimes. Repeat runs and record model revision, quantisation, batch settings, runtime version and CUDA/container version.

### 6.4 Dimension test

Qwen3 supports MRL output dimensions. After selecting a promising model, compare 512, 768 and 1,024 dimensions on the same labelled queries. Re-embed the corpus for each dimension and build a separate index.

Approximate raw float32 vector storage for one million vectors:

| Dimensions | Raw vector storage |
|---:|---:|
| 256 | 1.02 GB |
| 512 | 2.05 GB |
| 768 | 3.07 GB |
| 1,024 | 4.10 GB |

These figures exclude vector-index overhead, metadata, replication and database storage overhead. Lower dimensions may reduce storage and search cost, but retrieval quality must be measured rather than assumed.

## 7. Serving options

### 7.1 Keep Ollama as the baseline

Ollama remains the easiest reference point because it is already deployed. Test its native embedding endpoint with single inputs and batched arrays, then test multiple concurrent clients. Record the actual client request pattern: some consumers may send one request per chunk and accidentally prevent effective batching.

Do not assume the serving engine is the bottleneck before measuring it.

### 7.2 llama.cpp for GGUF models

`llama-server` is the primary dedicated GPU-serving candidate for GGUF embeddings on the GTX 1070. Its current server documentation describes an OpenAI-compatible `/v1/embeddings` endpoint, pooling options including `last`, configurable parallel slots and continuous batching.

Model-specific pooling is important. For example, the Papr Code model card specifies last-token pooling and L2 normalisation. Confirm the pooling expected by each model and validate returned vectors against its reference implementation before building a large index.

The original serving note identifies a Pascal-compatible CUDA build as a constraint. Pin the known-working image/toolchain and validate the server on this machine; do not assume a current upstream image will retain Pascal support.

### 7.3 FastEmbed / ONNX for CPU code embeddings

Papr Code's ONNX export offers a promising way to run code embeddings without occupying GPU memory. The model card documents an int8 ONNX export of approximately 1.12 GB and FastEmbed compatibility. Treat the published speed and quality data as reference information, not a prediction for the i5-14400F; measure locally.

FastEmbed is a library rather than a complete standalone service. If a consumer needs HTTP, wrap the library in a small local service or route it through a common embedding gateway.

### 7.4 Common API / routing layer

Expose a stable internal interface with separate model identifiers, for example:

- `text-general-v1` → selected general-purpose text encoder.
- `code-search-v1` → selected code-specialist encoder.

The routing layer should centralise batching, queue limits, request tracing, model revision metadata and health checks. Keep query and document embedding instructions consistent with each model's intended usage.

Store the model name, exact revision, dimensions, preprocessing/template version and chunker version with the index metadata. A model change, instruction-template change or dimension change should be treated as a re-indexing event. Equal vector dimensions do not make embeddings from different models compatible.

## 8. Proposed architecture

```text
Code indexer ─────────┐
Text / RAG app ────────┼──> Embedding API / router
GraphRAG app ─────────┘          │
                                ├── GPU: llama.cpp / GGUF
                                │      └── General-purpose encoder
                                │
                                └── CPU: FastEmbed / ONNX
                                       └── Code-specialist encoder

Retrieval stores:
  documents   – general-purpose vectors
  entities    – general-purpose vectors + graph IDs
  communities – general-purpose vectors
  code        – code-specialist vectors + symbol metadata

Graph database remains authoritative for nodes, edges, types and provenance.
```

This is a target to test, not a requirement to deploy immediately. Initially it may be simpler to run both candidate models in one-off benchmark scripts and introduce a router only after the winning choices are clear.

## 9. Recommended experiment sequence

1. **Establish the baseline.** Run the current Nomic/Ollama configuration against fixed text, code and graph query sets. Record retrieval quality and serving metrics.
2. **Compare general encoders.** Re-run the same text and graph cases with Qwen3-Embedding-0.6B. Add EmbeddingGemma as an efficiency comparison if useful.
3. **Compare code encoders.** Compare Qwen3-Embedding-0.6B with Papr Code 0.6B. Keep chunking and query set fixed, and use the specialist model's documented query instruction format.
4. **Compare runtimes.** For the same compatible GGUF model, compare Ollama and llama.cpp. Test batch and concurrency effects. Compare Papr ONNX on CPU separately.
5. **Tune chunking.** Only after initial model comparisons, test text chunk sizes and AST-aware code chunking.
6. **Tune dimensions.** Compare Qwen3 at 512, 768 and 1,024 dimensions, including index size and search latency.
7. **Run realistic contention tests.** Repeat indexing and interactive queries while the local generative model is using the GPU.
8. **Choose per workload.** Select the smallest/fastest model that meets the retrieval-quality target for each workload, rather than choosing a universal winner.

## 10. Initial recommendation

The working hypothesis is:

| Component | Candidate to test first | Reason |
|---|---|---|
| Text and knowledge embeddings | Qwen3-Embedding-0.6B Q8 GGUF | Strong general-purpose candidate; long context, configurable dimensions and instruction-aware usage |
| Code embeddings | Papr Code 0.6B ONNX int8 | Code-specialised and offers a CPU execution path |
| Small-model comparison | EmbeddingGemma-300M | Tests whether a smaller encoder is sufficient for short chunks |
| GGUF server | llama.cpp | Dedicated embedding endpoint and batching controls; Pascal build must be validated |
| Existing reference | Nomic through Ollama | Baseline for quality and operational simplicity |
| Retrieval | Dense + lexical for text/code; graph traversal for graph relations | Avoids relying on dense vectors for exact identifiers or structured edges |

The first three questions to answer are:

1. Does Qwen3 materially improve retrieval over Nomic on the actual documents and graph text?
2. Does Papr Code materially improve code search over Qwen3, enough to justify a second model and index?
3. Does llama.cpp provide a measurable advantage over Ollama at the real concurrency and batch sizes used by the indexers?

No local benchmark has yet answered these questions. The recommendation is therefore a test plan and initial hypothesis, not a claim that the proposed combination has already been proven fastest or most accurate on this machine.

## 11. Sources and further reading

### Companion research

- [`embedding-serving.md`](embedding-serving.md) — original December 9, 2026 investigation of Ollama alternatives, Pascal support and serving constraints.

### Model cards

- [Qwen3-Embedding-0.6B — Hugging Face](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- [Qwen3-Embedding-0.6B-GGUF — Hugging Face](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF)
- [EmbeddingGemma-300M — Hugging Face](https://huggingface.co/google/embeddinggemma-300m)
- [Papr Embed Code 1 0.6B — Hugging Face](https://huggingface.co/papr-ai/papr-embed-code-1-0.6b)
- [Jina Code Embeddings 0.5B — Jina](https://jina.ai/models/jina-code-embeddings-0.5b/)

### Serving and GraphRAG

- [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [Microsoft GraphRAG — query overview](https://microsoft.github.io/graphrag/query/overview/)
- [Microsoft GraphRAG — local search](https://microsoft.github.io/graphrag/query/local_search/)
- [Microsoft GraphRAG — global search](https://microsoft.github.io/graphrag/query/global_search/)

---

**Research status:** No local benchmarks run yet. Model selection, runtime performance and the final two-encoder architecture remain to be validated on the i5-14400F / GTX 1070 machine.
