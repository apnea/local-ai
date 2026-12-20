Your research note is a good starting point. I would take it one step further and approach this as a **small, controlled benchmarking exercise across three retrieval workloads**, rather than simply looking for the best embedding model.

For your hardware, I suspect the sweet spot will be a combination of:

1. A general-purpose embedding model for text, documentation and GraphRAG.
2. A code-specialised embedding model for source-code indexing.
3. A serving layer that can use both GPU and CPU, with batching and concurrency suited to your actual workloads.

You probably don't need a 4B or 8B embedding model. Getting the indexing strategy, model choice, retrieval method and serving configuration right will likely make a bigger difference.

# **1. First, understand the workloads separately**

Your two consumers have quite different requirements.

[Modular Programming: Benefits, Challenges, and Modern Applications](https://images.openai.com/static-rsc-4/HpN0JlxiprsXS0tGVSs1Brgp5R_97MJ-7W-x5T_3Q9fPYW9YAvujAuK-FhUh7ElYxKl3ftZw23MMFhHElgnjUceQCu9g-MSoioHzlHWkTGc1ClaavoLFsqi_sXinPSYtY8QX0MtJhL1BFIs2sstQukWJt7quFt76FAN8gYf4914?purpose=inline)

**A. Codebase indexing**

Finding functions, classes, implementations, dependencies, usages and relevant code from natural-language questions.

Primary concern: semantic code retrieval, symbol retrieval and cross-file relationships.

[Cerebro Dynamics — Software & Technology](https://images.openai.com/static-rsc-4/UqpSFFtDNK6E4bB1qg1VOvVReT0EcZJzindhH-JCbFkUCkhf5BGjh3TdVV37Igj_PuHVEN7xjadKy5qR72gu8_wjVdEOBzUD6GTAbTLbo9Kf3-sdz1En3-__CKan9kMvFqSUjVqqbs_p130fHwSNj6A8oEmMs9LEvalF3wYg_JM?purpose=inline)

**B. Knowledge and GraphRAG**

Finding related concepts, entities, documents, relationships, facts and community summaries.

Primary concern: semantic similarity, entity resolution, terminology and contextual relevance.

I'd avoid assuming one model will be optimal for both.

There is also a third distinction worth making:

| Retrieval workload         | What needs to be retrieved                                                  |
| -------------------------- | --------------------------------------------------------------------------- |
| Natural-language retrieval | Documents, paragraphs, explanations                                         |
| Code retrieval             | Functions, classes, code snippets                                           |
| Graph retrieval            | Entity descriptions, relationship descriptions, communities and source text |

The third workload doesn't necessarily require a third embedding model. It requires a different indexing and retrieval strategy.

# **2. My proposed model shortlist**

Your note recommends Qwen3-Embedding-0.6B as the primary model. I agree with using it as the initial challenger to Nomic.

However, there is another model worth adding to the investigation: Papr's code-specialised 0.6B model.

Here's the shortlist I'd actually test.

## **General-purpose text and knowledge**

[Yatian Pang](https://images.openai.com/static-rsc-4/fjRwpS9EkbyertvWvwd_nwQpq_DUJRioUc1wHveDlpOnhvZ5DgIdYokEotZ3l7Yet04MQPZrKW-vwOW-UwjJY9ZDTiTpqnS6xswJeY_DIwnCe5blkFHlEVqMJkphToFhIB3nUmjSuQxAFQoB_-2dhCnRvpX2zRergkNajdcOrC0?purpose=inline)

**Qwen3-Embedding-0.6B**

First choice to test

0.6B parameters · 1024 dimensions · 32K context

This would be my primary candidate for general RAG, knowledge retrieval and GraphRAG. Supports multilingual retrieval, code retrieval and configurable embedding dimensions. It also supports task-specific instructions.

Sources: [Model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF?hardware=gtx-1070\&utm_source=chatgpt.com) · [Qwen technical overview](https://qwenlm.github.io/blog/qwen3-embedding/?utm_source=chatgpt.com)

[Unveiling the Potential of Gemma as Open Source LLM | by JOAN SANTOSO | Medium](https://images.openai.com/static-rsc-4/6_Yhk3Zv4h4NhQuSP3c1gBJyIZ2cLX04ZyD6T7SkeWVk-UDSHc6-yW-S0Vmmu0dt6FKfvjXmwxxlxHiVBTKtkCJTkXKXgTgTT72iFlAZrwalNci8IDPdmmYZSPgJZmouQrN7nB12f2UoOILp48vPgGiKeqfJOvf3Z90JC3Lfa4w?purpose=inline)

**EmbeddingGemma-300M**

Efficiency comparator

300M parameters · 768 dimensions · 2048 context

Interesting because it offers a smaller footprint, has a GGUF distribution and works with llama.cpp and Ollama. I'd use it to establish how much quality you're sacrificing for a smaller and potentially faster model.

Sources: [GGUF model](https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/tree/main?utm_source=chatgpt.com) · [Ollama instructions](https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF?local-app=ollama\&utm_source=chatgpt.com)

[Snowflake Appoints Brian Robins as Chief Financial Officer](https://images.openai.com/static-rsc-4/Bvdybh1yaHlo1v9mIoYDM_Xkd8pcRlvNxQnkiF-PQIpvVjjtumr3JmAe-iS8ql_9FAitDH4J218eZl7eQ_LKvLXWuCikC6ncYvcl5qhPPZFcrHxx1tm4fJXAiioomxKugBy49qw8qq-2qVEcP_vq1N7tDPMmVwHTNUBHohWzD0w?purpose=inline)

**Snowflake Arctic Embed M v2.0**

305M parameters · 768 dimensions · 8192 context

Keep this as an optional third general-purpose benchmark, particularly if longer document chunks and staying with a 768-dimensional schema are important.

One important point about compatibility: having two embedding models that both output 768 dimensions does NOT make their vector spaces interchangeable. Changing models requires re-embedding the corpus, even when the dimensions stay the same.

## **Code-specific retrieval**

This is where I'd introduce a separate model comparison.

[Apple](https://images.openai.com/static-rsc-4/A7hRnzQmYHFmsKk9yQq0zS5dvs5H7PtO7R0NI1BYQMbW82sPOGLeB22Vg9mGGmRmlYpk8l-8fCLOE5kEzddsKqv7DHNr_RWBNW9BHl699Y8MwZDALdhAP8BbVMtFOZX---xnsfMKkPcDsO5VpEfXH7SSAnnRXp6qg5vod-pj74M?purpose=inline)

**Papr Embed Code 1 – 0.6B**

Interesting new candidate

0.6B parameters · 1024 dimensions · 8192 context

Fine-tuned from Qwen3-Embedding-0.6B specifically for code retrieval. Supports natural-language-to-code, code-to-code and SQL retrieval.

Apache 2.0, with ONNX and FastEmbed support. This makes it particularly interesting for your CPU-serving experiments.

The important catch: its model card reports that it is flat to worse than the original Qwen3 on non-code retrieval. It should therefore be evaluated as a specialist rather than a replacement for your general-purpose model.

Sources: [Model card and evaluation](https://huggingface.co/papr-ai/papr-embed-code-1-0.6b?utm_source=chatgpt.com) · [Release details](https://www.papr.ai/blog/introducing-papr-embed-schema-native?utm_source=chatgpt.com)

[SEA-HELM Leaderboard](https://images.openai.com/static-rsc-4/JgRK0qmmAgRid43nlQeA1luNw-YcaJAUynGocfpbB5iV_0-V5Ungri2CU9qmZko-56JsKV_N_1MVEDw6G8kMOLIbbBWSA-O7YPuDyudXZC0Z_UN1TfqMjV2Ii9cJEfZ7YdORSIgxAuWW8Yxp1BDJt8a8fnvaGmmou1Avuz8DoeE?purpose=inline)

**Jina Code Embeddings 0.5B**

0.5B parameters · 896 dimensions · 32K maximum context

Another useful candidate because a GGUF version exists for llama.cpp. Supports different code retrieval tasks and task-specific instructions.

Licensing caveat: the model uses CC-BY-NC-4.0, so check the restrictions before using it commercially.

Source: [Jina Code model card](https://huggingface.co/jinaai/jina-code-embeddings-0.5b-GGUF?local-app=lemonade\&utm_source=chatgpt.com)

I'd also benchmark the unmodified Qwen3-Embedding-0.6B on code. That gives you a useful controlled comparison: the general-purpose base model versus a model fine-tuned for code retrieval.

**My initial model matrix:**

| Workload        | Baseline   | Challenger          |
| --------------- | ---------- | ------------------- |
| Text RAG        | Nomic      | Qwen3 0.6B          |
| Knowledge graph | Nomic      | Qwen3 0.6B          |
| Code indexing   | Qwen3 0.6B | Papr Code 0.6B      |
| Efficiency      | Nomic      | EmbeddingGemma 300M |

This is enough to get meaningful results without turning benchmarking into a large infrastructure project.

# **3. How to actually find the sweet spot**

This is probably the most important part.

I would establish a local benchmark using your actual data rather than relying primarily on MTEB scores.

MTEB is useful for filtering candidates, but your codebase and knowledge graph will have different terminology, chunking, query patterns and retrieval requirements.

## **Step 1: Create a representative test corpus**

Make three datasets.

**Dataset A – Codebase**

Choose a representative selection of your source code and construct queries such as:

- Where is authentication handled?
- Find the implementation responsible for retrying failed requests.
- Which functions call this particular method?
- Find another implementation of this interface.
- Where is the database connection pool configured?
- Find the code that handles a particular exception.

Include some identifier-based and code-to-code queries as well.

**Dataset B – Text and documentation**

Include:

- Technical documentation.
- Markdown notes.
- Architecture decisions.
- Configuration files.
- Design documents.
- Long-form explanations.
- Questions involving acronyms and domain-specific terminology.

**Dataset C – Knowledge graph**

Include representative:

- Entity descriptions.
- Entity aliases.
- Relationship descriptions.
- Source text units.
- Community summaries.
- Questions involving multi-hop relationships.

The important thing is to have queries with known relevant results.

I'd initially aim for approximately 100 test queries per workload, with manually identified relevant documents, chunks, symbols or graph entities.

Keep some queries out of any prompt-tuning or model-specific experimentation so that you're testing generalisation rather than memorisation.

## **Step 2: Fix the chunking strategy**

This is a critical variable.

You don't want to conclude that one embedding model is better simply because it happened to receive better input chunks.

For text, test a few chunk sizes:

| Experiment | Chunk target |
| ---------- | ------------ |
| Small      | 256 tokens   |
| Medium     | 512 tokens   |
| Large      | 1024 tokens  |

These are initial experiments, not universally optimal sizes.

For code, don't just split every N tokens.

I'd use AST-aware or language-aware chunking:

- Function/method as the basic unit.
- Class as a larger contextual unit.
- Module/file summaries for broader context.
- Docstrings and comments included.
- Symbol names, file paths and language stored as metadata.

You can also test parent-child retrieval: retrieve a function, but provide its enclosing class or module to the downstream LLM.

For GraphRAG, preserve logical text-unit boundaries and entity descriptions independently.

## **Step 3: Measure retrieval quality**

I would use three primary metrics.

| Metric     | What it tells you                            |
| ---------- | -------------------------------------------- |
| Recall\@10 | Did the right result appear in the first 10? |
| MRR\@10    | How high was the first relevant result?      |
| nDCG\@10   | How well were all relevant results ranked?   |

For code search, MRR is particularly useful. Finding the right function at position 1 rather than position 10 can make a considerable difference.

For GraphRAG, separately measure:

- Relevant entity retrieval.
- Correct relationship retrieval.
- Relevant source-text retrieval.
- Community-summary retrieval.
- End-to-end answer quality and grounding.

This separation matters because GraphRAG involves more than vector similarity. Microsoft's implementation, for example, distinguishes local search using entities and text units from global search using community summaries.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://microsoft.github.io\&sz=32)

GraphRAG+2



## **Step 4: Measure the actual serving performance**

I would record these measurements for every candidate.

| Measurement           | Why it matters                      |
| --------------------- | ----------------------------------- |
| Model loading time    | Operational overhead                |
| Single-query latency  | Interactive search                  |
| Batch throughput      | Initial indexing                    |
| Concurrent throughput | Multiple applications               |
| CPU utilisation       | CPU bottlenecks                     |
| GPU utilisation       | Actual GPU benefit                  |
| VRAM consumption      | Competition with local LLM          |
| RAM consumption       | Overall system pressure             |
| Tokens/sec            | More meaningful than docs/sec alone |

Run tests at concurrency 1, 4 and 8, and vary batch sizes.

Measure both:

1. Bulk indexing, where throughput matters.
2. Interactive retrieval, where p95 latency matters.

Also test while another local LLM is running.

That last test is important with your 8GB GTX 1070. The fastest embedding configuration in isolation might not be the best configuration when your actual AI applications are running simultaneously.

# **4. Serving architecture: Ollama versus llama.cpp versus CPU**

Your existing note makes a good observation: Ollama is convenient, but its request handling can become a bottleneck under concurrent embedding loads.

The important thing is to establish whether that actually affects your workload.

I'd retain Ollama as the baseline and benchmark it against a dedicated llama.cpp server.

**Proposed serving architecture**

**Embedding consumers**

Code indexer · Text RAG · GraphRAG · Knowledge graph application

**Embedding API / routing layer**

Model selection · Batching · Queueing · Metrics

**GPU**

llama.cpp server

GGUF general embeddings

**CPU**

FastEmbed / ONNX

Specialist code embeddings

**Separate vector collections**

Text · Code · Entities · Community summaries

### **My preferred serving candidates**

**1. llama.cpp**

Best starting point for your GGUF embedding models.

It provides an OpenAI-compatible embeddings endpoint, and dedicated embedding support.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



For Qwen3, the model's documented usage includes last-token pooling.

For example, the basic server invocation is:

```
llama-server \
  -hf Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0 \
  --embedding \
  --pooling last
```

Your Docker build should retain the Pascal-compatible CUDA toolchain discussed in your note. In particular, keep the CUDA 12.9 constraint in mind.&#x20;

embedding-serving.md



**2. Ollama**

Keep your current setup and use it as the benchmark reference.

Test:

- Single requests.
- Array/batch requests.
- Concurrent clients.
- Indexing and query workloads running simultaneously.

Don't assume that replacing Ollama automatically yields a large gain. Your note correctly acknowledges that there is no direct Pascal-specific Ollama versus llama.cpp benchmark.

embedding-serving.md

**3. FastEmbed / ONNX**

This is where Papr Code gets interesting.

Its model repository provides an ONNX version compatible with FastEmbed. This gives you a possible CPU execution path without depending on CUDA or llama.cpp GGUF compatibility.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face+1



FastEmbed is primarily a library rather than a complete standalone server. You could wrap it in a small local HTTP service to offer a common interface to your consumers.

**4. TEI**

I would keep TEI as a CPU-serving alternative, not a GPU-serving candidate for your GTX 1070.

Your research note identifies the Pascal compute capability as below TEI's supported GPU floor.&#x20;

embedding-serving.md



# **5. GraphRAG: one additional consideration**

I think this deserves particular attention because you mentioned knowledge/ontology graphs.

A common mistake is to treat the graph as just another collection of text documents.

In reality, there are several distinct representations that benefit from different indexing strategies.

For example:

**Document / Source**

**Text units**

Original paragraphs, code and documentation

**Entities**

Names, aliases and descriptions

**Relationships and ontology**

Typed edges, properties, source references and provenance

**Community summaries**

Higher-level topics and connected concepts

For your embedding infrastructure, I'd initially keep separate vector collections for:

| Collection    | Embedded content                     |
| ------------- | ------------------------------------ |
| `documents`   | Original text units                  |
| `entities`    | Entity descriptions and aliases      |
| `communities` | Community summaries                  |
| `code`        | Functions, classes and code snippets |

I'd also retain relationship data in your graph database, rather than automatically embedding every edge.

For semantic edge retrieval, you can experiment with a generated textual representation such as:

`ServiceA --depends_on--> DatabaseB: description`

However, entity resolution and graph traversal should still use actual graph structures and typed relationships.

An important distinction: the embedding model helps retrieve semantically similar entities and descriptions. It does not, by itself, solve entity resolution, ontology construction or relationship extraction.

Microsoft GraphRAG's indexing configuration explicitly supports embedding text units, entity descriptions and community content.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



# **6. Don't overlook embedding dimensions**

This is an opportunity to optimise storage without necessarily changing the underlying model.

Qwen3 supports Matryoshka Representation Learning (MRL), meaning you can produce shorter embeddings from the model's representation.

I'd test:

**Qwen3 output dimension experiment**

Approximate raw float32 storage for one million vectors, excluding index and metadata overhead.

**256 dimensions**

1.02 GB

**512 dimensions**

2.05 GB

**768 dimensions**

3.07 GB

**1024 dimensions**

4.10 GB

Based on 4 bytes per dimension. Your actual database footprint will be higher.

I'd compare 512, 768 and 1024 dimensions for the same model.

Measure the retrieval quality change alongside index size and search latency.

You might find that 768 dimensions gives almost all the retrieval quality of 1024 at a lower storage cost.

Do not assume it does, though: measure it on your own test queries.

# **7. What I would actually do on your machine**

Here is the experiment sequence I'd follow.

**Benchmark checklist**

0/7 complete

**1. Establish the baseline**

Benchmark your existing Nomic/Ollama installation with fixed chunks and labelled queries.

**2. Compare general models**

Run Qwen3-Embedding-0.6B Q8 and EmbeddingGemma-300M Q8. Measure quality and throughput.

**3. Compare code models**

Run Qwen3 against Papr Code 0.6B ONNX int8. Optionally add Jina Code 0.5B GGUF.

**4. Compare serving engines**

Run the same GGUF model through Ollama and llama.cpp. Add CPU-only benchmarking.

**5. Optimise dimensions and chunking**

Test Qwen3 at 512, 768 and 1024 dimensions, then test chunk sizes and code-aware chunking.

**6. Test realistic concurrency**

Run code indexing and knowledge retrieval concurrently with your local LLM active.

**7. Select the architecture**

Choose the best quality/performance combination separately for code and text.

# **8. My expected end-state architecture**

Based on your hardware and intended consumers, this is where I'd initially aim:

| Component               | Initial selection                              |
| ----------------------- | ---------------------------------------------- |
| General embeddings      | Qwen3-Embedding-0.6B Q8                        |
| Code embeddings         | Papr Code 0.6B ONNX int8, subject to benchmark |
| Lightweight alternative | EmbeddingGemma-300M                            |
| GGUF serving            | llama.cpp                                      |
| CPU inference           | FastEmbed / ONNX                               |
| API contract            | OpenAI-compatible embeddings interface         |
| Code retrieval          | Hybrid vector + lexical search                 |
| Knowledge retrieval     | Dense + lexical search                         |
| Graph retrieval         | Entity/vector search + graph traversal         |
| Vector storage          | Separate collections per model/workload        |

I would not introduce a reranker immediately. First establish how good the initial retrieval is. Later, test a small reranker on the top 20–50 candidates if the retrieval results are relevant but poorly ordered.

Also, don't optimise purely around documents per second. Your actual experience will depend on the complete path from indexing through retrieval to the LLM.

# **9. The three experiments I'd prioritise**

If I were narrowing this down to the most informative initial experiments, I'd choose:

Experiment 1

**Is Qwen3 worth replacing Nomic?**

Compare Nomic and Qwen3 0.6B using the same text chunks and query set, measuring Recall\@10, latency and throughput.

Experiment 2

**Does a dedicated code model actually improve code search?**

Compare Qwen3 0.6B against Papr Code 0.6B. This is potentially the most interesting quality improvement for your codebase indexer.

Experiment 3

**Does moving from Ollama to llama.cpp make a meaningful difference?**

Use the exact same model and workload. Measure throughput at concurrency 1, 4 and 8, both with and without your local LLM running.

**My overall recommendation:** Start with a two-encoder architecture, not a single universal embedding model. Use Qwen3-Embedding-0.6B for text and knowledge retrieval, and evaluate Papr Code 0.6B for code retrieval. Use llama.cpp for the GGUF workload and CPU/ONNX for the specialist model. Keep Nomic as your control.

The key is to make the decisions using your own retrieval-quality and throughput measurements, not leaderboard scores alone.

A particularly useful next step would be to create a reproducible local benchmark harness for your i5-14400F / GTX 1070 setup, with a common test dataset and results recorded across models, dimensions, serving engines and concurrent workloads. That would turn this research note into an ongoing, repeatable way of evaluating future embedding models.