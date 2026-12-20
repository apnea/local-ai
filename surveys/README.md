# Surveys

Cross-thread research notes; each row is a curated note under this directory.
Verbatim feedback from external model reviews is quarantined in `feedback/`, named
after its parent survey, and linked from the parent's row.

Statuses: **current** (findings still actionable) and **superseded** (link forward to
the replacement). Update a survey's status in the same commit that changes the survey.

| survey | date | status | question | feeds |
|---|---|---|---|---|
| `embedding-serving.md` | 2026-12-09 (rev. 12-20) | current | serve embeddings locally without starving the LLM GPU (ollama alternatives, local benchmarks pending; re-examined in light of both feedback notes, §5) | prospective: local-embedding sweet-spot thread — feedback: [gemini](feedback/embedding-serving-gemini.md), [openai](feedback/embedding-serving-openai.md) |
| `english-news-summarization.md` | 2026-12-13 | current | RSS → graph-RAG → multi-article summarization stack on this box | prospective: news-summarization thread (grilling flow first) |
| `model-candidates.md` | 2026-12-09 | current | which local models fit this box, by family and quant (numbers extrapolated, not measured) | lesson-author shortlist |
| `strata-capabilities-deep-dive.md` | 2026-12-13 | current | overlooked engine capabilities and unsurveyed model families for this box | lesson-author quick-wins on the current stack |
