# embeddings thread

Sweet-spot local embedding model / chunking / vector dimension for the codebase
indexer and GraphRAG-style consumers on this box. Canonical record and entry
point: `experiment-log.md`. Spec: GitHub issue #2. Closed 2026-12-21 —
plain-language summary: `SUMMARY.md`; Pareto tables: `report.md`.

- `measure-embeddings.py` — the measure script (`corpus` / `score` / `time` /
  `report` subcommands). Runs that load models are gated: GO-gate tickets only.
- `fixtures/` — bundled fixture corpus + fixture golden set for the `score` seam,
  plus recorded-shape ollama `/v1/embeddings` responses (`ollama/`) for the
  embedder client tests (deterministic, no ollama / VRAM / network).
- `golden/` — the ratified golden set (`golden-v1.json`, 30 items;
  `ratified: true` as of 2026-12-20, ticket 05 — agent-drafted, agent-audited,
  operator-adjudicated; held-out subset locked). Review copy:
  `golden/review-sheet.md`, rendered by `make-review-sheet.py`.
- `corpora/` — frozen real corpora (`corpus-jsonl/1`) harvested read-only from
  the plugin stores by the `corpus` subcommand (ticket 02); provenance in the
  first line of each file, exact invocations in the experiment log.
- `tests/` — tests for the CLI seams and the embedder seam (the ollama client
  is exercised in-process with an injected transport):
  `python3 -m unittest discover -s threads/embeddings/tests`
- `runs/` — raw run dumps, one directory per run (`<UTC>-<label>/` + `SETUP.md`).
