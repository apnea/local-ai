# embeddings thread

Sweet-spot local embedding model / chunking / vector dimension for the codebase
indexer and GraphRAG-style consumers on this box. Canonical record and entry
point: `experiment-log.md`. Spec: GitHub issue #2.

- `measure-embeddings.py` — the measure script (`corpus` / `score` / `time` /
  `report` subcommands). Runs that load models are gated: GO-gate tickets only.
- `fixtures/` — bundled fixture corpus + fixture golden set for the `score` seam
  (stub embedder; deterministic, no ollama / VRAM / network).
- `golden/` — the real golden set (`golden-v1.json`, 30 items). Currently
  agent-drafted (`ratified: false`); operator ratification is ticket 05.
- `corpora/` — frozen real corpora (`corpus-jsonl/1`) harvested read-only from
  the plugin stores by the `corpus` subcommand (ticket 02); provenance in the
  first line of each file, exact invocations in the experiment log.
- `tests/` — external CLI-seam tests: `python3 -m unittest discover -s threads/embeddings/tests`
- `runs/` — raw run dumps, one directory per run (`<UTC>-<label>/` + `SETUP.md`).
