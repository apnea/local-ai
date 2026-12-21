#!/usr/bin/env python3
"""Emit SETUP.md for each ticket-08 sweep run dir from its results.json and
the driver log. Arm-specific notes are appended from the SPECS table here."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

THREAD = Path("/home/pete/src/local-ai/threads/embeddings")
DRIVER_LOG = Path("/tmp/opencode/t08-driver.log").read_text().splitlines()
# The batch overlapped the time/report/from-dump builds; every run's score
# path is behaviorally identical from f32b0ef (dump feature) through
# 6a32b7c. Python reads the script at process start, so per-run commits
# differ; the honest line names the range.
SCRIPT_LINE = ("measure-embeddings.py @ f32b0ef (score path identical "
               "through 6a32b7c — the batch overlapped the time/report/"
               "from-dump builds; live-score behavior unchanged)")

# label -> (variant corpus, other corpus, candidate, note lines)
SPECS = {
    "E5": ("text-256.jsonl", "code.jsonl", "E0",
           ["- note: E0 arm of the text window sweep (256-word windows)."]),
    "E6": ("text-512.jsonl", "code.jsonl", "E0",
           ["- note: E0 arm of the text window sweep (512-word windows)."]),
    "E7": ("text-1024.jsonl", "code.jsonl", "E0",
           ["- note: text-1024 is the boundary arm, not a chunk-size arm:",
            "  no unit exceeds 946 words, so it splits nothing and scores",
            "  parent-like — do not read it as chunk-size evidence (log)."]),
    "E8": ("text-256.jsonl", "code.jsonl", "E2",
           ["- note: E2 arm of the text window sweep (256-word windows)."]),
    "E9": ("text-512.jsonl", "code.jsonl", "E2",
           ["- note: E2 arm of the text window sweep (512-word windows);",
            "  its native-width dump supplies ticket 09's code-workload",
            "  vectors too (code.jsonl embedded alongside)."]),
    "E10": ("text-1024.jsonl", "code.jsonl", "E2",
            ["- note: text-1024 boundary arm — parent-like (see E7)."]),
    "E11": ("text.jsonl", "code-noheader.jsonl", "E3",
            ["- note: code header-strip arm on E3; the headers-included",
             "  side is E3's bake-off record on code.jsonl (no new run)."]),
    "E12": ("text.jsonl", "code-noheader.jsonl", "E4",
            ["- note: code header-strip arm on E4; the headers-included",
             "  side is E4's bake-off record on code.jsonl (no new run)."]),
}


def parse_driver_log():
    events = {}
    for line in DRIVER_LOG:
        if not line.startswith("==="):
            continue
        parts = line.split()
        label = parts[1]
        ev = events.setdefault(label, {})
        if " start " in line:
            ev["start"] = parts[3]
            ev["vram_before"] = line.split("(VRAM ")[1].split(" MiB")[0]
        elif " done " in line:
            ev["end"] = parts[3]
            ev["vram"] = line.split("(VRAM ")[1].split(" MiB")[0]
    return events


def parse_ts(text):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=timezone.utc
    )


def corpus_meta(path):
    first = json.loads(Path(path).read_text(encoding="utf-8").splitlines()[0])
    sha = Path(path).read_bytes()
    import hashlib
    return first["counts"]["units"], hashlib.sha256(sha).hexdigest()[:12]


def dump_stats(path):
    import hashlib
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    provenance = json.loads(lines[0])
    rows = [json.loads(l) for l in lines[1:] if l.strip()]
    corpus_rows = sum(1 for r in rows if r["role"] == "corpus")
    query_rows = sum(1 for r in rows if r["role"] == "query")
    dims = provenance["embedder"]["dims"]
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
    return corpus_rows, query_rows, dims, sha


def main():
    events = parse_driver_log()
    for label, (variant, other, cand, notes) in sorted(SPECS.items()):
        dirs = sorted(THREAD.glob(f"runs/*-{label}"))
        if not dirs:
            print(f"[missing] {label}", file=sys.stderr)
            continue
        run_dir = dirs[-1]
        record = json.loads((run_dir / "results.json").read_text())
        ev = events[label]
        start, end = parse_ts(ev["start"]), parse_ts(ev["end"])
        wall = int((end - start).total_seconds())
        v_units, v_sha = corpus_meta(THREAD / "corpora" / variant)
        o_units, o_sha = corpus_meta(THREAD / "corpora" / other)
        c_rows, q_rows, dims, d_sha = dump_stats(run_dir / "vectors.jsonl")
        golden_sha = record["golden"]["sha256"][:12]
        config = json.dumps(record["embedder"]["params"])
        text = f"""# SETUP — {label}: {cand} × `{variant}`

- run: {ev["start"]} → {ev["end"]} UTC (wall {wall}s, model load included)
- command: `measure-embeddings.py score --corpus corpora/{variant} --corpus corpora/{other} --golden golden/golden-v1.json --embedder ollama --candidate {cand} --dump vectors.jsonl`
- script: {SCRIPT_LINE}; ollama 0.40.19 (docker)
- config: {config}
- VRAM (nvidia-smi, before→after; prior embedder may still be resident — unload lag between runs): {ev["vram_before"]}→{ev["vram"].split("->")[-1]} MiB
- transport: /v1/embeddings, sub-batches of 256 texts (EMBED_BATCH_TEXTS), one query batch (30 texts, prefixed iff E2); timeout 600s per request
- corpus: {variant} {v_units} units (sha256 {v_sha}) + {other} {o_units} units (sha256 {o_sha}); golden ratified golden-v1.json (sha256 {golden_sha})
- context caveat: sweep arms bound units at ≤1024 words (≈1.3–1.9k BPE tokens), under 2k-ctx on all five candidates; the caveat still applies to parent-chunk records (bake-off tickets 06/07; code units keep their headers)
- dump: `vectors.jsonl` (schema vectors/1) — {c_rows} corpus rows + {q_rows} query rows, native {dims}-dim, sha256 {d_sha}; persisted per operator decision 2026-12-21 so ticket 09 re-scores with no re-embedding
"""
        text += "\n".join(notes) + "\n"
        text += "- record: results.json (schema results/1); scoring deterministic\n"
        (run_dir / "SETUP.md").write_text(text, encoding="utf-8")
        print(f"[setup] {run_dir.name}")


if __name__ == "__main__":
    main()
