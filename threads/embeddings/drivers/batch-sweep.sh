#!/bin/bash
# Ticket 08 (issue #10) chunk-sweep scoring — one run per claimed label.
# Idempotent: a label whose results.json already exists is skipped.
# Text arms ride the unchanged parent code corpus; the code arm rides the
# unchanged parent text corpus (golden needs both workloads' pools).
set -u
cd /home/pete/src/local-ai/threads/embeddings

# label | variant corpus | other corpus | candidate
SPECS=(
  "E5|text-256.jsonl|code.jsonl|E0"
  "E6|text-512.jsonl|code.jsonl|E0"
  "E7|text-1024.jsonl|code.jsonl|E0"
  "E8|text-256.jsonl|code.jsonl|E2"
  "E9|text-512.jsonl|code.jsonl|E2"
  "E10|text-1024.jsonl|code.jsonl|E2"
  "E11|text.jsonl|code-noheader.jsonl|E3"
  "E12|text.jsonl|code-noheader.jsonl|E4"
)

for spec in "${SPECS[@]}"; do
  IFS='|' read -r label variant other cand <<<"$spec"
  existing=$(ls -d runs/*-"$label" 2>/dev/null | head -1)
  if [ -n "$existing" ] && [ -f "$existing/results.json" ]; then
    echo "[skip] $label (results.json exists in $existing)"
    continue
  fi
  dir="runs/$(date -u +%Y%m%dT%H%M%SZ)-$label"
  mkdir -p "$dir"
  vram_before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  echo "=== $label start $start (VRAM ${vram_before} MiB) -> $dir"
  python3 measure-embeddings.py score \
    --corpus "corpora/$variant" \
    --corpus "corpora/$other" \
    --golden golden/golden-v1.json \
    --embedder ollama --candidate "$cand" \
    --dump "$dir/vectors.jsonl" \
    --out "$dir/results.json" \
    > "$dir/run-stdout.log" 2> "$dir/stderr.log"
  rc=$?
  end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  vram_after=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ $rc -ne 0 ] || [ ! -f "$dir/results.json" ]; then
    echo "!!! $label FAILED rc=$rc — see $dir/stderr.log"
    tail -5 "$dir/stderr.log"
    exit 1
  fi
  echo "=== $label done $end (VRAM ${vram_before}->${vram_after} MiB)"
done
echo "ALL TICKET-08 RUNS DONE"
