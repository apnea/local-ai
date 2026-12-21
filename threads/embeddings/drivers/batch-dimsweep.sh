#!/bin/bash
# Ticket 09 (issue #11) dimension sweep — one native E2 pass over the parent
# corpora (E13, dumped), then from-dump re-scores at 768/512 (E15/E16).
# The native pass is the only model-loading run; every dimension arm
# re-scores recorded vectors (operator decision 2). Idempotent per label.
set -u
cd /home/pete/src/local-ai/threads/embeddings
OLLAMA="docker exec ollama ollama"

run_native() {
  local existing
  existing=$(ls -d runs/*-E13 2>/dev/null | head -1)
  if [ -n "$existing" ] && [ -f "$existing/results.json" ]; then
    echo "[skip] E13 (results.json exists in $existing)"
    return 0
  fi
  for m in $($OLLAMA list 2>/dev/null | tail -n +2 | awk '{print $1}'); do
    $OLLAMA stop "$m" 2>/dev/null || true
  done
  sleep 2
  local leftover placement vram dir rc
  leftover=$($OLLAMA ps 2>/dev/null | tail -n +2)
  if [ -n "$leftover" ]; then
    echo "!!! E13: models still loaded after stop-all — aborting: $leftover"
    return 1
  fi
  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  dir="runs/$(date -u +%Y%m%dT%H%M%SZ)-E13"
  mkdir -p "$dir"
  echo "=== E13 start $(date -u +%FT%TZ) VRAM ${vram} MiB -> $dir"
  python3 measure-embeddings.py score \
    --corpus corpora/text.jsonl \
    --corpus corpora/code.jsonl \
    --golden golden/golden-v1.json \
    --embedder ollama --candidate E2 \
    --dump "$dir/vectors.jsonl" \
    --out "$dir/results.json" \
    > "$dir/run-stdout.log" 2> "$dir/stderr.log"
  rc=$?
  placement=$($OLLAMA ps 2>/dev/null | grep -F "qwen3-embedding" || true)
  echo "=== E13 rc=$rc placement: ${placement:-<unloaded>}"
  if [ $rc -ne 0 ] || [ ! -f "$dir/results.json" ]; then
    echo "!!! E13 FAILED — see $dir/stderr.log"
    tail -5 "$dir/stderr.log"
    return 1
  fi
  case "$placement" in
    *"100% GPU"*) ;;
    *) echo "!!! E13 placement not 100% GPU — stopping"; return 1 ;;
  esac
  $OLLAMA stop qwen3-embedding:0.6b 2>/dev/null || true
}

run_rescore() {
  local label=$1 dims=$2 dump
  local existing
  existing=$(ls -d runs/*-"$label" 2>/dev/null | head -1)
  if [ -n "$existing" ] && [ -f "$existing/results.json" ]; then
    echo "[skip] $label"
    return 0
  fi
  dump=$(ls runs/*-E13/vectors.jsonl 2>/dev/null | head -1)
  local dir="runs/$(date -u +%Y%m%dT%H%M%SZ)-$label"
  mkdir -p "$dir"
  echo "=== $label (@${dims} from E13 dump) -> $dir"
  python3 measure-embeddings.py score \
    --corpus corpora/text.jsonl \
    --corpus corpora/code.jsonl \
    --golden golden/golden-v1.json \
    --from-dump "$dump" --truncate-dims "$dims" \
    --out "$dir/results.json" \
    > "$dir/run-stdout.log" 2> "$dir/stderr.log"
  if [ $? -ne 0 ] || [ ! -f "$dir/results.json" ]; then
    echo "!!! $label FAILED — see $dir/stderr.log"
    tail -5 "$dir/stderr.log"
    return 1
  fi
}

run_native || exit 1
run_rescore E15 768 || exit 1
run_rescore E16 512 || exit 1
echo "ALL TICKET-09 RUNS DONE"
