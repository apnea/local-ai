#!/bin/bash
# Ticket 07 (issue #9) timing runs — one `time` invocation per candidate
# (E0-E4): bulk c=16,32 x 3 runs each + latency c=1,4,8. Idempotent per
# candidate. Placement discipline: stop all ollama models before each
# candidate (placement is load-time-only), verify 100% GPU after the run.
set -u
cd /home/pete/src/local-ai/threads/embeddings
OLLAMA="docker exec ollama ollama"
declare -A TAGS=(
  [E0]=nomic-embed-text:latest
  [E1]=qwen3-embedding:0.6b
  [E2]=qwen3-embedding:0.6b
  [E3]=embeddinggemma:300m
  [E4]=snowflake-arctic-embed2:568m
)

for cand in E0 E1 E2 E3 E4; do
  tag=${TAGS[$cand]}
  existing=$(ls -d runs/*-"$cand"-time 2>/dev/null | head -1)
  if [ -n "$existing" ] && [ -f "$existing/timing.json" ]; then
    echo "[skip] $cand (timing.json exists in $existing)"
    continue
  fi
  # Stop every loaded model so this candidate's placement is decided from a
  # free GPU (operations.md serving gotchas), then verify nothing is left.
  for m in $($OLLAMA list 2>/dev/null | tail -n +2 | awk '{print $1}'); do
    $OLLAMA stop "$m" 2>/dev/null || true
  done
  sleep 2
  leftover=$($OLLAMA ps 2>/dev/null | tail -n +2)
  if [ -n "$leftover" ]; then
    echo "!!! $cand: models still loaded after stop-all — aborting: $leftover"
    exit 1
  fi
  vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  dir="runs/$(date -u +%Y%m%dT%H%M%SZ)-$cand-time"
  mkdir -p "$dir"
  echo "=== $cand ($tag) start $(date -u +%FT%TZ) VRAM ${vram} MiB -> $dir"
  python3 measure-embeddings.py time \
    --embedder ollama --candidate "$cand" \
    --corpus corpora/text.jsonl \
    --bulk-texts 1000 --bulk-request-texts 32 \
    --bulk-concurrency 16 32 --bulk-runs 3 \
    --latency-concurrency 1 4 8 --latency-samples 48 \
    --out-dir "$dir" > "$dir/run-stdout.log" 2> "$dir/stderr.log"
  rc=$?
  placement=$($OLLAMA ps 2>/dev/null | grep -F "$tag" || true)
  echo "=== $cand rc=$rc placement: ${placement:-<unloaded>}"
  if [ $rc -ne 0 ] || [ ! -f "$dir/timing.json" ]; then
    echo "!!! $cand FAILED — see $dir/stderr.log"
    tail -5 "$dir/stderr.log"
    exit 1
  fi
  case "$placement" in
    *"100% GPU"*) ;;
    *)
      echo "!!! $cand placement is not 100% GPU — timing unfair, stopping"
      exit 1
      ;;
  esac
  $OLLAMA stop "$tag" 2>/dev/null || true
done
echo "ALL TIMING RUNS DONE"
