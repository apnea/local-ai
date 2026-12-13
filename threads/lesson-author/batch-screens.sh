#!/usr/bin/env bash
# Unattended quick-screen batch for the lesson-author thread (labels per tuning.md):
#   L4 Qwen3.5-9B (ollama) · L6 Gemma 4 12B (ollama) · L5 Bielik-11B-v3.2 (llama.cpp)
# Frees the GPU by stopping the Strata incumbent, restores it at the end.
# Continues past step failures; summary at the end. Not for Strata-based runs.
set -uo pipefail
T="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
COMPOSE="$HOME/src/local-ai/docker-compose.yml"
FAILED=()
step() { echo; echo "=== $1"; }

step "preflight (downloads present, no strata-based runs here)"
docker exec ollama ollama list 2>/dev/null | grep -q 'qwen3.5:9b'    || FAILED+=("preflight: qwen3.5:9b missing from ollama")
docker exec ollama ollama list 2>/dev/null | grep -q 'gemma4:12b'   || FAILED+=("preflight: gemma4:12b missing from ollama")
[ -f "$HOME/src/local-ai/models/bielik-11b-v3.2/Bielik-11B-v3.2-Instruct.Q4_K_M.gguf" ] \
  || FAILED+=("preflight: bielik Q4_K_M gguf missing under models/bielik-11b-v3.2/")
if [ ${#FAILED[@]} -gt 0 ]; then
  printf 'aborting, preflight failed: %s\n' "${FAILED[*]}" >&2
  exit 1
fi
echo "preflight ok"

step "stop Strata incumbent (frees the GPU)"
docker compose -f "$COMPOSE" stop strata-qwen4-mtp-on || FAILED+=("stop-strata")

step "L4: Qwen3.5-9B via ollama"
"$T/serves/ollama-32k.sh" qwen3.5:9b qwen3.5:9b-16k || FAILED+=("mk-qwen32k")
"$T/run-eval.sh" --backend ollama --api-model qwen3.5:9b-16k --label L4 || FAILED+=("L4-run")
docker exec ollama ollama stop qwen3.5:9b-16k 2>/dev/null || true

step "L6: Gemma 4 12B via ollama"
"$T/serves/ollama-32k.sh" gemma4:12b gemma4:12b-16k || FAILED+=("mk-gemma32k")
"$T/run-eval.sh" --backend ollama --api-model gemma4:12b-16k --label L6 || FAILED+=("L6-run")
docker exec ollama ollama stop gemma4:12b-16k 2>/dev/null || true

step "L5: Bielik-11B-v3.2 via llama.cpp server"
if "$T/serves/llamacpp-bielik.sh" up; then
  "$T/run-eval.sh" --backend llamacpp --label L5 || FAILED+=("L5-run")
  "$T/serves/llamacpp-bielik.sh" down || true
else
  FAILED+=("bielik-serve (see serves/llamacpp-bielik.sh header for the local-build fallback)")
fi

step "restart Strata incumbent"
docker compose -f "$COMPOSE" start strata-qwen4-mtp-on || FAILED+=("start-strata")
echo "(takes ~220-240s to become healthy)"

step "summary"
for lbl in L4 L5 L6; do
  for d in "$T"/runs/*-"$lbl"; do
    [ -d "$d" ] || continue
    pass=$(grep -c '^PASS' "$d/tests.txt" 2>/dev/null || echo "?")
    fail=$(grep -c '^FAIL' "$d/tests.txt" 2>/dev/null || echo "?")
    echo "$(basename "$d"): conformance $pass PASS / $fail FAIL"
  done
done
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "all steps ok"
else
  printf 'FAILED steps: %s\n' "${FAILED[*]}"
fi
