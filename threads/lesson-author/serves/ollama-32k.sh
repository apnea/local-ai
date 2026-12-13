#!/usr/bin/env bash
# ollama-ctx.sh <base-tag> <new-tag> [ctx]: derive an ollama model with a set context.
# ollama defaults to num_ctx=4096 — the eval prompt is ~10k tokens, so an
# unpatched tag would silently truncate the Author prompt.
# Context size matters for GPU placement: at 32768 the KV+compute footprint
# tipped ollama into CPU-heavy splits on this 8GB card (desktop holds ~2GB);
# 16384 fits the 10k prompt + 4k output with room. Verify with ollama show.
set -euo pipefail
BASE="${1:?usage: ollama-ctx.sh <base-tag> <new-tag> [ctx]}"
NEW="${2:?usage: ollama-ctx.sh <base-tag> <new-tag> [ctx]}"
CTX="${3:-16384}"
MF_HOST="$(mktemp)"
printf 'FROM %s\nPARAMETER num_ctx %s\n' "$BASE" "$CTX" > "$MF_HOST"
docker cp "$MF_HOST" "ollama:/tmp/modelfile-$NEW"
docker exec ollama ollama create "$NEW" -f "/tmp/modelfile-$NEW"
docker exec ollama rm -f "/tmp/modelfile-$NEW" 2>/dev/null || true
rm -f "$MF_HOST"
echo "created $NEW (num_ctx $CTX):"
docker exec ollama ollama show "$NEW" 2>/dev/null | grep -iE '^    num_ctx' | head -2 || true
