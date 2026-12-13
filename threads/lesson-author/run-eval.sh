#!/usr/bin/env bash
# lesson-author eval runner (single-shot): assembles the Author prompt (verbatim
# author prompt + inlined run-env files + task overlay) and sends it to a local
# OpenAI-compatible API at temperature 0.
#
# Usage: threads/lesson-author/run-eval.sh --label L2 [--backend strata|ollama|llamacpp]
#                                          [--port P] [--container NAME] [--api-model TAG]
#                                          [--url URL] [--thinking on|off] [--max-tokens N]
#
# Backends:
#   strata    (default) Strata container: key + model auto-detected, port 8080
#   ollama    ollama's OpenAI-compatible API, port 11434; requires --api-model
#   llamacpp  llama.cpp server, port 8082; --api-model optional (used as model name only)
#
# Output: runs/<UTC>-<label>/{prompt.txt, SETUP.md, timings.json, raw_answer.txt,
#         design.md, tests.txt}  — conformance check runs automatically if it passes.
set -euo pipefail

DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
BACKEND="strata"
PORT=""
CONTAINER=""
API_MODEL=""
URL=""
LABEL=""
THINKING="off"
MAX_TOKENS=4096
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --container) CONTAINER="$2"; shift 2;;
    --api-model) API_MODEL="$2"; shift 2;;
    --url) URL="$2"; shift 2;;
    --label) LABEL="$2"; shift 2;;
    --thinking) THINKING="$2"; shift 2;;
    --max-tokens) MAX_TOKENS="$2"; shift 2;;
    *) echo "unknown option: $1" >&2; exit 1;;
  esac
done
[ -n "$LABEL" ] || { echo "usage: run-eval.sh --label L2 [--backend strata|ollama|llamacpp] ..." >&2; exit 1; }

KEY=""
case "$BACKEND" in
  strata)
    [ -n "$PORT" ] || PORT=8080
    if [ -z "$CONTAINER" ]; then
      CONTAINER=$(docker ps --format '{{.Names}}' | grep -E '^strata-qwen4-mtp-(on|off)$' | head -1)
    fi
    [ -n "$CONTAINER" ] || { echo "no running strata container" >&2; exit 1; }
    case "$CONTAINER" in
      *-mtp-on)  PRESET="docker-mtp-on"  ;;
      *-mtp-off) PRESET="docker-mtp-off" ;;
      *) PRESET="docker" ;;
    esac
    KEY=$(docker exec "$CONTAINER" strata launch --show-key --preset "$PRESET" 2>/dev/null | tail -1 | tr -d ' ')
    [ -n "$KEY" ] || { echo "could not fetch API key" >&2; exit 1; }
    MODEL=$(docker exec "$CONTAINER" /opt/strata/terminal/python/bin/python3 -c "
import json
print(json.load(open('/data/state/strata/launch/${PRESET}.json')).get('model_name') or '')
" 2>/dev/null)
    [ -n "$MODEL" ] || MODEL="unknown"
    [ -n "$URL" ] || URL="http://127.0.0.1:${PORT}"
    ;;
  ollama)
    [ -n "$API_MODEL" ] || { echo "ollama backend requires --api-model (e.g. qwen3.5:9b-32k)" >&2; exit 1; }
    [ -n "$PORT" ] || PORT=11434
    MODEL="$API_MODEL"
    [ -n "$URL" ] || URL="http://127.0.0.1:${PORT}"
    ;;
  llamacpp)
    [ -n "$PORT" ] || PORT=8082
    MODEL="${API_MODEL:-bielik-11b-v3.2}"
    [ -n "$URL" ] || URL="http://127.0.0.1:${PORT}"
    ;;
  *) echo "unknown backend: $BACKEND" >&2; exit 1;;
esac

DATECODE=$(date -u +%y%m%d)
RUNDIR="$DIR/runs/$(date -u +%Y%m%dT%H%M%SZ)-${LABEL}"

# ---- assemble the prompt ------------------------------------------------------
PROMPT_FILE="$RUNDIR.prompt.tmp"
{
  # author prompt, frontmatter stripped
  sed '1{/^---$/!q};1,/^---$/d' "$DIR/author-prompt.md"
  echo
  echo "---"
  echo
  # overlay: send only from the "## Run-time context" marker onward (preamble is
  # documentation for this repo, not for candidates)
  sed -n '/^## Run-time context/,$p' "$DIR/task-overlay.md" | sed "s/{{DATECODE}}/$DATECODE/g"
  echo
  for f in lesson-spec.md lesson-defaults.json lesson-spec-shapes/default-6-phase.md \
           lesson-spec-shapes/task-cycle.md reference/cv2020-descriptors.csv; do
    echo "### FILE: $f"
    echo
    cat "$DIR/run-env/$f"
    echo
  done
  for f in "$DIR"/run-env/knowledge_base/*.md; do
    case "$(basename "$f")" in README.md) continue;; esac
    echo "### FILE: knowledge_base/$(basename "$f")"
    echo
    cat "$f"
    echo
  done
} > "$PROMPT_FILE"

mkdir -p "$RUNDIR"
mv "$PROMPT_FILE" "$RUNDIR/prompt.txt"
# provenance: machine-written setup record for this run
cat > "$RUNDIR/SETUP.md" <<EOF
# Setup: $LABEL

- date: $(date -u +%Y-%m-%dT%H:%M:%SZ)
- backend: $BACKEND$( [ -n "$CONTAINER" ] && printf ' (container %s, preset %s)' "$CONTAINER" "$PRESET" )$( [ "$BACKEND" != "strata" ] && printf ', url %s' "$URL" )
- model: $MODEL
- mode: single-shot (author-prompt.md + inlined run-env + task-overlay.md)
- temperature: 0, thinking: $THINKING, max_tokens: $MAX_TOKENS
- sourcing: knowledge_base fixtures only, no web (task-overlay.md)
- thinking: off (mechanism: $([ "$BACKEND" = "ollama" ] && echo "ollama think:false" || echo "engine chat_template_kwargs"))
- variables: topic and class size per task-overlay.md; date code $DATECODE
- prompt: $(wc -c < "$RUNDIR/prompt.txt") bytes
EOF
echo "run: $RUNDIR  (backend=$BACKEND  model=$MODEL  port=$PORT  thinking=$THINKING)"
echo "prompt: $(wc -c < "$RUNDIR/prompt.txt") bytes"

# ---- single shot to the local API ---------------------------------------------
python3 - "$KEY" "$RUNDIR" "$URL" "$THINKING" "$MODEL" "$MAX_TOKENS" "$BACKEND" <<'PY'
import json, sys, time, urllib.request, re, os
key, rundir, url, thinking, model, max_tokens, backend = sys.argv[1:8]
prompt = open(os.path.join(rundir, "prompt.txt")).read()
headers = {"Content-Type": "application/json"}
if backend == "ollama":
    # native endpoint: explicit think:false (Qwen3.5/Gemma think by default, and
    # their reasoning never reaches `content` on the OpenAI endpoint)
    payload = {"model": model, "stream": False, "think": False,
               "messages": [{"role": "user", "content": prompt}],
               "options": {"num_predict": int(max_tokens), "temperature": 0}}
    endpoint = f"{url}/api/chat"
else:
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": int(max_tokens), "temperature": 0}
    if backend == "strata":
        payload["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    endpoint = f"{url}/v1/chat/completions"
req = urllib.request.Request(endpoint, data=json.dumps(payload).encode(), headers=headers)
t0 = time.time()
resp = json.load(urllib.request.urlopen(req, timeout=1800))
wall = time.time() - t0
if backend == "ollama":
    text = resp.get("message", {}).get("content", "")
    pe, ev = resp.get("prompt_eval_count", 0), resp.get("eval_count", 0)
    pd, ed = resp.get("prompt_eval_duration", 0), resp.get("eval_duration", 0)
    t = {"prompt_n": pe, "predicted_n": ev,
         "prompt_ms": pd / 1e6, "predicted_ms": ed / 1e6,
         "prompt_per_second": (pe / (pd / 1e9)) if pd else 0,
         "predicted_per_second": (ev / (ed / 1e9)) if ed else 0}
    u = {"prompt_tokens": pe, "completion_tokens": ev, "total_tokens": pe + ev}
    src = "ollama native /api/chat (think:false)"
else:
    t = resp.get("timings", {})
    u = resp.get("usage", {})
    text = resp["choices"][0]["message"].get("content", "")
    src = "engine timings" if t else "usage only (derived speed)"
pred_n = t.get("predicted_n") or u.get("completion_tokens") or 0
if not text.strip():
    print("ERROR: empty content — reasoning-only output (thinking not disabled for this "
          "backend?) or the model produced nothing within max_tokens; nothing to evaluate",
          file=sys.stderr)
    sys.exit(3)
if len(text.strip()) < 1000:
    print(f"WARNING: suspiciously short content ({len(text.strip())} chars) — possible "
          f"truncation or format collapse; conformance results will reflect it")
json.dump({"timings": t, "usage": u, "wall_s": round(wall, 1),
           "derived_decode_tok_s": round(pred_n / wall, 1) if wall and pred_n else None,
           "stats_source": src},
          open(os.path.join(rundir, "timings.json"), "w"), indent=2)
draft, acc = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
dr = f"MTP accepted: {acc}/{draft}" + (f" ({100*acc/draft:.0f}%)" if draft else "") + "  " if t and draft else ""
dec = t.get("predicted_per_second") or (pred_n / wall if wall and pred_n else 0)
print(f"input: {t.get('prompt_n') or u.get('prompt_tokens', '?')} tok"
      + (f" (cache {t.get('cache_n', 0)}, prefill {t.get('prompt_per_second', 0):.0f} tok/s)" if t else "")
      + f"  output: {pred_n} tok @ {dec:.1f} tok/s  {dr}wall={wall:.1f}s")
open(os.path.join(rundir, "raw_answer.txt"), "w").write(text)
# the design should be bare markdown; strip one wrapping fence if the model added one
m = re.search(r"^```(?:markdown)?\s*\n(.*?)\n```\s*$", text.strip(), re.S)
design = m.group(1) if m else text.strip()
open(os.path.join(rundir, "design.md"), "w").write(design + "\n")
print(f"design.md: {len(design)} chars")
PY

# append the per-run token stats to SETUP.md
python3 - "$RUNDIR" <<'PY'
import json, sys, os
rundir = sys.argv[1]
d = json.load(open(os.path.join(rundir, "timings.json")))
t, u = d.get("timings", {}), d.get("usage", {})
reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
draft, acc = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
pct = f" ({100*acc/draft:.0f}%)" if draft else ""
src = d.get("stats_source", "")
if t:
    lines = ["", "## Token stats", "",
        f"- input: {t.get('prompt_n')} tokens (prefix-cache hits: {t.get('cache_n', 0)}), "
        f"prefill {t.get('prompt_per_second', 0):.0f} tok/s over {t.get('prompt_ms', 0):.0f} ms",
        f"- output: {t.get('predicted_n')} tokens @ {t.get('predicted_per_second', 0):.1f} tok/s "
        f"over {t.get('predicted_ms', 0):.0f} ms",
        f"- MTP draft: {acc}/{draft} accepted{pct}",
        f"- usage: prompt {u.get('prompt_tokens')}, completion {u.get('completion_tokens')}, "
        f"total {u.get('total_tokens')}, reasoning_tokens {reasoning}"]
else:
    lines = ["", "## Token stats", "",
        f"- engine timings not provided ({src})",
        f"- input: {u.get('prompt_tokens', '?')} tokens, output: {u.get('completion_tokens', '?')} tokens",
        f"- wall (incl. prefill): {d.get('wall_s')} s, "
        f"derived decode: {d.get('derived_decode_tok_s')} tok/s (upper bound on decode speed)",
        f"- reasoning_tokens {reasoning}"]
open(os.path.join(rundir, "SETUP.md"), "a").write("\n".join(lines) + "\n")
PY

# mechanical conformance check (spec hard rules) -> tests.txt
if [ -f "$DIR/check-design.py" ]; then
  echo "--- conformance checks"
  python3 "$DIR/check-design.py" "$RUNDIR/design.md" --datecode "$DATECODE" | tee "$RUNDIR/tests.txt" || true
fi

# provenance: record the placement the model actually ran with (ollama only)
if [ "$BACKEND" = "ollama" ]; then
  placement=$(docker exec ollama ollama ps 2>/dev/null | grep -F "$MODEL" || true)
  if [ -n "$placement" ]; then
    printf -- "- placement at finish: %s\n" "$(echo "$placement" | tr -s ' ' | cut -d' ' -f4-)" >> "$RUNDIR/SETUP.md"
  fi
fi

echo "scoring: speed + conformance are automatic; quality = eyeball vs gold + blind judge (see README.md)"
