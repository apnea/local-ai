#!/usr/bin/env bash
# lesson-author eval runner (single-shot): assembles the Author prompt (verbatim
# author prompt + inlined run-env files + task overlay) and sends it to the local
# Strata container's OpenAI-compatible API at temperature 0.
#
# Usage: lesson-author/run-eval.sh --label L1 [--port 8080] [--container NAME]
#                                   [--thinking on|off] [--max-tokens N]
#
# Output: runs/<UTC>-<label>/{prompt.txt, raw_answer.txt, design.md}
#         + a timings line on stdout. Scoring is manual for now (see README.md).
set -euo pipefail

DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
PORT=8080
CONTAINER=""
LABEL=""
THINKING="off"
MAX_TOKENS=4096
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2;;
    --container) CONTAINER="$2"; shift 2;;
    --label) LABEL="$2"; shift 2;;
    --thinking) THINKING="$2"; shift 2;;
    --max-tokens) MAX_TOKENS="$2"; shift 2;;
    *) echo "unknown option: $1" >&2; exit 1;;
  esac
done
[ -n "$LABEL" ] || { echo "usage: run-eval.sh --label L1 [--port P] [--container C]" >&2; exit 1; }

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
- container: $CONTAINER (preset $PRESET, port $PORT)
- model: $MODEL
- mode: single-shot (author-prompt.md v-see-file + inlined run-env + task-overlay.md)
- temperature: 0, thinking: $THINKING, max_tokens: $MAX_TOKENS
- sourcing: knowledge_base fixtures only, no web (task-overlay.md)
- variables: topic and class size per task-overlay.md; date code $DATECODE
- prompt: $(wc -c < "$RUNDIR/prompt.txt") bytes
EOF
echo "run: $RUNDIR  (container=$CONTAINER  model=$MODEL  port=$PORT  thinking=$THINKING)"
echo "prompt: $(wc -c < "$RUNDIR/prompt.txt") bytes"

# ---- single shot to the local API ---------------------------------------------
python3 - "$KEY" "$RUNDIR" "$PORT" "$THINKING" "$MODEL" "$MAX_TOKENS" <<'PY'
import json, sys, time, urllib.request, re, os
key, rundir, port, thinking, model, max_tokens = sys.argv[1:7]
prompt = open(os.path.join(rundir, "prompt.txt")).read()
payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
           "max_tokens": int(max_tokens), "temperature": 0,
           "chat_template_kwargs": {"enable_thinking": thinking == "on"}}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
t0 = time.time()
resp = json.load(urllib.request.urlopen(req, timeout=1800))
t = resp.get("timings", {})
u = resp.get("usage", {})
json.dump({"timings": t, "usage": u},
          open(os.path.join(rundir, "timings.json"), "w"), indent=2)
text = resp["choices"][0]["message"].get("content", "")
draft = t.get("draft_n", 0)
acc = t.get("draft_n_accepted", 0)
print(f"input: {t.get('prompt_n')} tok (cache {t.get('cache_n', 0)}, "
      f"prefill {t.get('prompt_per_second', 0):.0f} tok/s / {t.get('prompt_ms', 0):.0f} ms)  "
      f"output: {t.get('predicted_n')} tok @ {t.get('predicted_per_second', 0):.1f} tok/s / "
      f"{t.get('predicted_ms', 0):.0f} ms  "
      f"MTP accepted: {acc}/{draft}" + (f" ({100*acc/draft:.0f}%)" if draft else "") + "  "
      f"wall={time.time()-t0:.1f}s")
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
lines = ["", "## Token stats", "",
    f"- input: {t.get('prompt_n')} tokens (prefix-cache hits: {t.get('cache_n', 0)}), "
    f"prefill {t.get('prompt_per_second', 0):.0f} tok/s over {t.get('prompt_ms', 0):.0f} ms",
    f"- output: {t.get('predicted_n')} tokens @ {t.get('predicted_per_second', 0):.1f} tok/s "
    f"over {t.get('predicted_ms', 0):.0f} ms",
    f"- MTP draft: {acc}/{draft} accepted{pct}",
    f"- usage: prompt {u.get('prompt_tokens')}, completion {u.get('completion_tokens')}, "
    f"total {u.get('total_tokens')}, reasoning_tokens {reasoning}"]
open(os.path.join(rundir, "SETUP.md"), "a").write("\n".join(lines) + "\n")
PY

echo "scoring: manual for now — eyeball design.md against fixtures/lesson-spec.md and gold/ (see README.md)"
