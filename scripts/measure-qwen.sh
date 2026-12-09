#!/usr/bin/env bash
# Doc-methodology measurement for Qwen4-35B-A3B (Phase B), following the
# "Six small GPUs with Qwen 4 35B-A3B" test sheet exactly:
#   - Reading: ONE prompt of 10,000 tokens, read with an EMPTY cache; engine's own timing.
#   - Writing: FOUR answers of 500 tokens each — two prose, two code — mean of the four;
#     each a fresh conversation, one request at a time.
#   - Context window 32,768. Thinking off, temperature 0. Warmup request discarded.
# Raw request/response dumped to notes/runs/<UTC>-<label>/.
#
# Usage: scripts/measure-qwen.sh <label> [port] [container]
#        e.g. scripts/measure-qwen.sh Q0 8081 strata-qwen4-mtp-off
# Defaults: port 8080, container auto-detected among strata-qwen4-mtp-*.
# The preset name is derived from the container name: strata-qwen4-mtp-off -> docker-mtp-off.
set -euo pipefail

LABEL="${1:-run}"
PORT="${2:-8080}"
CONTAINER="${3:-}"
if [ -z "$CONTAINER" ]; then
  CONTAINER=$(docker ps --format '{{.Names}}' | grep -E '^strata-qwen4-mtp-(on|off)$' | head -1)
fi
[ -n "$CONTAINER" ] || { echo "no running strata-qwen4-mtp-* container found" >&2; exit 1; }
case "$CONTAINER" in
  *-mtp-on)  PRESET="docker-mtp-on"  ;;
  *-mtp-off) PRESET="docker-mtp-off" ;;
  *) echo "cannot derive preset from container name '$CONTAINER'" >&2; exit 1 ;;
esac

KEY=$(docker exec "$CONTAINER" strata launch --show-key --preset "$PRESET" 2>/dev/null | tail -1 | tr -d ' ')
[ -n "$KEY" ] || { echo "could not fetch API key from $CONTAINER (preset $PRESET)" >&2; exit 1; }

CPY=/opt/strata/terminal/python/bin/python3
MODEL_CFG=$(docker exec "$CONTAINER" "$CPY" -c "
import json
c = json.load(open('/data/state/strata/launch/${PRESET}.json'))
print(c.get('model_name') or '')
print(' '.join(str(a) for a in (c.get('args') or [])))
print('drafting=%s mtp=%s' % (c.get('drafting'), c.get('mtp')))
" 2>/dev/null)
MODEL=$(echo "$MODEL_CFG" | sed -n 1p)
ENGINE_ARGS=$(echo "$MODEL_CFG" | sed -n 2p)
DRAFT_LINE=$(echo "$MODEL_CFG" | sed -n 3p)
[ -n "$MODEL" ] || MODEL="qwen4-35b-a3b"

RUNDIR="$HOME/src/local-ai/notes/runs/$(date -u +%Y%m%dT%H%M%SZ)-${LABEL}"
mkdir -p "$RUNDIR"

python3 - "$KEY" "$RUNDIR" "$LABEL" "$MODEL" "$PORT" "$ENGINE_ARGS" "$DRAFT_LINE" <<'PY'
import json, sys, time, urllib.request
from datetime import datetime, timezone

key, rundir, label, model, port, engine_args, draft_line = sys.argv[1:8]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
t0 = time.time()
started = datetime.now(timezone.utc).isoformat(timespec='seconds')
print(f"run start: {started}  label={label}  model={model}  port={port}")
print(f"drafting: {draft_line}")
print(f"engine args: {engine_args}")

def ask(name, messages, max_tokens, dump=True):
    payload = {"model": model, "messages": messages,
               "max_tokens": max_tokens, "temperature": 0,
               "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    tc = time.time()
    resp = json.load(urllib.request.urlopen(req, timeout=1800))
    wall = time.time() - tc
    t = resp["timings"]
    text = resp["choices"][0]["message"].get("content", "")
    reasoning = resp["choices"][0]["message"].get("reasoning_content", "")
    d = t.get("draft_n", 0); a = t.get("draft_n_accepted", 0)
    draft = f" draft={a}/{d}" if d else ""
    print(f"{name}: decode={t.get('predicted_per_second', 0):.1f} tok/s  "
          f"prefill={t.get('prompt_per_second', 0):.1f} tok/s  "
          f"(prompt_n={t.get('prompt_n')}, predicted_n={t.get('predicted_n')}, "
          f"cache_n={t.get('cache_n')}){draft}  wall={wall:.1f}s")

    if dump:
        prompt_text = "\n".join(m["content"] for m in messages if m["role"] == "user")
        with open(f"{rundir}/{name}.txt", "w") as f:
            f.write(f"run: {label}\nstarted: {started}\ncontainer engine args: {engine_args}\n")
            f.write(f"drafting: {draft_line}\n")
            f.write(f"temperature: 0  max_tokens: {max_tokens}  thinking: off\n")
            f.write("=" * 60 + "\nPROMPT\n" + "=" * 60 + "\n" + prompt_text[:2000] +
                    ("\n...[truncated dump]" if len(prompt_text) > 2000 else "") + "\n")
            if reasoning:
                f.write("=" * 60 + "\nREASONING\n" + "=" * 60 + "\n" + reasoning + "\n")
            f.write("=" * 60 + "\nRESPONSE\n" + "=" * 60 + "\n" + text + "\n")
            f.write("=" * 60 + "\nTIMINGS\n" + "=" * 60 + "\n" + json.dumps(t, indent=1) + "\n")
    return t

# warmup (discarded, tiny)
ask("warmup", [{"role": "user", "content": "hi"}], 5, dump=False)

nonce = f"{time.time_ns():x}"

# --- Reading: one 10,000-token prompt, empty cache (fresh conversation, unique nonce
# so the conversation cache cannot make the prefill number meaningless) ---
body = "\n".join(
    f"record{i:06d}: alpha beta gamma delta epsilon zeta eta theta."
    for i in range(1, 526))  # ~10k tokens: 19 tok/record measured at Q0 (prompt_n reports the real count)
ask("prefill_10k", [{"role": "user",
     "content": f"[read {nonce}] Summarize the structure of these records.\n\n{body}"}], 16)

# --- Writing: four answers of 500 tokens each; two prose, two code; fresh conversations ---
WRITES = [
    ("write_prose_1", "Explain how a hash table handles collisions, with one small example. "
                      f"Write the explanation in full. ({nonce})"),
    ("write_prose_2", "Explain the difference between latency and bandwidth to a new sysadmin, "
                      f"with one analogy and one concrete number. ({nonce})"),
    ("write_code_1",  "Write a Python function that reverses a singly linked list. Include the "
                      f"Node class and a short example. ({nonce})"),
    ("write_code_2",  "Write a Python function that parses an ISO date string and returns the "
                      f"weekday, with input validation and a short example. ({nonce})"),
]
decodes = []
for name, prompt in WRITES:
    t = ask(name, [{"role": "user", "content": prompt}], 500)
    decodes.append(t.get("predicted_per_second", 0.0))

mean = sum(decodes) / len(decodes)
print(f"WRITE MEAN: {mean:.1f} tok/s  (individual: "
      + ", ".join(f"{d:.1f}" for d in decodes) + ")")
print(f"run total: {time.time() - t0:.1f}s  (finished "
      f"{datetime.now(timezone.utc).isoformat(timespec='seconds')})")
print(f"dumps: {rundir}")
PY
