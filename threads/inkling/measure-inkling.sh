#!/usr/bin/env bash
# Fast-profile measurement for the Strata stack test (Inkling-2-Mini SQ-10, GTX 1070).
# Uses the engine's own timings from the OpenAI-compatible API, not wall-clock.
# Always dumps the raw request/response as plain text to its runs/ dir: runs/<UTC>-<label>/.
# Usage: inkling/measure-inkling.sh [label]     e.g. inkling/measure-inkling.sh R1
set -euo pipefail

LABEL="${1:-run}"
KEY=$(docker exec strata strata launch --show-key --preset docker 2>/dev/null | tail -1 | tr -d ' ')
[ -n "$KEY" ] || { echo "could not fetch API key" >&2; exit 1; }

CFG=$(docker exec strata sh -c 'env | grep -E "^(FAMILY|MODEL|CONTEXT|KV|DRAFTING|STRATA_SET|TUNE|RETUNE)=" | sort' 2>/dev/null | tr '\n' ' ')
RUNDIR="$HOME/src/local-ai/threads/inkling/runs/$(date -u +%Y%m%dT%H%M%SZ)-${LABEL}"
mkdir -p "$RUNDIR"

python3 - "$KEY" "$RUNDIR" "$LABEL" "$CFG" <<'PY'
import json, sys, time, urllib.request
from datetime import datetime, timezone

key, rundir, label, cfg = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
URL = "http://127.0.0.1:8080/v1/chat/completions"
t0 = time.time()
started = datetime.now(timezone.utc).isoformat(timespec='seconds')
print(f"run start: {started}  label={label}  config: {cfg}")

def ask(name, messages, max_tokens):
    payload = {"model": "inkling", "messages": messages,
               "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    tc = time.time()
    resp = json.load(urllib.request.urlopen(req, timeout=600))
    wall = time.time() - tc
    t = resp["timings"]
    text = resp["choices"][0]["message"].get("content", "")
    reasoning = resp["choices"][0]["message"].get("reasoning_content", "")
    d = t.get("draft_n", 0); a = t.get("draft_n_accepted", 0)
    draft = f" draft={a}/{d}" if d else ""
    print(f"{name}: decode={t.get('predicted_per_second', 0):.1f} tok/s  "
          f"prefill={t.get('prompt_per_second', 0):.1f} tok/s  "
          f"(prompt_n={t.get('prompt_n')}, predicted_n={t.get('predicted_n')}){draft}  wall={wall:.1f}s")

    prompt_text = "\n".join(m["content"] for m in messages if m["role"] == "user")
    with open(f"{rundir}/{name}.txt", "w") as f:
        f.write(f"run: {label}\nstarted: {started}\nconfig: {cfg}\n")
        f.write(f"temperature: 0  max_tokens: {max_tokens}\n")
        f.write("=" * 60 + "\nPROMPT\n" + "=" * 60 + "\n" + prompt_text + "\n")
        if reasoning:
            f.write("=" * 60 + "\nREASONING\n" + "=" * 60 + "\n" + reasoning + "\n")
        f.write("=" * 60 + "\nRESPONSE\n" + "=" * 60 + "\n" + text + "\n")
        f.write("=" * 60 + "\nTIMINGS\n" + "=" * 60 + "\n" + json.dumps(t, indent=1) + "\n")
    return t

ask("warmup", [{"role": "user", "content": "hi"}], 5)  # discarded, not dumped

nonce = f"{time.time_ns():x}"
CASES = [
    ("chat_decode",  [{"role": "user", "content": "Explain briefly what a hash map is and when lookups degrade."}], 200),
    ("code_decode",  [{"role": "user", "content": "Write a Python function that reverses a singly linked list. Include the Node class and a short example."}], 200),
    ("prefill_1k",   [{"role": "user", "content": f"List the action items from these notes (batch {nonce}).\n\n" + ("The quarterly report shows steady growth across all regions and the team plans to expand hiring in the next fiscal year. " * 40)}], 16),
]

for name, msgs, mt in CASES:
    ask(name, msgs, mt)

print(f"run total: {time.time() - t0:.1f}s  (finished {datetime.now(timezone.utc).isoformat(timespec='seconds')})")
print(f"dumps: {rundir}")
PY
