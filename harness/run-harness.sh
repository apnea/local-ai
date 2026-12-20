#!/usr/bin/env bash
# Generic quality-test harness: same coding task to (A) the local Strata container and
# (B) an OpenCode agent, both scored against pre-written tests in harness/tests/<task>/.
#
# Usage: harness/run-harness.sh <task> [options]
#   <task>               task name: harness/tasks/<task>.md + harness/tests/<task>/ must exist
#   --port N             local API port                      (default 8080)
#   --container NAME     local container                     (default: auto-detect strata-qwen4-mtp-*)
#   --label L            label for the results directory     (default: the container name)
#   --mode single|agent  agent contestant style:
#                          single = one pass, no code execution, no research (mirrors the
#                                   local model's condition; the default)
#                          agent  = full agentic loop, may run/fix its code
#   --model PROVIDER/MODEL  model for the OpenCode agent      (default: opencode's configured model)
#   --thinking on|off    local model thinking switch         (default off)
#   --out DIR            destination for results; REQUIRED — results belong to the
#                        ordering thread, e.g. --out threads/<thread>/runs (the
#                        instrument keeps no results of its own)
#
# Results: <out>/<UTC>-<task>-<label>/  (both answers, test output, VERDICT.md)
#          + a summary line appended to <out>/RESULTS.md
set -euo pipefail

TASK="${1:-}"
shift || true
PORT=8080
CONTAINER=""
LABEL=""
MODE="single"
MODEL_FLAG=()
THINKING="off"
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2;;
    --container) CONTAINER="$2"; shift 2;;
    --label) LABEL="$2"; shift 2;;
    --mode) MODE="$2"; shift 2;;
    --model) MODEL_FLAG=(--model "$2"); shift 2;;
    --thinking) THINKING="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    *) echo "unknown option: $1" >&2; exit 1;;
  esac
done
[ -n "$TASK" ] || { echo "usage: harness/run-harness.sh <task> --out threads/<thread>/runs [options]" >&2; exit 1; }
[ -n "${OUT:-}" ] || { echo "error: --out DIR is required (results belong to the ordering thread, e.g. --out threads/<thread>/runs)" >&2; exit 1; }
TASK_FILE="$HOME/src/local-ai/harness/tasks/${TASK}.md"
TESTS="$HOME/src/local-ai/harness/tests/${TASK}/tests.py"
[ -f "$TASK_FILE" ] || { echo "no task file: $TASK_FILE" >&2; exit 1; }
[ -f "$TESTS" ] || { echo "no tests: $TESTS" >&2; exit 1; }

if [ -z "$CONTAINER" ]; then
  CONTAINER=$(docker ps --format '{{.Names}}' | grep -E '^strata-qwen4-mtp-(on|off)$' | head -1)
fi
[ -n "$CONTAINER" ] || { echo "no running strata-qwen4-mtp-* container" >&2; exit 1; }
case "$CONTAINER" in
  *-mtp-on)  PRESET="docker-mtp-on"  ;;
  *-mtp-off) PRESET="docker-mtp-off" ;;
  *) PRESET="docker" ;;
esac
[ -n "$LABEL" ] || LABEL="$CONTAINER"

KEY=$(docker exec "$CONTAINER" strata launch --show-key --preset "$PRESET" 2>/dev/null | tail -1 | tr -d ' ')
[ -n "$KEY" ] || { echo "could not fetch API key" >&2; exit 1; }

MODEL=$(docker exec "$CONTAINER" /opt/strata/terminal/python/bin/python3 -c "
import json
print(json.load(open('/data/state/strata/launch/${PRESET}.json')).get('model_name') or '')
" 2>/dev/null)
[ -n "$MODEL" ] || MODEL="qwen4-35b-a3b"

RUNDIR="${OUT%/}/$(date -u +%Y%m%dT%H%M%SZ)-${TASK}-${LABEL}"
mkdir -p "$RUNDIR/local" "$RUNDIR/agent"
echo "results: $RUNDIR  (task=$TASK  port=$PORT  container=$CONTAINER  mode=$MODE  model=$MODEL)"

# ---- contestant A: the local container --------------------------------------
python3 - "$KEY" "$RUNDIR" "$TASK_FILE" "$PORT" "$THINKING" "$MODEL" <<'PY' || echo "LOCAL CONTESTANT FAILED" >&2
import json, sys, time, urllib.request, re, os
key, rundir, task_file, port, thinking, model = sys.argv[1:7]
task_text = open(task_file).read()
# harness metadata from the task file's HTML comment
meta = dict(re.findall(r'(\w+):\s*(\S+)', task_text.split('<!--')[1].split('-->')[0]))
prompt = task_text.split('-->')[1].strip()
max_tokens = int(meta.get('max_tokens', 1500))
expected = meta.get('expected_file', 'answer.py')

payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
           "max_tokens": max_tokens, "temperature": 0,
           "chat_template_kwargs": {"enable_thinking": thinking == "on"}}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
t0 = time.time()
resp = json.load(urllib.request.urlopen(req, timeout=1800))
t = resp["timings"]
text = resp["choices"][0]["message"].get("content", "")
print(f"local: decode={t.get('predicted_per_second',0):.1f} tok/s  "
      f"(prompt_n={t.get('prompt_n')}, predicted_n={t.get('predicted_n')})  wall={time.time()-t0:.1f}s")

blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
code = blocks[-1].strip() if blocks else text.strip()
out = os.path.join(rundir, "local", expected)
open(out, "w").write(code + "\n")
open(os.path.join(rundir, "local", "raw_answer.txt"), "w").write(text)
print(f"local answer written: {out} ({len(code)} chars)")
PY

# ---- contestant B: the OpenCode agent ---------------------------------------
AGENT_TARGET="$RUNDIR/agent"
PROMPT="$RUNDIR/agent/_prompt.txt"
python3 - "$TASK_FILE" "$PROMPT" "$AGENT_TARGET" "$MODE" <<'PY'
import sys, re, os
task_file, prompt_path, target, mode = sys.argv[1:5]
task_text = open(task_file).read()
meta = dict(re.findall(r'(\w+):\s*(\S+)', task_text.split('<!--')[1].split('-->')[0]))
prompt = task_text.split('-->')[1].strip()
expected = meta.get('expected_file', 'answer.py')
rules = [f"Write your final answer as the file {os.path.join(target, expected)} "
         f"(create the parent directory if needed; the file must be exactly the answer content)."]
if mode == "single":
    rules += ["Answer in ONE pass: do not run, test, execute or verify the code; do not search "
              "the web or read other files; do not iterate — your first complete answer is final."]
else:
    rules += ["You may run and test your code before finalizing it."]
open(prompt_path, "w").write(prompt + "\n\nRules:\n" + "\n".join(f"- {r}" for r in rules))
PY
echo "agent prompt: $PROMPT  (mode=$MODE)"
if timeout 900 opencode run --archived --auto ${MODEL_FLAG[@]+"${MODEL_FLAG[@]}"} "$(cat "$PROMPT")" > "$RUNDIR/agent/opencode-run.log" 2>&1; then
  EXPECTED_FILE=$(grep -oP '(?<=^expected_file: )\S+' "$TASK_FILE" || echo "answer.py")
  if [ ! -f "$AGENT_TARGET/$EXPECTED_FILE" ]; then
    echo "agent did not create the file; extracting from stdout" >&2
    python3 - "$RUNDIR/agent/opencode-run.log" "$AGENT_TARGET/$EXPECTED_FILE" <<'PY'
import sys, re
text = open(sys.argv[1]).read()
blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
code = blocks[-1].strip() if blocks else ""
open(sys.argv[2], "w").write(code + "\n")
PY
  fi
else
  echo "AGENT RUN FAILED (see $RUNDIR/agent/opencode-run.log)" >&2
fi

# ---- scoring -----------------------------------------------------------------
echo "--- scoring: local"
python3 "$TESTS" "$RUNDIR/local" | tee "$RUNDIR/tests-local.txt" || true
echo "--- scoring: agent"
if [ -f "$AGENT_TARGET/$(grep -oP '(?<=^expected_file: )\S+' "$TASK_FILE" | head -1)" ]; then
  python3 "$TESTS" "$AGENT_TARGET" | tee "$RUNDIR/tests-agent.txt" || true
else
  echo "no agent answer to score" | tee "$RUNDIR/tests-agent.txt"
fi

# ---- verdict -----------------------------------------------------------------
python3 - "$RUNDIR" "$TASK" "$CONTAINER" "$MODE" <<'PY'
import sys, os, glob
rundir, task, container, mode = sys.argv[1:5]
def score(which):
    p = os.path.join(rundir, f"tests-{which}.txt")
    if not os.path.exists(p):
        return None, 0, 0
    lines = [l for l in open(p).read().splitlines() if l.startswith("PASS") or l.startswith("FAIL")]
    passed = sum(1 for l in lines if l.startswith("PASS"))
    return (passed == len(lines) and len(lines) > 0), passed, len(lines)
lok, lp, lt = score("local")
aok, ap, at = score("agent")
verdict = (f"# Verdict: {task}\n\n"
           f"- date: {os.path.basename(rundir).split('-')[0]}  mode: {mode}  local container: {container}\n"
           f"- local (Strata):   {lp}/{lt} tests\n"
           f"- agent (OpenCode): {ap}/{at} tests\n\n"
           f"Winner: {'agent' if aok and not lok else 'local' if lok and not aok else 'tie' if lok == aok else 'incomplete'}\n\n"
           "See tests-local.txt / tests-agent.txt for per-test detail.\n")
open(os.path.join(rundir, "VERDICT.md"), "w").write(verdict)
print(verdict)
with open(os.path.join(os.path.dirname(rundir), "RESULTS.md"), "a") as f:
    f.write(f"| {os.path.basename(rundir)} | {task} | {container} | {mode} | local {lp}/{lt} | agent {ap}/{at} |\n")
PY
echo "done: $RUNDIR"
