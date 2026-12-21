#!/usr/bin/env bash
# Syntax-check every shell script and python file in the repo, and verify that
# cross-file .md references in living docs (path:line pointers, md links) resolve.
# Wired as the pre-commit hook (.git/hooks/pre-commit). Run manually anytime:
#   scripts/check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
fail=0
while IFS= read -r f; do
  if ! bash -n "$f" 2>/tmp/opencode/bashn.err; then
    echo "FAIL bash -n: $f"; cat /tmp/opencode/bashn.err; fail=1
  fi
done < <(find . -path ./.git -prune -o -path ./models -prune -o -name '*.sh' -print | sort)
while IFS= read -r f; do
  if ! python3 -m py_compile "$f" 2>/tmp/opencode/pyc.err; then
    echo "FAIL py_compile: $f"; cat /tmp/opencode/pyc.err; fail=1
  fi
done < <(find . -path ./.git -prune -o -path ./models -prune -o -name '*.py' -print | sort)
# Doc-reference check: in living docs, every backticked or linked `<path>.md` or
# `<path>.md:N(-M)` reference that looks repo-relative (contains /) must resolve:
# the file exists (root-relative or relative to the referencing file), and any
# line numbers are within range. threads/ is skipped (historical prose keeps old
# names by design), as are placeholder refs like threads/<thread>/....
if ! python3 - <<'PY'
import os, re, sys

root = "."
skip_dirs = {".git", ".opencode", "models", "deploy", "threads"}
targets = []
for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = [d for d in dirnames if d not in skip_dirs]
    for fn in filenames:
        if fn.endswith(".md"):
            targets.append(os.path.join(dirpath, fn))

ref_re = re.compile(r"`([^`\n]*\.md(?::\d+(?:-\d+)?)?)`|\]\(([^)\n]*\.md)\)")
fail = False
for f in targets:
    text = open(f, encoding="utf-8").read()
    refs = [a or b for a, b in ref_re.findall(text)]
    for ref in sorted(set(refs)):
        if ref.startswith(("http://", "https://", "www.")) or "<" in ref or "/" not in ref:
            continue
        path, _, lines = ref.partition(":")
        for cand in (os.path.join(root, path), os.path.join(os.path.dirname(f), path)):
            if os.path.isfile(cand):
                break
        else:
            print(f"FAIL ref: {f}: {ref} (file not found)"); fail = True; continue
        if lines:
            n_lines = sum(1 for _ in open(cand, encoding="utf-8"))
            parts = [int(x) for x in lines.split("-")]
            if any(p < 1 or p > n_lines for p in parts):
                print(f"FAIL ref: {f}: {ref} (out of range, file has {n_lines} lines)")
                fail = True
sys.exit(1 if fail else 0)
PY
then
  fail=1
fi
if [ "$fail" -eq 0 ]; then
  echo "check: shell + python syntax pass, doc references resolve"
else
  exit 1
fi

# Lint: ruff (E/F/W, max 100 cols, config in ruff.toml). Dev dependency at
# ~/.local/bin/ruff; a missing binary fails here loudly so it gets installed.
ruff check .

# Thread test suites: run a thread's suite when any of its files are staged
# (external CLI tests, ~30s per thread; skipped for docs-only commits).
for suite_dir in threads/*/tests; do
  [ -d "$suite_dir" ] || continue
  thread=$(dirname "$suite_dir")
  if git diff --cached --name-only -- "$thread" | grep -q .; then
    echo "check: staged changes under $thread — running its test suite"
    python3 -m unittest discover -s "$suite_dir" >/tmp/opencode/unittest.log 2>&1 || {
      echo "FAIL tests: $thread (tail in /tmp/opencode/unittest.log)"; tail -5 /tmp/opencode/unittest.log; fail=1
    }
  fi
done

if [ "$fail" -eq 0 ]; then
  echo "check: tests pass (where triggered)"
else
  exit 1
fi
