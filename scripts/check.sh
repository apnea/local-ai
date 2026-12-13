#!/usr/bin/env bash
# Syntax-check every shell script and python file in the repo.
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
if [ "$fail" -eq 0 ]; then
  echo "check: all shell + python files pass"
else
  exit 1
fi
