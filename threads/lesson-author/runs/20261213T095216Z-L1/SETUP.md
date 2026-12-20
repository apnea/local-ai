# Setup: L1

- date: 2026-12-13T09:52:16Z
- container: strata-qwen4-mtp-on (preset docker-mtp-on, port 8080)
- model: qwen4-35b-a3b-ud-q4_k_xl
- mode: single-shot (author-prompt.md v6 + inlined run-env + task-overlay.md)
- temperature: 0, thinking: off, max_tokens: 4096
- sourcing: knowledge_base fixtures only, no web (task-overlay.md)
- variables: per task-overlay.md (topic Urban Cycling; date code 261213; class size 1 —
  note: overrides lesson-defaults.json's 3, now the documented eval condition)
- prompt: 44035 bytes (~10.2k tokens)
- result: 34.0 tok/s decode, 2216 output tokens, wall 65.2s; prefix cache was warm
  (prompt pre-filled by a debug call), so wall/prompt_n are not representative
- backstory: first attempt 09:49 failed HTTP 400 during engine warmup; retried clean

Full context: ../../experiment-log.md
