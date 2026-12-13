# Setup: L2

- date: 2026-12-13T11:27:41Z
- container: strata-qwen4-mtp-on (preset docker-mtp-on, port 8080)
- model: qwen4-35b-a3b-ud-q4_k_xl
- mode: single-shot (author-prompt.md v-see-file + inlined run-env + task-overlay.md)
- temperature: 0, thinking: off, max_tokens: 4096
- sourcing: knowledge_base fixtures only, no web (task-overlay.md)
- variables: topic and class size per task-overlay.md (Coffee Culture, class size 1 —
  overrides lesson-defaults.json's 3, the documented eval condition); date code 261213
- prompt: 43721 bytes (~10.2k tokens)
- result: 29.2 tok/s decode, 2689 output tokens, wall 136.0s; cold cache — prompt_n
  (10196) reflects the real prefill this time
