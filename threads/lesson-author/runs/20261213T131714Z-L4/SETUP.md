# Setup: L4

- date: 2026-12-13T13:17:14Z
- backend: ollama, url http://127.0.0.1:11434
- model: qwen3.5:9b-16k
- mode: single-shot (author-prompt.md + inlined run-env + task-overlay.md)
- temperature: 0, thinking: off, max_tokens: 4096
- sourcing: knowledge_base fixtures only, no web (task-overlay.md)
- thinking: off (mechanism: ollama think:false)
- variables: topic and class size per task-overlay.md; date code 261213
- prompt: 43721 bytes

## Token stats

- input: 10184 tokens (prefix-cache hits: 0), prefill 82324 tok/s over 124 ms
- output: 1604 tokens @ 24.5 tok/s over 65554 ms
- MTP draft: 0/0 accepted
- usage: prompt 10184, completion 1604, total 11788, reasoning_tokens None
