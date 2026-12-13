# Setup: L6

- date: 2026-12-13T13:24:12Z
- backend: ollama, url http://127.0.0.1:11434
- model: gemma4:12b-16k
- mode: single-shot (author-prompt.md + inlined run-env + task-overlay.md)
- temperature: 0, thinking: off, max_tokens: 4096
- sourcing: knowledge_base fixtures only, no web (task-overlay.md)
- thinking: off (mechanism: ollama think:false)
- variables: topic and class size per task-overlay.md; date code 261213
- prompt: 43721 bytes

## Token stats

- input: 10359 tokens (prefix-cache hits: 0), prefill 209 tok/s over 49611 ms
- output: 1223 tokens @ 15.9 tok/s over 76822 ms
- MTP draft: 0/0 accepted
- usage: prompt 10359, completion 1223, total 11582, reasoning_tokens None
