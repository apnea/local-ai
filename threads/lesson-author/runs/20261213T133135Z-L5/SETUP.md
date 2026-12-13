# Setup: L5

- date: 2026-12-13T13:31:35Z
- backend: llamacpp, url http://127.0.0.1:8082
- model: bielik-11b-v3.2
- mode: single-shot (author-prompt.md + inlined run-env + task-overlay.md)
- temperature: 0, thinking: off, max_tokens: 4096
- sourcing: knowledge_base fixtures only, no web (task-overlay.md)
- thinking: off (mechanism: engine chat_template_kwargs)
- variables: topic and class size per task-overlay.md; date code 261213
- prompt: 43721 bytes
