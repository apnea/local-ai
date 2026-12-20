# Ops gotchas — GPU and model serving on this box

One line each; longer stories live in the thread experiment logs they came from.

**Promotion rule**: when finishing work on a thread, any experiment-log caveat that
generalizes beyond its thread gets a one-line entry here with a back-pointer to the
thread — in the same commit as the log entry.

- **One engine at a time.** Every Strata container pins VRAM while running; stop it before any ollama/llama.cpp GPU work and restart after (`batch-screens.sh` does this; ~4 min to healthy).
- **Placement is decided at model-load time** from then-free VRAM, never re-negotiated mid-run. A lived-in desktop holds ~2 GB VRAM, a clean boot ~0.45 GB. Stop **all** ollama models first — nomic-embed auto-reloads whenever a session app requests embeddings — and verify with `ollama ps` (expect `100% GPU`). Cost of getting it wrong: Qwen3.5-9B decoded 9.3 tok/s at 63% placement vs 24.5 at 100%.
- **Strata settle**: after `(healthy)`, wait a minute before large prompts — an early 10k-token request failed with HTTP 400 during expert-cache warmup.
- **Strata stop lag**: after `docker compose stop`, VRAM can stay resident a while; don't start the next GPU job until `nvidia-smi` shows the baseline.
- **SELinux**: new bind mounts into containers need the relabel suffix (`:z`, or `:ro,z` for read-only) — plain `:ro` gives the container Permission denied on host files.
- **llama.cpp server defaults to 0 GPU layers** — always pass `-ngl`. On an 8 GB card, `-ngl 99` OOMs the KV allocation for dense 11B+ at 16k ctx; use a partial `-ngl` plus `-ctk q8_0 -ctv q8_0 --flash-attn on` to shrink the KV cache.
- **ollama thinking models** (Qwen3.5 and similar): reasoning never reaches `content` on the OpenAI-compatible endpoint, and the `/no_think` soft switch is not honored — use the native `/api/chat` with `"think": false`.
- **ollama prefill timings are untrustworthy for Qwen3.5-9B** (reported 82k tok/s prefill — physically impossible on this card); its decode counts are engine-count-based and fine.
- **Drafter fit is engine-version-fragile.** The engine's VRAM fit check silently drops draft layers on this 8 GB card — MTP needs `STRATA_MTP_KEEP=1` (~2.9 GiB needed vs ~2.7 free), dflash2 needs `STRATA_INK_DRAFTER=dflash2` forced past the veto; after any engine update, verify via `draft layer loaded` in the engine log (threads/qwen, threads/inkling).
- **Drafting speedups are temperature-0 numbers.** Speculative-draft acceptance — and therefore the tok/s gain — shrinks at chat temperatures; quoted wins assume temp 0 (threads/inkling).
