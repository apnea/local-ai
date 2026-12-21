# Operations — storage, containers, serving gotchas

One durable home for operational knowledge on this box. **Promotion rule**: when
finishing work on a thread, any experiment-log caveat that generalizes beyond its
thread gets a one-line entry under **Serving gotchas** below, with a back-pointer to
the thread — in the same commit as the log entry.

## Storage

Containers are disposable process wrappers — they contain **no model data**. Model
storage lives on disk and survives any container stop/recreate/delete.

| model | location | size |
|---|---|---|
| Qwen4-35B originals (GGUF shards + MTP sidecar) | host `~/src/local-ai/models/qwen4-35b-a3b/`, bind-mounted to containers as `/models` | 34G + 1.9G |
| Qwen4-35B Strata-prepared (trunk view, expert profile, MTP runtime, pack) | volume `/data/Strata-data/models/qwen4-35b-a3b/` + `packs/qwen4-35b-a3b-ud-q4_k_xl/` | ~26G |
| Inkling-2-Mini SQ-10 (pack, vision reader, DFlash2 drafter) | volume `/data/Strata-data/models/inkling-2-mini/` | 11G |
| nomic-embed-text | ollama container's own storage | 274M |
| Strata state (presets, API key, tuning, conversation caches) | volume `/data/state` | ~5.4G |

The retired Inkling serving container's files are intact in the volume; a third
compose service can bring it back (tracked as a lesson-author open item).

Consequences:

- stop / recreate / delete a container → nothing lost; reload from disk takes ~4 min.
- delete the volume `local-ai_strata-data` → Inkling gone (re-downloads via compose);
  Qwen's prepared view gone (rebuildable from `models/`); presets and tuning gone.
- delete `~/src/local-ai/models/` → Qwen originals gone (re-downloadable from HF);
  Inkling unaffected.
- nothing model-sized lives inside any image; all storage is on `/home`.

## Containers

`deploy/strata-serving.yml` defines the current serving containers; start/stop
sequences, health checks and smoke tests for a given stack live in the adopting
thread's experiment log (currently `threads/qwen/experiment-log.md`). Run compose
with `-f deploy/<stack>.yml` from the repo root. Generic mechanics that apply to any
stack here:

- The ollama CLI is container-only: there is no host install — use `docker exec ollama ollama <cmd>` (list/ps/stop/show).
- A container explicitly stopped stays stopped across host reboots
  (`unless-stopped` policy); VRAM discipline while running is the first serving
  gotcha below.
- Never run plain `docker compose up -d` (no service name): it starts **all**
  services in the file, and Strata services are mutually exclusive.
- After editing a service's `environment:`, `docker compose -f deploy/<stack>.yml up -d <service>`
  recreates that container (~4 min until healthy).
- A stale "already running" error after an unclean shutdown is cleared with:
  `docker run --rm -v local-ai_strata-data:/data ghcr.io/niko1221/strata:latest-cuda12 \
  strata launch --stop --preset <preset-name>`.

## Serving gotchas

One line each; longer stories live in the thread experiment logs they came from.

- **One engine at a time.** Every Strata container pins VRAM while running; stop it before any ollama/llama.cpp GPU work and restart after (`batch-screens.sh` does this; ~4 min to healthy).
- **ollama tokenizer resets on big cold embed batches.** A single `/v1/embeddings` request tokenizing ~1.8k texts dies ~2m50s in (connection reset, HTTP 400) when the model runner is cold; the same batch succeeds warm. Batch client-side (~256 texts/request) and cold-model runs just work. (threads/embeddings, ticket 06, 2026-12-20.)
- **ollama embed throughput is engine-bound, not concurrency-bound.** In-flight requests beyond ~16 only deepen the queue: bulk texts/s flat c16→c32 (<1% median delta), latency grows linearly with queue depth (p50 ×4 at c4, ×7.5 at c8), no tail collapse. Size client concurrency for latency, not throughput. (threads/embeddings, ticket 07, 2026-12-21.)
- **Embed-model context window sets VRAM reservation.** qwen3-embedding's 8192-ctx runner holds ~4.5 GB VRAM vs ~3.2–3.5 GB for 2048-ctx embedders on the same 8 GB card — mind co-residency when planning parallel ollama loads. (threads/embeddings, ticket 07, 2026-12-21.)
- **Placement is decided at model-load time** from then-free VRAM, never re-negotiated mid-run. A lived-in desktop holds ~2 GB VRAM, a clean boot ~0.45 GB. Stop **all** ollama models first — nomic-embed auto-reloads whenever a session app requests embeddings — and verify with `ollama ps` (expect `100% GPU`). Cost of getting it wrong: Qwen3.5-9B decoded 9.3 tok/s at 63% placement vs 24.5 at 100%.
- **Strata settle**: after `(healthy)`, wait a minute before large prompts — an early 10k-token request failed with HTTP 400 during expert-cache warmup.
- **Strata stop lag**: after `docker compose stop`, VRAM can stay resident a while; don't start the next GPU job until `nvidia-smi` shows the baseline.
- **SELinux**: new bind mounts into containers need the relabel suffix (`:z`, or `:ro,z` for read-only) — plain `:ro` gives the container Permission denied on host files.
- **llama.cpp server defaults to 0 GPU layers** — always pass `-ngl`. On an 8 GB card, `-ngl 99` OOMs the KV allocation for dense 11B+ at 16k ctx; use a partial `-ngl` plus `-ctk q8_0 -ctv q8_0 --flash-attn on` to shrink the KV cache.
- **ollama thinking models** (Qwen3.5 and similar): reasoning never reaches `content` on the OpenAI-compatible endpoint, and the `/no_think` soft switch is not honored — use the native `/api/chat` with `"think": false`.
- **ollama prefill timings are untrustworthy for Qwen3.5-9B** (reported 82k tok/s prefill — physically impossible on this card); its decode counts are engine-count-based and fine.
- **Drafter fit is engine-version-fragile.** The engine's VRAM fit check silently drops draft layers on this 8 GB card — MTP needs `STRATA_MTP_KEEP=1` (~2.9 GiB needed vs ~2.7 free), dflash2 needs `STRATA_INK_DRAFTER=dflash2` forced past the veto; after any engine update, verify via `draft layer loaded` in the engine log (threads/qwen, threads/inkling).
- **Drafting speedups are temperature-0 numbers.** Speculative-draft acceptance — and therefore the tok/s gain — shrinks at chat temperatures; quoted wins assume temp 0 (threads/inkling).
