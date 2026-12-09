# local-ai

Experiments running local LLMs on a modest desktop: Intel i5-14400F, 64GB DDR4-2133,
NVIDIA GTX 1070 8GB (Pascal, sm_61), Linux + Docker.

**Key reference** — the methodology and per-card numbers this repo's Qwen measurements
follow: *"Six small GPUs with Qwen 4 35B-A3B: the test sheet"* (Weights & Wonders, Dec 2026)
— [test-sheet PDF](https://drive.google.com/file/d/1QZ0lNw2ffv-vqKfHJu4O2fH627Dfntvv/view). [vid](https://www.youtube.com/watch?v=IDbTaNZjEfA)


## Contents

- `docker-compose.yml` — [Strata](https://github.com/Niko1221/Strata) inference server
  (`cuda12` engine flavor for Pascal) with GPU passthrough, memlock ulimit, and a
  loopback-only OpenAI/Anthropic-compatible API. The API key is read from `.env`
  (`STRATA_API_KEY=...`, never committed). Two containers, one shared volume:
  `strata-qwen4-mtp-on` (port 8080, MTP draft layer) and `strata-qwen4-mtp-off`
  (port 8081, baseline); run one at a time.
- `inkling/measure-inkling.sh` — Phase A measurement script (Inkling-2-Mini SQ-10):
  fixed prompts (chat / code / ~1k-token prefill) at temperature 0, engine-side
  tok/s + draft acceptance, raw dumps to `notes/runs/<UTC>-<label>/`.
- `qwen/measure-qwen.sh` — Phase B measurement script (Qwen4-35B-A3B), following the
  "Six small GPUs with Qwen 4 35B-A3B: the test sheet" methodology (Weights & Wonders,
  [PDF](https://drive.google.com/file/d/1QZ0lNw2ffv-vqKfHJu4O2fH627Dfntvv/view)): one
  10k-token empty-cache prefill + 4×500-token writes (2 prose / 2 code), mean of the four.
- `harness/` — generic quality-test harness: same coding task to the local container
  and to an OpenCode agent, both scored against pre-written tests.
  Run: `harness/run-harness.sh <task> [--port 8080] [--label L]`.
- `notes/` — tuning logs (`inkling-tuning.md`, `qwen4-tuning.md`), research notes
  (`model-candidates.md`, `embedding-serving.md`), raw run dumps (`runs/`).

## Managing the containers

Only **one** Strata container may run at a time (one 8GB GPU; each loaded engine pins VRAM).
A container explicitly stopped stays stopped across host reboots (`unless-stopped` policy).

```bash
# start / stop / switch
docker compose up -d strata-qwen4-mtp-on      # MTP config, port 8080
docker compose stop  strata-qwen4-mtp-on      # frees VRAM (~2 min graceful unload)
docker compose start strata-qwen4-mtp-off     # baseline config, port 8081

# status: what is running, is it healthy
docker ps --format '{{.Names}}\t{{.Status}}'
docker inspect -f '{{.State.Health.Status}}' strata-qwen4-mtp-on

# do NOT run plain `docker compose up -d` (no service name): it starts BOTH containers.
```

Cold start takes ~220–240 s (model is loaded from disk each start; the image itself
contains no weights). Useful follow-ups:

```bash
# follow the engine log; verify the MTP drafter actually loaded (it can be silently
# dropped on VRAM pressure without STRATA_MTP_KEEP=1 — see compose header)
docker exec strata-qwen4-mtp-on strata logs --follow
docker exec strata-qwen4-mtp-on grep -c "draft layer loaded" \
  /data/state/strata/launch/docker-mtp-on.engine.log

# API smoke test (key lives in the volume; also in .env as STRATA_API_KEY)
KEY=$(docker exec strata-qwen4-mtp-on strata launch --show-key --preset docker-mtp-on)
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"max_tokens":8}'
```

Measurements and quality contests:

```bash
qwen/measure-qwen.sh Qx 8080 strata-qwen4-mtp-on      # perf profile (10k read + 4x500 writes)
harness/run-harness.sh <task> --port 8080             # quality contest vs an OpenCode agent
```

After editing the compose `environment:` of a service, `docker compose up -d <service>`
recreates that container (~4 min until healthy). Model data lives in the bind mount
(`models/`) and the `local-ai_strata-data` volume: recreating containers is safe,
deleting the volume loses the prepared trunk view and the MTP drafter runtime
(rebuild command in the compose header). A stale "already running" error after an
unclean shutdown is cleared with:
`docker run --rm -v local-ai_strata-data:/data ghcr.io/niko1221/strata:latest-cuda12 \
  strata launch --stop --preset <preset-name>`.

## Where the models are, and what containers exist

Containers are disposable process wrappers — they contain **no model data**. Model
storage lives on disk and survives any container stop/recreate/delete.

| container | state pattern | what it is |
|---|---|---|
| `strata-qwen4-mtp-on` | running (final Phase B config), :8080 | Qwen4-35B + MTP drafter, int8 KV |
| `strata-qwen4-mtp-off` | stopped (baseline), :8081 when started | Qwen4-35B without drafter |
| `ollama` | running | embeddings (`nomic-embed-text`) |
| `dockge` | running | compose UI, unrelated to models |

*(An older single container named `strata` served Inkling during Phase A; it was removed
in the Phase B restructure. No inkling container exists right now — its files are intact
in the volume and a third compose service can bring it back.)*

| model | location | size |
|---|---|---|
| Qwen4-35B originals (GGUF shards + MTP sidecar) | host `~/src/local-ai/models/qwen4-35b-a3b/`, bind-mounted to containers as `/models` | 34G + 1.9G |
| Qwen4-35B Strata-prepared (trunk view, expert profile, MTP runtime, pack) | volume `/data/Strata-data/models/qwen4-35b-a3b/` + `packs/qwen4-35b-a3b-ud-q4_k_xl/` | ~26G |
| Inkling-2-Mini SQ-10 (pack, vision reader, DFlash2 drafter) | volume `/data/Strata-data/models/inkling-2-mini/` | 11G |
| nomic-embed-text | ollama container's own storage | 274M |
| Strata state (presets, API key, tuning, conversation caches) | volume `/data/state` | ~5.4G |

Consequences:

- stop / recreate / delete a container → nothing lost; reload from disk takes ~4 min.
- delete the volume `local-ai_strata-data` → Inkling gone (re-downloads via compose);
  Qwen's prepared view gone (rebuildable from `models/`); presets and tuning gone.
- delete `~/src/local-ai/models/` → Qwen originals gone (re-downloadable from HF);
  Inkling unaffected.
- nothing model-sized lives inside any image; all storage is on `/home`.

## Context

The Qwen4-35B-A3B class of MoE models runs on small GPUs by keeping most expert weights
in system RAM, which makes RAM bandwidth and engine tuning the interesting variables.
See `notes/` for the measurements and conclusions so far.
