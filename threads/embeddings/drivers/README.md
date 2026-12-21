# drivers — batch orchestration record

These scripts produced the committed run dirs; kept verbatim as the
orchestration record (they ran with output redirected to /tmp during the
AFK session; `logs/` holds those driver logs, incl. per-run start/end stamps
and VRAM readings). Each is idempotent: a label whose result file already
exists is skipped, so a relaunch resumes instead of redoing GPU work.

- `batch-sweep.sh` — ticket 08 chunk-sweep scoring, E5–E12 (one `score` run
  per label, dumps via `--dump`).
- `batch-timing.sh` — ticket 07 timing, E0–E4 (stops all ollama models
  first, verifies 100% GPU placement after each run, `time` full protocol).
- `batch-dimsweep.sh` — ticket 09: E13 native pass (the only model-loading
  run) + E15/E16 from-dump re-scores.
- `make-setup.py` — SETUP.md generator for the sweep runs (read the driver
  logs + results.json; committed for provenance of the SETUP files, not for
  reuse — its /tmp paths were live only during the session).

Canonical record: `../experiment-log.md`. Reproduce a run from the commands
in each run dir's `SETUP.md`; these scripts are the batch wrapper, not the
measure script.
