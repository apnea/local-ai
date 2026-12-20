# AGENTS.md

## Agent skills

### Issue tracker

Issues live in GitHub Issues on `apnea/local-ai`, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`); label string equals role name. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `GLOSSARY.md` + `docs/adr/`. See `docs/agents/domain.md`.

## Experiment gates

Scaffolding and execution are separate gates: present the finished setup and wait for
an explicit go before executing anything that loads models, starts/stops containers,
or runs measurement batches. Read `docs/ops-gotchas.md` (VRAM, mounts, engine flags)
before any such run. When finishing a thread, promote experiment-log caveats that
generalize beyond the thread into `docs/ops-gotchas.md` (one line + back-pointer).
