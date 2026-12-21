# AGENTS.md

## Working a thread

Read only what the thread needs: `GLOSSARY.md`, `docs/operations.md` (before any
run), and that thread's `experiment-log.md` (plus `HANDOFF.md` if one exists). The
root `README.md` is a map to consult, not required reading; other threads' material
is off-limits unless the thread references it.

## Test runs

During TDD, run the scoped target (`python3 -m unittest threads.<thread>.tests.test_x.Class`);
the full suite runs in the pre-commit hook (`scripts/check.sh`), so a manual full-suite
rerun before committing is redundant.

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
or runs measurement batches. Read `docs/operations.md` (storage, containers, VRAM,
engine flags) before any such run. When finishing a thread, promote experiment-log
caveats that generalize beyond the thread into `docs/operations.md` (one line +
back-pointer).
