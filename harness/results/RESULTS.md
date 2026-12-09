# Quality contests: local Qwen4-35B-A3B (final config) vs OpenCode agent

All single-shot, temperature 0, identical task text, blind scoring against pre-written
tests (tests committed before generation; sanity-checked against reference implementations).

| run | task | container | mode | local | agent |
|---|---|---|---|---|---|
| 20261209T104521Z-rate-limiter-qwen-final | rate-limiter | strata-qwen4-mtp-on | single | local 12/12 | agent 12/12 |
| 20261209T105631Z-log-parse-qwen-final | log-parse | strata-qwen4-mtp-on | single | local 17/17 | agent 17/17 |
| 20261209T105825Z-flatten-refactor-qwen-final | flatten-refactor | strata-qwen4-mtp-on | single | local 17/17 | agent 17/17 |
