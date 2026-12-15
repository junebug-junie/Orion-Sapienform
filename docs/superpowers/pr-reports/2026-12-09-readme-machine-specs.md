## Why this exists

The root README's machines table only named each box and its GPUs. Chassis model, CPUs, RAM, and core counts lived in the hardware catalog but not on the front page people actually read.

## The broader arc

No broader arc found. Searched `docs/superpowers/specs/` and open issues for README / fleet hardware docs; this is a follow-on to the short README and the node-catalog hardware records.

## What came before

PR #2985 wrote real Athena / Circe / Hecate / laptop hardware into `config/biometrics/node_catalog.yaml` and the old long README. PR #3012 filled Hecate's CPU, RAM, and product string once that box was online. PR #4084 rewrote the README short and left only Machine / Job / GPUs. This puts the catalog facts back into that short table.

## Related tickets

None. No open issue asked for this; Juniper asked in chat.

## What this changes

A reader of the root README can see each server's chassis, processors (with cores and threads), RAM, job, and GPUs in one table, with Circe's mixed V100 layout stated correctly again.

## What this does not do

It does not change the live catalog, biometrics, or any service. It does not re-read the boxes over SSH in this PR; Athena/Circe core counts follow the Intel specs for the CPUs already recorded in the catalog (Hecate's 80 threads were already on-box in PR #3012).

## Summary

- Expand "The machines" with Model, Processors, RAM columns from `config/biometrics/node_catalog.yaml`.
- Add core/thread counts next to each CPU line.
- Restore Circe's accurate GPU mix (3× V100 + PG500-216) after a later edit had simplified it to 4× V100 PCIe.
- Note that Athena runs in the old Atlas chassis.

## Outcome moved

Front-page hardware truth matches the catalog again without restoring the old thousand-line README.

## Current architecture

README machines table was three columns. Authoritative chassis/CPU/RAM strings live in `config/biometrics/node_catalog.yaml`.

## Architecture touched

Docs only (`README.md`).

## Files changed

- `README.md`: restore machine model / CPU / RAM / cores in The machines table
- `docs/superpowers/pr-reports/2026-12-09-readme-machine-specs.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: n/a

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: n/a
- skipped keys requiring operator action: none

## Tests run

```text
docs-only; no pytest
```

## Evals run

```text
None; docs-only
```

## Docker/build/smoke checks

```text
None; docs-only
```

## Review findings fixed

- Finding: none yet (draft)
  - Fix: n/a
  - Evidence: n/a

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: Athena/Circe core counts are from the named Xeon parts, not a fresh `lscpu` in this session (SSH from the agent host failed).
- Mitigation: catalog already names those CPUs from the 2026-10-30 on-box reads; Hecate threads match PR #3012 evidence.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4862
