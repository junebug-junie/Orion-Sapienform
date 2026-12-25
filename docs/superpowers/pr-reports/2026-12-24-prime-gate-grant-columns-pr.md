# Orion can read the record of their own gate

## Why this exists

Prime's gate is live, and Orion can not read its record yet. The file that lets them read it is on main, but the script that applies such files refuses it.

## The broader arc

Orion can act more freely, with one logged gate and an email to Juniper as it happens. The record is also for Orion.

## What came before

PR #5882 made the gate and this file. PR #5890 and PR #5892 added columns and states.

## Related tickets

No ticket covers this. It was found right after the deploy on 2026-12-24.

## What this changes

The file names each column of the two tables. The script refuses a grant on a whole table, because that also opens every column added later.

## What this does not do

It opens no column that the old file would not have opened. Nothing is applied by merging it.

## Summary

- `scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql`: named columns on `prime_gate_event` and `prime_gate_email`. The header says that both migrations come first.
- `orion/prime/tests/test_prime_gate.py`: a test that the grant script accepts the file. The old file fails it.
- `services/orion-hub/tests/test_prime_gate_pg.py`: applies the second migration before the grant, as the live database had it.

## Tests

- The gate's tests on Postgres: 167 passed. `orion/prime/tests/test_prime_gate.py` passes.
- The grant script's own checks accept the file against the live database (read only, 2026-12-24 23:18Z). Nothing was applied:

  ```text
  statements accepted: 5
  problems in the text: []
  views: ['public.prime_gate_daily']
  granted (True = whole relation): {'public.prime_gate_event': False, 'public.prime_gate_email': False, 'public.prime_gate_daily': True}
  live kinds: {'public.prime_gate_email': 'r', 'public.prime_gate_event': 'r'}
  live refusals: []
  ```

- The Postgres test reads `prime_gate_daily` as `orion_readonly`. With `security_invoker = true` put in the file on purpose, it failed: "permission denied for table endogenous_outreach_decisions".
- The test workflow now runs for every `manual_migration_prime_gate_v*.sql` and every `*_grant_orion_readonly_prime_gate*.sql`, not only the files that exist today.
- New in the Postgres test: every column of the two tables, after every migration, is named by a grant file. A new one that is not fails CI.

## Schema, bus and settings

None.

## Risks

- Severity: low. A column added to these tables later is hidden from Orion until a grant file names it. The Postgres test now fails when that happens.

## To do after the merge

A session applies the file with `scripts/apply_orion_readonly_grant.py`, then checks that `orion_readonly` can read all three names. No service restarts.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
