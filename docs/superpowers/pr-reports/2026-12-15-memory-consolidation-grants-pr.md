## Why this exists

Orion stopped turning finished chats into memories from December 12 to December 15. The service that does it, orion-memory-consolidation, had moved to its own limited database login, and that login was missing ten tables it needs. The access was restored on the live database on December 15 with Juniper's yes. The repo's setup file still left it out, so building that login again on a fresh database would have brought the bug back.

## The broader arc

This belongs to the plan to give each service its own limited database login instead of the all-powerful one (`docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`). The plan is finished when no service holds the all-powerful login.

## What came before

- PR #5020 gave six services their own logins, including this one. Its permission list missed the tables this service reaches through shared code.
- PR #5053 recorded five table reads that were missing the same way for another service, orion-durable-runs.
- PR #5070 recorded more access that orion-durable-runs already had live. This PR does the same job for memory-consolidation.

## Related tickets

- Finished chats stopped becoming memories because the login could not read or write the memory tables: issue #5152. This PR does not close it, because a newly closed chat window has not been seen going through yet.
- The check that compares a service's SQL with its permissions cannot see SQL in shared code: issue #5056. That blind spot let this bug through. This PR covers one service by hand and leaves the ticket open.

## What this changes

Building this login from the repo now gives it everything it needs to save memories. If someone removes one of these permissions from the list, a test fails before it can reach the database.

## What this does not do

- It does not change the live database. The access is already there.
- It does not fix the blind spot for every service. The new test uses a list kept by hand, so a newly imported shared module can still be missed.
- It does not restore the daily memory reports for December 11, 12 and 13, which were never written.

## Summary

- Added ten tables for `orion-memory-consolidation` to the table registry: two read-only, eight written.
- Re-rendered the role file from the registry with `orion/postgres/role_sql.py`.
- Added a test that reads the SQL in the seven shared files this service runs and compares it with the role's grants.

## Outcome moved

On December 15 at 17:57Z, after the live grants, the 16 windows still stuck all finished: 15 consolidated, 1 skipped. They made 13 memories. The first grant alone had let 5 earlier windows finish as skipped at 17:27Z.

## Current architecture

The registry lists which service uses which table. A role file is rendered from it and applied by hand. `sql_grant_scan.py` checks SQL in the service's own `app` folder only.

## Architecture touched

The Postgres table registry, one role file and one test file. No service code.

## Files changed

- `config/integration/postgres_table_writers.yaml`: records the ten tables
- `scripts/sql/2026-12-11_create_role_orion_memory_consolidation.sql`: re-rendered
- `tests/test_d1_swing1_role_sql.py`: the regression test
- `docs/superpowers/pr-reports/2026-12-15-memory-consolidation-grants-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none in code
- Compatibility notes: grants only; no table changes

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
pytest -q tests/test_d1_swing1_role_sql.py tests/test_d1_exo_role_sql.py tests/test_check_postgres_live_drift.py tests/test_check_postgres_table_writers.py
71 passed

The first version of the new test against main's registry: 1 failed (it listed the missing grants)
Every new privilege (17) is required by the test's scan: 17 guarded, 0 unguarded
scripts/check_postgres_table_writers.py: ok
```

## Evals run

```text
None. This is a permissions list; there is no model behavior to measure.
```

## Docker/build/smoke checks

```text
scripts/check_postgres_live_drift.py (read-only, from this branch):
  missing grants: none; extra grants: none
  overall FAIL for one table this PR does not touch: public.substrate_prediction_raw_reading is in the registry, not live
scripts/rebuild_affected_services.py --plan: no services to rebuild
```

## Review findings fixed

- Finding: the test read the wrong card-insert function.
  - Fix: it now reads `insert_card`, the one the service calls.
  - Evidence: `orion/memory/crystallization/projector.py` calls `mc_dal.insert_card`.
- Finding: the test missed the extra read access that returning or matching a row needs.
  - Fix: it adds SELECT for RETURNING and ON CONFLICT, and UPDATE for upserts and row locks.
  - Evidence: SELECT on `memory_concept_relation_decisions` is now guarded.
- Finding: three shared files were left out of the list.
  - Fix: added.
  - Evidence: 71 tests pass.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the list of shared files is kept by hand.
- Mitigation: issue #5056 tracks the general fix.
- Issues opened: issue #5152. Issues closed: none.

## PR link

See the pull request for branch fix/memory-consolidation-grants.
