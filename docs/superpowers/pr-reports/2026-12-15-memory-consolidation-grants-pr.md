## Why this exists

One of the two ways Orion turns finished chats into memories stopped working from December 12 to December 15. This is the older way: a closed chat window becomes a row in `memory_crystallizations`. The newer way, which writes `episode_memory`, kept working. The service behind the older way, orion-memory-consolidation, had moved to its own limited database login, and that login was missing ten tables it needs. The access was restored on the live database on December 15 with Juniper's yes. The repo's setup file still left it out, so building that login again on a fresh database would have brought the bug back.

## The broader arc

This belongs to the plan to give each service its own limited database login instead of the all-powerful one (`docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`). The plan is finished when no service holds the all-powerful login.

## What came before

- PR #5020 gave six services their own logins, including this one. Its permission list missed the tables this service reaches through shared code.
- PR #5053 recorded five table reads that were missing the same way for another service, orion-durable-runs.
- PR #5070 recorded more access that orion-durable-runs already had live. This PR does the same job for memory-consolidation.

## Related tickets

- Closed chat windows stopped becoming memories because the login could not read or write the memory tables: issue #5152. This PR closes it. Fixes #5152. The 15 windows that consolidated after the live grants used the same code a newly closed window uses.
- A window that fails three times is given up until the next restart, and 20 of those block newer ones: issue #5213. Found in Orion's review and not fixed here, because it changes the service.
- The check that compares a service's SQL with its permissions cannot see SQL in shared code: issue #5056. That blind spot let this bug through. This PR covers one service by hand and leaves the ticket open.

## What this changes

Building this login from the repo now gives it everything it needs to save memories. If someone removes one of these permissions from the list, a test fails before it can reach the database.

## What this does not do

- It does not change the live database. The access is already there.
- It does not fix the blind spot for every service. The new test uses a list kept by hand, so a newly imported shared module can still be missed. A new call into one of the files already on the list is caught.
- It adds no alarm. Nothing told anyone during the three days, and nothing would next time: issue #5205.

## Summary

- Added ten tables for `orion-memory-consolidation` to the table registry: two read-only, eight written.
- Re-rendered the role file from the registry with `orion/postgres/role_sql.py`.
- Added a test that reads the SQL in the seven shared files this service runs and compares it with the role's grants.
- Added a test that follows the service's imports and fails when it starts using a function in those files that the list leaves out.
- Added that test file to the static checks on GitHub. It had never run there since it was created on December 11.
- Listed `substrate_prediction_raw_reading` as dropped on purpose, so the live drift check passes again.

## Outcome moved

On December 15 at 17:57Z, after the live grants, the 16 windows still stuck all finished: 15 consolidated, 1 skipped. They made 13 rows in `memory_crystallizations` (7 active, 6 proposed). The first grant alone had let 5 earlier windows finish as skipped at 17:27Z. All 6 skipped windows are AI Town chat, which never becomes memory by design.

## Current architecture

The registry lists which service uses which table. A role file is rendered from it and applied by hand. `sql_grant_scan.py` checks SQL in the service's own `app` folder only.

## Architecture touched

The Postgres table registry, one role file, two test files and one GitHub workflow line. No service code.

## Files changed

- `config/integration/postgres_table_writers.yaml`: records the ten tables
- `scripts/sql/2026-12-11_create_role_orion_memory_consolidation.sql`: re-rendered
- `tests/test_d1_swing1_role_sql.py`: the regression test
- `.github/workflows/orion-static-gates.yml`: runs that test on every pull request
- `tests/test_check_postgres_live_drift.py`: the dropped-table count is now 17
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
pytest -q tests/test_check_postgres_table_writers.py tests/test_check_postgres_live_drift.py tests/test_d1_exo_role_sql.py tests/test_d1_swing1_role_sql.py tests/test_pg_scram_verifier.py
80 passed

With a call to mc_dal.update_card added to worker.py (then removed): 1 failed, and it names update_card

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
  overall ok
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
  - Evidence: the role tests pass.
- Finding (Orion): the regression test was in no GitHub check.
  - Fix: added to the Postgres table-writer gate.
  - Evidence: `.github/workflows/orion-static-gates.yml`.
- Finding (Orion): the live drift check was already red for an unrelated table.
  - Fix: the table was dropped on purpose (issue #3505), so it is now listed that way.
  - Evidence: `check_postgres_live_drift: ok`.
- Finding (Orion): the report said 13 memories without naming the table.
  - Fix: it now says `memory_crystallizations`, and says the `episode_memory` path kept working.
- Finding (Orion): nothing failed if the service started calling another function in a file already on the list.
  - Fix: a test follows the imports from the service's `app` folder and compares every function used with the list.
  - Evidence: the `update_card` trial above.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the list of shared files is kept by hand.
- Mitigation: issue #5056 tracks the general fix.
- Issues opened: issue #5152, issue #5205, issue #5213, issue #5215. Issues closed on merge: issue #5152.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5182
