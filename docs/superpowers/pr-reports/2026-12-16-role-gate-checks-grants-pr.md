## Why this exists

Orion's three core memory pages have not been rewritten since 2026-12-10, because the service that writes them was moved to its own database login and that login was never allowed to read their sources. Nothing caught it: the check that compares code to permissions read only the service's own folder, and the deploy check never asked whether the login had its permissions at all.

## The broader arc

Each service is getting its own limited Postgres login, so one faulty service cannot write over everything (`docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`). That only works if a service's permissions match what its code does. This makes that match a check that runs before a deploy, not something found in a log days later.

## What came before

- PR #5020 gave six services their own logins. Their permission lists were typed by hand.
- PR #5053 and PR #5070 added permissions durable-runs turned out to need, one refusal at a time. This finds the rest by reading the code.
- PR #5182 did the same for memory-consolidation and kept a hand-written list of the shared SQL it runs. This deletes that list, because the check now works it out.

## Related tickets

- Running a login's SQL file again, just to add a permission, also reset its password. Now it can add permissions without sending one. Fixes #5055
- The permission check did not see SQL that a service runs from the shared `orion/` folder. Now it follows the imports. Fixes #5056
- A deploy could replace a working container with one whose login lacked permissions. Now the deploy is refused and the old container stays up. Fixes #5057
- A read missing from a service's list stayed invisible until the login was live. Now a test fails. Fixes #5038
- Saving who and what a memory is about is refused, because durable-runs may not read the graph journal: issue #5079. The permission was applied on 2026-12-16 at 21:39 UTC. It stays open until a save is seen to work.
- The body page cannot name who used the GPU cards, because durable-runs may not read one view: issue #5274. Fixed and closed: after the permission was applied, the live page names the holders of all four of circe's cards. Read it at `/physiology/report?sections=hosts` on port 8124 from the athena host, or at `http://orion-athena-durable-runs:8121` from another container.
- The three core pages have not been rewritten since 10 December, because durable-runs cannot read their sources: issue #5288. The permissions are applied. It stays open until the next nightly window (08:00 to 10:00 UTC) shows no refused read.
- The rewrite's model call also fails on some nights, for another reason: issue #4843. This does not touch that, so a page can still miss a night after the permissions are applied.
- The saved record of a failed night does not say why it failed: issue #5300. Found in this review, not fixed here.
- 19 chat episodes hold memories not linked to who or what they are about: issue #5306. 14 were saved while the permission was missing, and five were saved in October before the linking step was running. The permission helps new episodes only; filling in the old ones needs Juniper's yes.

## What this changes

- An agent who adds a query to shared code gets a failing test that names the service, the table, the permission and the path that reaches it.
- A deploy of a service with a missing permission stops before anything is replaced. The message lists what is missing and prints the command that adds it.
- The GPU holders on the body page are back. Orion's core pages and memory referents should work again too, but that is UNVERIFIED until the next nightly window and the next save.

## What this does not do

- The merge changes nothing on the live database. The 11 permissions were applied by hand before it, with Juniper's yes.
- The check cannot see every query. The gaps are under Risks.
- It does not keep the service's log for longer. The host's journal holds about 18 hours: issue #5309.

## Summary

- `orion/postgres/code_reach.py` (new) works out which functions in `orion/` a service can reach from its `app/` folder, by name, so one import of a large module does not pull in every query in it.
- `orion/postgres/sql_grant_scan.py` takes SQL from the parsed code and compares the exact privilege, not only the table.
- The deploy gate refuses `up` when the service's `.env` names another user, or the live login cannot log in, or lacks a table or sequence privilege the registry lists.
- All eight role files can run with no password: they then add grants and leave the password and login flags alone.
- The registry gains 11 privileges for durable-runs that its code needs and its login does not have.

## Outcome moved

A missing database permission is now found by a test or at the deploy gate. Before, it was found as `permission denied` after the old container was gone. Five nights of failed core page ticks are the case that shows the cost.

## Current architecture

The registry `config/integration/postgres_table_writers.yaml` lists each service's tables, and role files in `scripts/sql/` are generated from it. The scan read only `services/<service>/app`. The gate checked that the role existed, that the DSN had a password, and that the checkpoint ledger matched its pin.

## Architecture touched

The grant scan, the role file generator, the registry, the deploy gate run by `scripts/safe_docker_build.sh`, and two CI workflows. No service runtime code.

## Files changed

- `orion/postgres/code_reach.py`: new, the walk from a service into `orion/`
- `orion/postgres/sql_grant_scan.py`: reads strings from the parsed code; knows row locks, upserts, comma joins, `USING`, `TRUNCATE` and views
- `orion/postgres/role_sql.py`: role files with a grants-only path
- `orion/postgres/role_ready.py`, `scripts/check_service_role_ready.py`, `scripts/safe_docker_build.sh`: the gate's login and privilege checks
- `scripts/check_postgres_live_drift.py`, `scripts/check_postgres_table_writers.py`: small changes to go with the above
- `config/integration/postgres_table_writers.yaml`: the 11 privileges, and two keys for exceptions
- `scripts/sql/*_create_role_*.sql`: the eight role files, regenerated
- `scripts/sql/2026-12-16_grant_orion_durable_runs_prime_thought_attention.sql`, `scripts/sql/2026-12-16_grant_orion_prediction_scouts.sql`: comments only
- `tests/`: `test_sql_grant_scan.py` and `test_d1_role_sql_postgres.py` are new, `test_d1_role_ready.py` grew, `test_d1_swing1_role_sql.py` lost its hand-kept list
- `.github/workflows/orion-static-gates.yml`, `.github/workflows/post-pull-migrations.yml`: run them
- `.agents/wiki/deployments.md`: what the gate refuses and how to clear it

## Schema / bus / API changes

- Added: registry keys `reads_as_orion_readonly` and `scan_exempt`, each tied to the file or definition that holds the SQL. An entry that no longer applies fails the test.
- Added, for `orion_durable_runs` (applied 2026-12-16 21:39 UTC):
  - SELECT on `durable_run_workflow` (a view), `harness_turn_trace`, `memory_page_review`, `memory_page_veto`, `memory_supersede_eval_run`, `person`, `person_fact`, `self_concept_history`
  - SELECT and INSERT on `substrate_graph_journal`
  - UPDATE on `episode_memory_referent`
- Removed: none
- Renamed: none
- Behavior changed: a role file run without `pw` adds grants only. It refuses if the role does not exist. A `pw` that is set but empty is still refused.
- Compatibility notes: none. No bus channel or API changed.

The UPDATE is not in any ticket. `persist_referents` runs `UPDATE episode_memory_referent SET node_id` (`orion/memory/referents/store.py`) right after the journal read that issue #5079 reports. Granting only that read would have led to a second refusal.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

Run after merging main (baa36da213), with a throwaway `postgres:15` container for the real-server file:

```text
pytest tests/test_sql_grant_scan.py tests/test_d1_role_ready.py tests/test_d1_swing1_role_sql.py
       tests/test_d1_role_sql_postgres.py, plus the registry, safe_docker_build, migration gate and wiki tests
307 passed in 76.74s

After the second review's fixes: the scan, role gate, role file and registry tests
124 passed in 28.32s

scripts/check_postgres_table_writers.py --require-base
ok (398 tables with a writer, 47 shared, 48 unattributed, 31 services)
```

On the real server, all eight role files created their role, repaired a dropped grant with no password, and left the password and a switched-off login alone. They refused an empty password, and refused grants-only for a role that does not exist.

Two checks were broken on purpose, before the review fixes. Leaving out the sequence check failed 2 tests. A grants-only path that cleared the password failed 1.

## Evals run

```text
None. There is no eval harness for deploy checks, and no model or cognition behavior changed.
```

## Docker/build/smoke checks

The real gate, run read only for all eight services against the live database on 2026-12-16 at 20:14 UTC, after all fixes:

```text
orion-durable-runs:  missing 11 of 230 privileges. Refused, naming each one.
the other seven:     pass
```

After Juniper's yes, the 11 permissions were applied at 21:39 UTC, and both checks were run again:

```text
role gate: orion_durable_runs holds all 230 privileges the registry lists
check_postgres_live_drift: ok (no missing grants, no extra grants)
```

**Until this merges, the live drift check run from a checkout of main fails, and names these same 11 as extra grants.** That is expected. Juniper approved them on 2026-12-16, so do not revoke them to make the check pass. The commented undo block at the end of a role file is for retiring the login, not for this. Merging this clears it. No schedule for the check was found in the repo or the host's system timers (issue #4865).

No image was built and nothing was deployed.

## Review findings fixed

Two subagents reviewed this. Neither used the code review skill: both did their own review. The first read `git diff origin/main...HEAD`, and found no missing grant and no way to change a password by accident. The second read the commit that fixed the first one's findings.

First review:

- Finding: SQL after a `\n` escape or an escaped quote was not read.
  - Fix: strings come from the parsed code, and docstrings are not SQL.
  - Evidence: `tests/test_sql_grant_scan.py`
- Finding: `UPDATE public.t`, aliased `UPDATE`, `TRUNCATE`, quoted names, `DELETE ... USING`, comma joins, `FOR NO KEY UPDATE`, `FOR SHARE`, and locks beside a subquery were missed.
  - Fix: all are read.
  - Evidence: one test case each
- Finding: a name imported twice, a module used as a value, and a function registered by a decorator were not followed.
  - Fix: all three are followed.
  - Evidence: `tests/test_sql_grant_scan.py`
- Finding: the gate passed a role whose login was switched off.
  - Fix: it refuses and says why.
  - Evidence: `tests/test_d1_role_ready.py`
- Finding: `reads_as_orion_readonly` excused a whole service.
  - Fix: each entry names the file or definition it covers.
  - Evidence: the same table needed elsewhere still fails
- Finding: comments still said a role file always needs or resets a password.
  - Fix: corrected.

Comparing what the scan finds before and after these fixes: nothing was lost. Two real needs were new, and both were already granted (TRUNCATE on `referent_projection` for memory-consolidation, UPDATE on `rhythm_clock_measure` for durable-runs).

Orion's first review. Three small changes came from it: the gate's message says to run the command on the database host, a test checks that the one live `scan_exempt` is true, and issue #4843 is named above.

Second review. It found no privilege that is needed and not granted:

- Finding: the gate passed a service whose `.env` logs in as another user, such as `postgres`. It then checked a role the service was not using. This is older than this pull request.
  - Fix: it refuses, and does not print the user or the URL. All eight live `.env` files name the right role.
  - Evidence: `tests/test_d1_role_ready.py`
- Finding: a piece of a query kept under its own name (`"FROM t WHERE ..."`) was not read.
  - Fix: `FROM` or `JOIN` in capitals before a name now counts.
  - Evidence: `tests/test_sql_grant_scan.py`
- Finding: `scan_exempt` excused a write as well as a read.
  - Fix: it excuses a SELECT only.
  - Evidence: `tests/test_sql_grant_scan.py`
- Finding: a schema held by a placeholder, a lock added to a named query, `MERGE`, `CREATE`, `ALTER` and a few rarer forms are missed.
  - Fix: not read, but now listed in the module docstring and under Risks. The two that exist in real code today are granted.

## Restart required

```text
No restart required.
```

The one production write is done (2026-12-16 21:39 UTC, with Juniper's yes). It sent no password and changed none. The command, for the record:

```bash
cat scripts/sql/2026-12-11_create_role_orion_durable_runs.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
```

## Risks / concerns

- Severity: medium
  - Concern: the scan does not see a table name or schema that only a placeholder holds, SQL that SQLAlchemy writes from a model, `COPY`, `LOCK TABLE`, `MERGE`, `CREATE` and `ALTER`, a row lock on tables inside a subquery in `FROM`, a table after a subquery and a comma, a row lock added to a query held under a name, the read that `ON CONFLICT ON CONSTRAINT` needs, a table read inside a `WITH` query of the same name, code reached by `getattr` or `importlib`, or a module imported only for what its import does.
  - Mitigation: the two module docstrings list these. A need missed this way still shows up as `permission denied` at run time.
- Severity: low
  - Concern: nothing checks the shape of `scan_exempt` and `reads_as_orion_readonly`. On a service without a role file they are ignored.
  - Mitigation: on a service with a role file, an entry that matches nothing fails the test.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5291

🤖 Generated with [Claude Code](https://claude.com/claude-code)
