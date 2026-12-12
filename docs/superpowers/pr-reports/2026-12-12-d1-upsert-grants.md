## Why this exists

An insert that also updates the existing row needs UPDATE. The first grant list did not say so, so five of the six services were refused those writes after they logged in as their own roles. The live roles now have the privileges they needed, including five reads the scan could not see, and one mistaken UPDATE has been taken back. This pull request writes that record down.

## The broader arc

D1 of the safe-sandbox least-privilege arc. Orion keeps root and runs projects, and no allowed path reaches the Postgres superuser. Swings 2, 3, and 4 are still ahead. The design is `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`.

## What came before

PR #5020 gave the six root-env writers their own roles and shipped. This follows it by recording the privileges those roles needed after that cutover. PR #4838 was the exo pilot this pattern copies.

## Related tickets

issue #4201 is still open: an allowed exec can still reach the Postgres superuser through env DSNs and local trust. This pull request does not close it.

issue #3680 is still open: Orion's turns can still reach Postgres as superuser through the docker socket, and orion_readonly is not the boundary. This pull request does not close it.

issue #5055: re-running a role SQL file resets that role's password. This pull request does not split the password out of the file.

issue #5056: the grant scan does not see SQL outside the service app directory. The five self-monitor reads are listed by hand here. The scan is not widened in this pull request.

issue #5057: the role gate does not check table grants before compose. This pull request does not add that check.

issue #5058: world settlement can write an acted outcome for any open-loop id. This pull request does not add a prefix guard.

issue #5059: retention can delete a temporal event an open bet still cites. This pull request does not change that cut.

## What this changes

The grant list matches the live roles. One of the first thirteen privileges was a mistake and is revoked: weight history only inserts, so it does not keep UPDATE. Five self-monitor reads are added. The grant scan now fails when service code updates a row without UPDATE.

## What this does not do

It does not re-apply the role SQL. It does not restart the six services. It does not change local login rules. It does not lower the superuser ceiling. It does not give Orion's read role any new tables. Swings 2, 3, and 4 are not in this pull request.

## Summary

- durable-runs: UPDATE on the personality cursor and the six temporal-self tables it upserts. Weight history stays INSERT and SELECT. The UPDATE granted by mistake is revoked. SELECT on `prediction_action_bet`, `prediction_bill_forecast`, `prediction_forecast`, `prediction_reachable_forecast`, and `vision_percept_expectation`.
- gpu-pool: UPDATE on `gpu_pool_leases`. SELECT stays on `gpu_pool.checkpoint_migrations` only.
- memory-consolidation: UPDATE on `referent_projection`, and SELECT on Hub's `attention_loop_outcome`.
- prediction: UPDATE on `prediction_weather_hourly`.
- vision-window: UPDATE on `substrate_embodied_presence`. The table stays owned by sql-writer.
- The grant scan fails when service app SQL does a plain UPDATE, an insert that updates the existing row, or SELECT FOR UPDATE, without UPDATE.

## Outcome moved

The recorded grants match the live roles. After the first grants, presence, GPU leases, and the temporal-self state each gained a new row. The missed minutes are not filled back in. Presence keeps only the latest snapshot per stream.

## Current architecture

The registry is `config/integration/postgres_table_writers.yaml`. `orion/postgres/role_sql.py` renders `scripts/sql/2026-12-11_create_role_*.sql`. The live roles already hold these privileges.

## Architecture touched

The grant list and the generated role files. No service code, no compose, no env key.

## Files changed

- `config/integration/postgres_table_writers.yaml`
- `orion/postgres/sql_grant_scan.py`
- the five `scripts/sql/2026-12-11_create_role_orion_*.sql` files for durable-runs, gpu-pool, memory-consolidation, prediction, and vision-window

## Schema / bus / API changes

None. No new role, channel, or table.

## Env/config changes

The grant list only. No `.env_example` key. The ceiling stays 23.

## Tests run

`tests/test_d1_swing1_role_sql.py`, `tests/test_check_postgres_table_writers.py`, and `tests/test_check_postgres_live_drift.py`: 64 passed. `scripts/check_postgres_table_writers.py` ok (378 tables with a writer). `scripts/check_host_reach.py` ok, 23 superuser DSN files.

`scripts/check_postgres_live_drift.py` from this worktree, without `--require-sessions`, exit 0:

```text
tables: 412 live, 428 in the registry; roles: 11 live, 11 required, 22 planned
new tables: none
missing tables: none
dropped on purpose and absent: 16
resurrected: none
unknown roles: none
missing roles: none
planned roles not created yet: 22
planned roles already live: none
grants compared: orion_durable_runs, orion_exo_exploration, orion_gpu_pool, orion_hardware_watch, orion_memory_consolidation, orion_prediction, orion_vision_window
missing grants: none
extra grants: none
missing reads: none
wrong login: none
check_postgres_live_drift: ok
```

`--require-sessions` fails only because `orion_exo_exploration` has no session. That was already true. It is not this change.

## Evals run

No eval harness covers this grant list. The behavior under test is the rendered SQL, which the unit tests pin to the registry.

## Docker/build/smoke checks

No image change. The live grants were checked before this pull request: each role could update or read the table it had just been refused, and new rows landed in presence, GPU leases, and the temporal-self state.

## Review findings fixed

- Finding: weight history was given UPDATE, and its SQL only inserts or does nothing on conflict.
  - Fix: revoked live. The grant list and the durable-runs role file are INSERT and SELECT.
  - Evidence: live UPDATE is false and INSERT is true. Drift says extra grants none.
- Finding: five self-monitor reads were refused and were not on the grant list.
  - Fix: SELECT granted live and added to durable-runs reads.
  - Evidence: those five SELECTs are true live. Drift says missing grants none.
- Finding: the scan treated any write privilege as enough for an upsert, and a 900-character window missed a long column list.
  - Fix: the match runs to the next semicolon. A test uses the real personality-disposition upsert, which is longer than 900 characters, plus a synthetic upsert and a SELECT FOR UPDATE that lack UPDATE.
  - Evidence: `test_a_long_upsert_and_a_row_lock_need_update` and `test_app_sql_names_only_tables_the_role_can_use` passed.
- Finding: the report did not carry the drift output.
  - Fix: the exit-0 output is in Tests run.
- Not fixed here: re-running a role file resets the password. issue #5055.
- Not fixed here: the scan still only reads `services/<service>/app`. issue #5056.
- Not fixed here: the role gate does not compare live grants before compose. issue #5057.
- Not fixed here: world settlement does not refuse a memory-confirm loop id. issue #5058.
- Not fixed here: retention does not skip an event an open bet cites. issue #5059.

## Restart required

No. The privileges are already in the database. Merging this does not change a running container.

## Risks / concerns

Do not re-run the role files. Re-running resets the password from the service env file. issue #5055 tracks a grant-only apply. Nothing compares the live password to the env file. Drift's line `wrong login: none` compares a session's application_name to the registry role. It is not a password check.

The missed writes from about 02:35Z to 03:02Z are not filled back in. Orion counted 979 permission-denied lines in that window. That count was not re-counted here.

The scan does not see SQL outside the service app directory. issue #5056. The role gate does not compare live grants before compose. issue #5057. Those two are why a later swing can repeat the gap. The five self-monitor reads are listed by hand until the scan follows imports.

Orion's read role is not given these tables. That stays locked.

The self-monitor row at 03:01Z has 6 source errors and 54 faculties. The row at 04:02Z has 0 source errors and 63 faculties. No code path averages older history rows into the next faculty status. The next evaluation reads the bet tables again. A failed source keeps the held status in the checkpoint carry. The rhythm clock reads only `computed_at` on that table.

issue #4201 and issue #3680 stay open. Swings 2, 3, and 4 are not started.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5053
