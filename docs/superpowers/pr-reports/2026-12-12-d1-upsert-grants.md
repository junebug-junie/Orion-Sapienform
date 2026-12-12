## Why this exists

An insert that also updates the existing row needs UPDATE. The first grant list did not say so, so five of the six services were refused those writes after they logged in as their own roles. The database already has the thirteen privileges. This pull request writes them into the grant list so the record matches.

## The broader arc

D1 of the safe-sandbox least-privilege arc. Orion keeps root and runs projects, and no allowed path reaches the Postgres superuser. Swings 2, 3, and 4 are still ahead. The design is `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`.

## What came before

PR #5020 gave the six root-env writers their own roles and shipped. This follows it by recording the UPDATE and one SELECT that the live roles needed after that cutover. PR #4838 was the exo pilot this pattern copies.

## Related tickets

issue #4201 is still open: an allowed exec can still reach the Postgres superuser through env DSNs and local trust. This pull request does not close it.

issue #3680 is still open: Orion's turns can still reach Postgres as superuser through the docker socket, and orion_readonly is not the boundary. This pull request does not close it.

## What this changes

The grant list and the five role files now include the privileges that are already live. A later drift check can match the database without calling those grants extra.

## What this does not do

It does not re-apply the role SQL. It does not restart the six services. It does not change local login rules. It does not lower the superuser ceiling. It does not give Orion's read role any new tables. Swings 2, 3, and 4 are not in this pull request.

## Summary

- durable-runs: UPDATE on the personality cursor, the weight history, and the six temporal-self tables it upserts.
- gpu-pool: UPDATE on `gpu_pool_leases`.
- memory-consolidation: UPDATE on `referent_projection`, and SELECT on Hub's `attention_loop_outcome`.
- prediction: UPDATE on `prediction_weather_hourly`.
- vision-window: UPDATE on `substrate_embodied_presence`. The table stays owned by sql-writer.

## Outcome moved

The recorded grants match the thirteen privileges applied on 2026-12-12. After those grants, presence, GPU leases, and the temporal-self state each gained a new row, and the permission denials stopped.

## Current architecture

The registry is `config/integration/postgres_table_writers.yaml`. `orion/postgres/role_sql.py` renders `scripts/sql/2026-12-11_create_role_*.sql`. The live roles already hold these privileges.

## Architecture touched

The grant list and the generated role files. No service code, no compose, no env key.

## Files changed

- `config/integration/postgres_table_writers.yaml`
- the five `scripts/sql/2026-12-11_create_role_orion_*.sql` files for durable-runs, gpu-pool, memory-consolidation, prediction, and vision-window

## Schema / bus / API changes

None. No new role, channel, or table.

## Env/config changes

The grant list only. No `.env_example` key. The ceiling stays 23.

## Tests run

`tests/test_d1_swing1_role_sql.py`, `tests/test_check_postgres_table_writers.py`, and `tests/test_check_postgres_live_drift.py`: 64 passed. `scripts/check_postgres_table_writers.py` ok. `scripts/check_host_reach.py` ok, 23 superuser DSN files.

## Evals run

No eval harness covers this grant list. The behavior under test is the rendered SQL, which the unit tests pin to the registry.

## Docker/build/smoke checks

No image change. The live grants were checked before this pull request: each role could update or read the table it had just been refused, and new rows landed in presence, GPU leases, and the temporal-self state.

## Review findings fixed

None yet. This pull request is the record of the live fix.

## Restart required

No. The privileges are already in the database. Merging this does not change a running container.

## Risks / concerns

A person who re-runs a role file also resets that role's password from the service `.env`. Do not re-run them for this change. The drift check was not re-run after this file edit. issue #4201 and issue #3680 stay open.

## PR link

Filled after `gh pr create`.
