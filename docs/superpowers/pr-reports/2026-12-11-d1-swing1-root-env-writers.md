# D1 swing 1: six root-env writers get their own Postgres roles

## Why this exists

Six busy services never show up in the superuser count, because their env example leaves the database URL empty and the compose file copies the root superuser URL in at start. Durable-runs and the GPU pool are two of them. A green ceiling of zero would still leave those six as the superuser.

## The broader arc

Safe sandbox and mesh least privilege, Swing D, item D1. The design is `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md` and the locked role design `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`. The arc ends when no mesh container has a working superuser login and local `postgres` is `peer`. That is when issue #4201 and issue #3680 can close. This swing does not close them.

## What came before

- PR #4783 built the table-to-writer list and the CI gate.
- PR #4838 moved orion-exo-exploration onto `orion_exo_exploration` and dropped the ceiling from 24 to 23. This swing copies that pattern and does not repeat that service.
- PR #4360 set the ceiling. This swing does not lower it. These six files never contained `postgresql://postgres:`.

## Related tickets

- An allowed Docker exec can still reach the Postgres superuser through env URLs and local trust: issue #4201. This swing prepares six of those URLs. It does not close the issue.
- Orion's turns can reach Postgres as superuser through the docker socket: issue #3680. Same arc, not closed here.
- Local `postgres` should need the OS user `postgres`: issue #4833. The live rules and the proposed lines are in `docs/superpowers/handoffs/2026-12-11-d1-swing1-pg-hba-proposal.md`. Not applied.
- Boot `CREATE TABLE IF NOT EXISTS` fails without CREATE even when the table exists: issue #4795. Durable-runs and the GPU pool now skip a current checkpoint set, and the shed ledger skips objects that already exist.
- The registry should be checked against the live database: issue #4793. Already shipped. This swing does not change that check except to count SELECT on a service's reads list.
- Read-only services get their own role, not `orion_readonly`: issue #4794. Not this swing. The governor stays on `orion_readonly`.

## What this changes

After the role SQL is applied and the six services are redeployed, each one logs in as its own role. The compose file no longer copies the root superuser URL. An empty URL, or a URL with no password, stops boot. Durable-runs and the GPU pool no longer run LangGraph's `setup()`, which would try to create tables the role cannot create.

A merge does not recreate those six while the role is missing or the password is empty. `scripts/safe_docker_build.sh` checks `pg_roles` and the service `.env` before compose. The running container stays up. A REQUIRED-BY header on the role SQL would not do this: the migration gate only reads `services/orion-sql-db/*.sql`, and CREATE ROLE is not an object it can see.

Nothing of the role swap is on the running system yet. The database and `pg_hba` were read and not changed. UNVERIFIED for login, grants, and a new row.

## What this does not do

- It does not apply the role SQL. It does not change `pg_hba`. It does not deploy.
- It does not lower the ceiling. The count stays 23.
- It does not blank the root `.env_example`. That file is the operator superuser, last.
- It does not change `orion_readonly`, the blind-arm views, or `orion_scope`.
- It does not give these roles CREATE on schema `public`.
- Prediction may `SET ROLE orion_readonly` for one finding-bet read. That does not add grants to `orion_readonly`.

## Summary

- Six roles, generated from the registry: `orion_durable_runs`, `orion_gpu_pool`, `orion_hardware_watch`, `orion_memory_consolidation`, `orion_prediction`, `orion_vision_window`.
- Each compose file sets `POSTGRES_URI` from its own `*_PG_DSN`. The example URL has an empty password.
- Durable-runs and the GPU pool skip checkpoint setup only when `checkpoint_migrations` matches the library's latest version. A ledger ahead of the image refuses boot. Those two roles get SELECT on that ledger, not INSERT.
- The six role files grant the reads the app SQL actually names, including the chronicle tables durable-runs selects and the GPU pool's shed ledger.
- `scripts/safe_docker_build.sh` refuses `up` for a service with a hand-applied role file until the role exists and the DSN has a password. Compose has not run, so the old container stays up.
- The ceiling stays 23.

## Outcome moved

The hole the ceiling cannot see is closed in code. A future deploy of these six will not receive the root superuser URL. The running containers still have it until Juniper says yes to the role SQL and the deploy.

## Current architecture

These six left `POSTGRES_URI` empty in `.env_example`. Compose interpolated `${POSTGRES_URI}` from the root env, which is the superuser. Durable-runs called LangGraph `setup()` at boot. The GPU pool ran `CREATE SCHEMA IF NOT EXISTS`. Local `postgres` is still `trust`.

## Architecture touched

- Registry: `config/integration/postgres_table_writers.yaml` (current role, reads, `dsn_from_root_env: false`).
- Role SQL renderer: `orion/postgres/role_sql.py`. Six hand-applied files under `scripts/sql/`.
- Boot skip: `orion/postgres/checkpoint_setup.py`, durable-runs, GPU pool shed ledger.
- DSN helper: `orion/postgres/dsn.py`.
- Drift check now expects SELECT on `reads`.
- No bus channel, no schema registry change, no ceiling change.

## Files changed

- `services/orion-durable-runs/`, `services/orion-gpu-pool/`, `services/orion-hardware-watch/`, `services/orion-memory-consolidation/`, `services/orion-prediction/`, `services/orion-vision-window/`: compose, env example, and the login path.
- `scripts/sql/2026-12-11_create_role_orion_*.sql`: the six role files. Not applied.
- `docs/superpowers/handoffs/2026-12-11-d1-swing1-pg-hba-proposal.md`: the `pg_hba` change to show Juniper. Not applied.
- `scripts/check_postgres_live_drift.py`: SELECT on reads is an expected grant.
- `scripts/check_service_role_ready.py` and `scripts/safe_docker_build.sh`: refuse `up` before compose when the role is missing or the DSN has no password.
- `orion/postgres/sql_grant_scan.py`: app SQL in the six services must name only granted tables.
- `orion/postgres/checkpoint_setup.py`: a ledger ahead of the image refuses boot.

## Schema / bus / API changes

- Added: nothing on the bus. Six roles exist only as SQL files.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: boot of durable-runs and the GPU pool refuses when checkpoint migrations are missing, behind, or ahead of the image, instead of creating them. A deploy of a service with a role file refuses before compose when that role is absent or the DSN has no password.
- Compatibility notes: tables stay owned by `postgres`. Grants are DML only. Shared tables are granted to this role. The other writer stays on the superuser until its own swing.

## Env/config changes

- Added keys: `DURABLE_RUNS_PG_DSN`, `GPU_POOL_PG_DSN`, `HARDWARE_WATCH_PG_DSN`, `MEMORY_CONSOLIDATION_PG_DSN`, `PREDICTION_PG_DSN`, `VISION_WINDOW_PG_DSN`. Example value is `postgresql://orion_<short>:@orion-athena-sql-db:5432/conjourney`.
- Removed keys: `POSTGRES_URI` left the six `.env_example` files where it was an empty `${POSTGRES_URI}`. The live `.env` key was not deleted and was not blanked.
- Renamed keys: none. Compose still injects container `POSTGRES_URI` from the new key.
- `.env_example` updated: yes, six services.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys` for those six, then `--check`. The new keys were added empty. Do not `--force-keys` them.
- skipped keys requiring operator action: write a hex password into each new key before deploy. Do not commit it. `MEMORY_CONSOLIDATION_GRAMMAR_DSN` is still a separate optional URL and was not swapped.

## Tests run

```text
python3 -m pytest tests/test_d1_swing1_role_sql.py tests/test_d1_checkpoint_skip.py tests/test_d1_role_ready.py tests/test_check_postgres_live_drift.py tests/test_check_postgres_table_writers.py tests/test_d1_exo_role_sql.py -q
77 passed, 2 skipped
python3 scripts/check_postgres_table_writers.py  -> ok (378 tables with a writer)
```

## Evals run

```text
No eval harness covers a role grant. The gate is the registry test plus the two check scripts.
Live drift was not run as a pass: the six roles are not created yet, so the check would report them missing. That is the intended alarm until the SQL is applied.
```

## Docker/build/smoke checks

```text
Not deployed. No image build. Live pg_hba and live serial sequences were read only.
```

## Review findings fixed

- Finding: the apply one-liner used `docker exec` as root and `psql -U postgres`. After `peer`, that command fails.
  - Fix: the one-liner is `docker exec -u postgres`, which works under trust and under peer.
  - Evidence: each of the six SQL headers contains `docker exec -u postgres -i`.
- Finding: vision-window's env example still said it pulls the root superuser URL.
  - Fix: that comment now points at `VISION_WINDOW_PG_DSN`.
  - Evidence: `services/orion-vision-window/.env_example`.
- Finding: INSERT into a serial column needs USAGE on the sequence. Live `pg_depend` (2026-12-11) shows five sequences on tables these roles INSERT into.
  - Fix: those five are in the role SQL. SELECT-only tables with sequences were not granted sequence rights.
  - Evidence: `orion/postgres/role_sql.py` `SERIAL_BY_TABLE`, and the sequence lines in the prediction and durable-runs SQL.
- Finding: nothing stopped a merge from recreating the six before the role SQL was applied. A REQUIRED-BY header on those files would not hold `up`.
  - Fix: `scripts/check_service_role_ready.py` runs from `scripts/safe_docker_build.sh` before compose. A missing role or an empty password refuses. The running container stays up.
  - Evidence: `tests/test_d1_role_ready.py`. The shell calls the script only when the file is present and the command is `up`.
- Finding: `public.gpu_pool_orion_shed` was unattributed while the GPU pool inserts it, and the hand-written reads lists missed SQL in the six apps.
  - Fix: the shed table is `orion-gpu-pool`'s, with INSERT, UPDATE, and SELECT. Durable-runs still has SELECT. The other missed reads were added from the app SQL. `orion/postgres/sql_grant_scan.py` fails the swing test if app SQL names a registry table the role cannot use.
  - Evidence: `tests/test_d1_swing1_role_sql.py` `test_app_sql_names_only_tables_the_role_can_use`.
- Finding: `decide(True, 10, 9)` skipped, so a ledger ahead of the image looked current, and the role could INSERT that integer.
  - Fix: ahead refuses. The two ledger grants are SELECT only (`select_only` on the registry entry, so rule 9 does not demand a write).
  - Evidence: `tests/test_d1_checkpoint_skip.py` `test_a_ledger_ahead_of_the_library_is_refused`. A superuser can still insert the integer. The service role cannot.
- Finding: CI's GPU pool scratch database has no `gpu_pool` schema, and boot now refuses to create one. The personality lifespan test starts the prune poller, which rejects a passwordless URL. `orion_scope.grammar_acts` exists in `scripts/sql` and was missing from the sky-trail view list.
  - Fix: the scratch tests create the schema, then call the boot check. The personality lifespan test turns pruning off. `grammar_acts` is in `SCOPED_VIEWS`.
  - Evidence: `services/orion-gpu-pool/tests/test_store_postgres.py`, `services/orion-gpu-pool/tests/test_schema_self_heal_postgres.py`, `services/orion-durable-runs/tests/test_personality_loop.py`, `orion/sky_trail/relations.py`. The view-list comparison matched locally. The Postgres scratch tests were not run here. CI runs them.
- Finding: a library bump recreated durable-runs and the GPU pool, and only then did boot compare the checkpoint ledger. A superuser URL in the service DSN still booted.
  - Fix: the role gate compares the live ledger to `PINNED_CHECKPOINT_LATEST` before compose. Each of the six checks `current_user` at boot and refuses a different login. The finding-bet session name must log in as `orion_prediction`.
  - Evidence: `tests/test_d1_role_ready.py`, `orion/postgres/dsn.py` `require_role`. A live `pg_stat_activity` count after deploy is still UNVERIFIED.

## Restart required

```text
No restart required for this pull request. Do not deploy until Juniper says yes.

When she does, from the clean primary checkout on main, after the password is in each .env and the matching SQL file has been applied:

scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-gpu-pool up -d --build
scripts/safe_docker_build.sh orion-hardware-watch up -d --build
scripts/safe_docker_build.sh orion-memory-consolidation up -d --build
scripts/safe_docker_build.sh orion-prediction up -d --build
scripts/safe_docker_build.sh orion-vision-window up -d --build
```

## Risks / concerns

- Severity: high until the SQL is applied and the passwords are written. A deploy is now refused before compose, so the old containers stay up. A boot with the empty URL still fails if someone overrides the role gate.
- Severity: medium. `local all all trust` remains for every user who is not `postgres`. The three replication trust lines remain. The proposal names them and does not close them.
- Severity: low. `MEMORY_CONSOLIDATION_GRAMMAR_DSN` can still be a second URL. The example is empty. The live value was not read.
- Issues opened: none. issue #4833 already tracks the `pg_hba` change.
- Issues closed: none.

## PR link

(filled after `gh pr create`)
