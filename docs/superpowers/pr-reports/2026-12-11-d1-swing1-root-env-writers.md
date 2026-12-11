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

After the role SQL is applied and the six services are redeployed, each one logs in as its own role. The compose file no longer copies the root superuser URL. An empty URL stops boot. Durable-runs and the GPU pool no longer run LangGraph's `setup()`, which would try to create tables the role cannot create.

Nothing of that is on the running system yet. The database and `pg_hba` were read and not changed. UNVERIFIED for login, grants, and a new row.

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
- Durable-runs and the GPU pool skip checkpoint setup when `checkpoint_migrations` is already at the library's latest version. The GPU pool skips `CREATE SCHEMA` when `gpu_pool` exists, and skips shed DDL when the table and indexes exist.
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

## Schema / bus / API changes

- Added: nothing on the bus. Six roles exist only as SQL files.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: boot of durable-runs and the GPU pool refuses when checkpoint migrations are missing or behind, instead of creating them.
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
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/test_d1_swing1_role_sql.py tests/test_d1_checkpoint_skip.py tests/test_check_postgres_live_drift.py tests/test_check_postgres_table_writers.py tests/test_d1_exo_role_sql.py -q
72 passed
vision-window tests/test_heartbeat_chassis.py: 3 passed
python3 scripts/check_postgres_table_writers.py  -> ok
python3 scripts/check_host_reach.py              -> ok (23 superuser DSN files)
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

- Severity: high until the SQL is applied. A deploy of this code with the empty new URL fails those six at boot. Running containers are unchanged until recreate.
- Severity: medium. `local all all trust` remains for every user who is not `postgres`. The three replication trust lines remain. The proposal names them and does not close them.
- Severity: low. `MEMORY_CONSOLIDATION_GRAMMAR_DSN` can still be a second URL. The example is empty. The live value was not read.
- Issues opened: none. issue #4833 already tracks the `pg_hba` change.
- Issues closed: none.

## PR link

(filled after `gh pr create`)
