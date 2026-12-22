## Why this exists

The last three running database-writing services (`orion-topic-foundry`, `orion-sql-writer`, and `orion-hub`) still ship a Postgres superuser URL in their `.env_example` files and connect as `postgres`. If any code path in those three services—or anything that reads their environment—runs arbitrary SQL over TCP, Postgres allows full superuser writes across the entire mesh database. This pull request moves all three services onto their own least-privilege Postgres roles (`orion_topic_foundry`, `orion_sql_writer`, and `orion_hub`), finishes the serial/identity sequence grant census, guards the remaining boot-time DDL paths so limited roles do not fail on startup, and lowers `superuser_dsn_ceiling` from 4 to 1 so only the host-side root `.env_example` remains.

## The broader arc

This completes the repo-side role swaps of **D1: Per-service Postgres roles** (`docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`), part of the safe-sandbox and mesh least-privilege design (`docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`, Swing D item D1). The arc removes Postgres superuser credentials from every running mesh container while leaving table ownership and host-side migration tooling on `postgres`, closing the TCP superuser blast-radius hole tracked in issue #4201 and issue #3680 once the roles are applied and containers redeployed (with `pg_hba` peer auth tracked separately in issue #4833).

## What came before

- PR #4783 (D1 Patch 1) introduced the table-to-writer registry (`config/integration/postgres_table_writers.yaml`) and CI gate (`scripts/check_postgres_table_writers.py`).
- PR #4838 (D1 Patch 2) piloted per-service roles on `orion-exo-exploration` and lowered `superuser_dsn_ceiling` from 24 to 23.
- PR #5020 (D1 Swing 1) stopped six writers from copying the root superuser URL into `POSTGRES_URI`.
- PR #5396 (D1 Swing 2) moved five read-only services (`orion-actions`, `orion-equilibrium-service`, `orion-pageindex`, `orion-state-service`, `orion-world-pulse`) onto `SELECT`-only roles and lowered the ceiling to 18.
- PR #5480 (D1 Swing 3) and PR #5520 (Swing 3 follow-ups) moved fourteen ordinary writers onto their own Postgres roles, added `to_regclass` boot-DDL skips, added the `CREATE TABLE` serial-sequence test, and lowered the ceiling to 4, leaving only `orion-topic-foundry`, `orion-sql-writer`, `orion-hub`, and the root `.env_example`.

## Related tickets

- Swing 4 role SQL must grant `USAGE, SELECT` on the live serial/identity sequences for `orion-sql-writer` and `orion-hub` insert targets so inserts do not fail with permission denied on sequences: Fixes #5489.
- Allowed container exec or env inspection can still reach the Postgres superuser over TCP while services carry superuser DSNs (stays open until Swing 4 roles are applied, containers redeployed, and `pg_hba` peer auth lands): issue #4201.
- Orion's turns reaching Postgres as superuser through container credentials breaks the `orion_readonly` boundary (stays open alongside issue #4201 until live swaps finish): issue #3680.
- Separate bug spotted in live Postgres logs while preparing this swing (filed, not altered in this PR): `orion_cortex_exec` is hitting `permission denied` on six `felt_state_reader.py` tables because dynamic `f"FROM {lane.table}"` queries were missed in Swing 3: issue #5539.

## What this changes

Once Juniper approves creating the three roles, writing their local `.env` passwords, applying the three role SQL files, and redeploying the three services, every service container in the mesh will connect to Postgres as its own scoped `orion_<service>` role with no superuser privilege and no `CREATE` privilege on `public`. The repo-side `superuser_dsn_ceiling` gate drops from 4 to 1 so CI immediately blocks any new service `.env_example` from reintroducing a `postgresql://postgres:` URL. The static SQL grant scanner (`orion/postgres/sql_grant_scan.py` + `orion/postgres/code_reach.py`) now also scans `services/orion-hub/scripts/` (where Hub's runtime lives) and stops misclassifying bare English `"into <table>"` prose as `INSERT`. Not verified on the running system yet because the three roles have not been created or applied live and no containers were restarted.

## What this does not do

- Does not create the three Postgres roles, write passwords to live `.env` files, apply any SQL to the live database, or deploy/restart any running service.
- Does not remove `postgresql://postgres:` from the root `.env_example` (host-side migration and drift tooling stays at ceiling 1).
- Does not change `pg_hba` authentication (tracked separately in issue #4833) and does not close issue #4201 or issue #3680 on merge.
- Does not touch `orion-cortex-exec`'s grants (tracked separately in issue #5539 so this PR stays scoped to Swing 4).

## Summary

- Rendered hand-applied role SQL for the last three service writers: `scripts/sql/2026-12-11_create_role_orion_topic_foundry.sql`, `scripts/sql/2026-12-11_create_role_orion_sql_writer.sql`, and `scripts/sql/2026-12-11_create_role_orion_hub.sql`, with all 18 newly censused live `pg_depend` serial/identity sequences added to `SERIAL_BY_TABLE` in `orion/postgres/role_sql.py` (Fixes #5489).
- Updated `config/integration/postgres_table_writers.yaml` for `orion-topic-foundry`, `orion-sql-writer`, and `orion-hub` (scoped roles, `superuser_dsn: false`, static-scan write/read privileges, plus dynamic/ORM/manifest tables for `topic_foundry_datasets.source_table`, `felt_state_reader.py`, `instruments.yaml`, `orion/grammar/query.py`, and SQLAlchemy ORM/f-string pruners in `orion-sql-writer`).
- Guarded all eight remaining boot-DDL paths with `to_regclass` checks that emit `boot_ddl_skipped store=<name> reason=objects_present` when objects already exist (`orion-topic-foundry` repository, `orion-sql-writer` `Base.metadata.create_all`, `orion/autonomy/world_episodes.py`, `services/orion-hub/scripts/retro_memory_export.py`, and `orion/substrate/{mutation_queue,policy_profiles,review_queue,review_telemetry}.py`).
- Updated `.env_example`, `docker-compose.yml`, and settings defaults for `orion-topic-foundry` (`TOPIC_FOUNDRY_SERVICE_PG_DSN` so live `TOPIC_FOUNDRY_PG_DSN` is not overwritten before swap), `orion-sql-writer` (`SQL_WRITER_PG_DSN`), and `orion-hub` (`HUB_PG_DSN` on `127.0.0.1:55432` for `network_mode: host`), and lowered `superuser_dsn_ceiling.count` from 4 to 1 in `config/integration/host_reach.yaml`.
- Extended `CodeReach` (`SERVICE_EXTRA_PACKAGES = {"orion-hub": ("scripts",)}`) and tightened `sql_grant_scan._INTRO` (`insert\s+into` instead of bare `into`), added `tests/test_d1_swing4_role_sql.py` and `tests/test_d1_swing4_boot_ddl.py`, updated `tests/test_d1_swing3_role_sql.py` and `tests/test_sql_grant_scan.py`, and wired the new tests into `.github/workflows/orion-static-gates.yml`.

## Outcome moved

- `superuser_dsn_ceiling.count`: 4 -> 1 (only root `.env_example` remains; 0 service `.env_example` files carry `postgresql://postgres:`).
- Service writer roles with static SQL grant scan coverage + rendered role SQL: 28 -> 31 (100% of registered services).
- Live `pg_depend` serial/identity sequence census coverage in `SERIAL_BY_TABLE`: 6 -> 24 (all 16 active Swing 4 sequences granted, plus the 2 unattributed serial tables recorded for future promotion).

## Current architecture

Before this PR, `orion-topic-foundry`, `orion-sql-writer`, and `orion-hub` shipped `postgresql://postgres:` in their `.env_example` files and compose defaults (`superuser_dsn_ceiling.count: 4`), had no `scripts/sql/*_create_role_*.sql` files, ran unguarded `CREATE TABLE IF NOT EXISTS` / `Base.metadata.create_all` at startup (which fails under Postgres roles without `CREATE` on schema `public`), and `orion-hub`'s `scripts/` package was invisible to `orion/postgres/code_reach.py`.

## Architecture touched

- `orion/postgres/{code_reach,sql_grant_scan,role_sql}.py`
- `config/integration/{postgres_table_writers,host_reach}.yaml`
- `scripts/sql/2026-12-11_create_role_orion_{topic_foundry,sql_writer,hub}.sql`
- `services/orion-topic-foundry/{.env_example,docker-compose.yml,app/settings.py,app/storage/repository.py,tests/test_startup_ddl_lock.py}`
- `services/orion-sql-writer/{.env_example,docker-compose.yml,app/settings.py,app/main.py}`
- `services/orion-hub/{.env_example,docker-compose.yml,scripts/retro_memory_export.py,scripts/reading_reread_backfill.py}`
- `orion/autonomy/world_episodes.py` and `orion/substrate/{mutation_queue,policy_profiles,review_queue,review_telemetry}.py`
- `.github/workflows/orion-static-gates.yml` and D1 spec/tests

## Files changed

- `orion/postgres/code_reach.py`: scan `services/orion-hub/scripts/` via `SERVICE_EXTRA_PACKAGES`.
- `orion/postgres/sql_grant_scan.py`: match `insert\s+into` instead of bare `into` so prose does not register as `INSERT`.
- `orion/postgres/role_sql.py`: add 18 serial/identity sequences to `SERIAL_BY_TABLE` (issue #5489), add `TOPIC_FOUNDRY_SERVICE_PG_DSN` override, add `SWING4_SERVICES` and Swing 4 header branch.
- `config/integration/postgres_table_writers.yaml`: set `current_role`, `superuser_dsn: false`, `dsn_env_keys`, static + dynamic/ORM/manifest `reads` and `UPDATE`/`DELETE` privileges for `orion-topic-foundry`, `orion-sql-writer`, and `orion-hub`; update `operator_superuser_env` reason.
- `config/integration/host_reach.yaml`: lower `superuser_dsn_ceiling.count` from `4` to `1`.
- `scripts/sql/2026-12-11_create_role_orion_{topic_foundry,sql_writer,hub}.sql`: rendered hand-applied role SQL files.
- `services/orion-topic-foundry/{.env_example,docker-compose.yml,app/settings.py,app/storage/repository.py,tests/test_startup_ddl_lock.py}`: `TOPIC_FOUNDRY_SERVICE_PG_DSN`, compose mapping for both services, non-superuser default, `to_regclass` boot-DDL skip + test.
- `services/orion-sql-writer/{.env_example,docker-compose.yml,app/settings.py,app/main.py}`: `SQL_WRITER_PG_DSN`, compose mapping, non-superuser default (`orion_sql_writer`), `_needs_create_all(engine)` `to_regclass` guard before `Base.metadata.create_all`.
- `services/orion-hub/{.env_example,docker-compose.yml,scripts/retro_memory_export.py,scripts/reading_reread_backfill.py}`: `HUB_PG_DSN` (`127.0.0.1:55432`), compose mappings for `hub-app` and `hub-retro-gateway`, `to_regclass` guard in `retro_memory_export.py`, removed superuser fallback in `reading_reread_backfill.py`.
- `orion/autonomy/world_episodes.py`, `orion/substrate/{mutation_queue,policy_profiles,review_queue,review_telemetry}.py`: `to_regclass` boot-DDL guards with `boot_ddl_skipped` logs.
- `tests/test_d1_swing4_role_sql.py`, `tests/test_d1_swing4_boot_ddl.py`, `tests/test_d1_swing3_role_sql.py`, `tests/test_sql_grant_scan.py`: Swing 4 pins, boot-DDL skip/create tests (working with drivers absent in CI), relaxed Swing 3 ceiling assertion, scanner regression tests.
- `.github/workflows/orion-static-gates.yml`: run `tests/test_d1_swing4_role_sql.py` and `tests/test_d1_swing4_boot_ddl.py` in the Postgres table-writer gate.
- `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`: Swing 4 status paragraph.
- `docs/superpowers/pr-reports/2026-12-20-d1-swing4-writers.md`: this PR report.

## Schema / bus / API changes

- Added: none on the bus or database schema. Three hand-applied role SQL files added under `scripts/sql/`.
- Removed: none.
- Renamed: none.
- Behavior changed: once deployed, `orion-topic-foundry`, `orion-sql-writer`, and `orion-hub` skip boot-time `CREATE TABLE`/`CREATE INDEX` when all expected Postgres relations already exist (`boot_ddl_skipped store=<name> reason=objects_present`), and `scripts/safe_docker_build.sh` will refuse `up` until each service's role exists with all required table and sequence grants and a non-empty password in `.env`.
- Compatibility notes: tables remain owned by `postgres`; `sql-writer`'s 132 `GuardedDDL` statements and all 132 SQLAlchemy model tables were verified present live on `conjourney` (read-only check on 2026-12-20: 0 unsatisfied).

## Env/config changes

- Added keys: `TOPIC_FOUNDRY_SERVICE_PG_DSN` (`services/orion-topic-foundry/.env_example`), `SQL_WRITER_PG_DSN` (`services/orion-sql-writer/.env_example`), `HUB_PG_DSN` (`services/orion-hub/.env_example`).
- Removed keys: removed `postgresql://postgres:` defaults from `services/orion-topic-foundry/.env_example`, `services/orion-sql-writer/.env_example`, and `services/orion-hub/.env_example`. Compose maps the new role DSN keys into every DB env var the containers read, with no `${POSTGRES_URI}` superuser fallback.
- Renamed keys: none (`TOPIC_FOUNDRY_SERVICE_PG_DSN` is a distinct key so live `TOPIC_FOUNDRY_PG_DSN` is never overwritten before swap).
- `.env_example` updated: yes, all three services.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: deferred until Juniper approves role creation and live swap (intentionally not touching live `.env` files or passwords before approval).
- skipped keys requiring operator action: `TOPIC_FOUNDRY_SERVICE_PG_DSN`, `SQL_WRITER_PG_DSN`, `HUB_PG_DSN` require 48-char hex passwords written into live `.env` before applying command 2 in each role SQL header and redeploying.

## Tests run

```text
python3 scripts/check_postgres_table_writers.py --require-base
-> check_postgres_table_writers: ok (403 tables with a writer, 52 shared, 48 unattributed, 31 services; merge base 65383f0a52)

python3 scripts/check_host_reach.py --require-base
-> check_host_reach: ok (139 compose services, 34 reach the host, all registered; 1 superuser DSN files; merge base 65383f0a52)

python3 scripts/check_control_surface_store_parity.py
-> check_control_surface_store_parity: 3 service(s) checked, all configured

python3 scripts/check_env_key_single_source.py
-> OK: 7 owned env key(s), no drifted copies; 6 module-owned line(s), no copies.

python3 scripts/check_service_hostname_refs.py
-> check_service_hostname_refs: OK -- no directory-name-as-hostname references found.

/mnt/scripts/Orion-Sapienform/.venv/bin/pytest -q \
  tests/test_check_postgres_table_writers.py \
  tests/test_check_postgres_live_drift.py \
  tests/test_d1_exo_role_sql.py \
  tests/test_d1_swing1_role_sql.py \
  tests/test_d1_swing2_role_sql.py \
  tests/test_d1_swing3_role_sql.py \
  tests/test_d1_swing3_boot_ddl.py \
  tests/test_d1_swing4_role_sql.py \
  tests/test_d1_swing4_boot_ddl.py \
  tests/test_d1_role_ready.py \
  tests/test_sql_grant_scan.py \
  tests/test_pg_scram_verifier.py \
  tests/test_check_host_reach.py \
  orion/substrate/tests/test_mutation_store_short_transactions.py
-> 278 passed in 115.48s

PYTHONPATH=services/orion-hub /mnt/scripts/Orion-Sapienform/.venv/bin/pytest -q \
  services/orion-hub/tests/test_retro_memory_export.py
-> 27 passed in 0.45s

PYTHONPATH=services/orion-topic-foundry /mnt/scripts/Orion-Sapienform/.venv/bin/pytest -q \
  services/orion-topic-foundry/tests/test_startup_ddl_lock.py
-> 4 passed in 0.17s

Boot DDL test suite with sqlalchemy, asyncpg, psycopg2 blocked (simulating orion-static-gates CI):
-> 14 passed in 0.64s
```

## Evals run

```text
No eval harness covers Postgres role SQL or boot-DDL guards; covered by deterministic static gates, role-SQL/sequence tests, SQL grant scan across all 31 services, and boot-DDL skip/create unit tests.
```

## Docker/build/smoke checks

```text
Not deployed and no roles applied live (UNVERIFIED live until Juniper approves role creation, password sync, and service redeploys).
Read-only live checks on conjourney (2026-12-20):
- 132/132 sql-writer GuardedDDL statements satisfied; 132/132 Base.metadata.tables exist live.
- All 13 topic_foundry_* tables, retro_play_sessions, substrate_world_action_episodes, 20 substrate_mutation_*, 3 substrate_policy_*, substrate_review_queue_item, and substrate_review_telemetry exist live.
- All 21 orion_scope.* views in orion/sky_trail/relations.py::SCOPED_VIEWS exist live in pg_views.
- Live pg_depend census found all 18 new serial/identity sequences added to SERIAL_BY_TABLE (15 sql-writer, 1 hub, 2 unattributed).
```

## Review findings fixed

- **MUST-FIX #1 (unit test fakes broken by `to_regclass`):** Updated `_FakeConn`/`_FakeResult` in `orion/substrate/tests/test_mutation_store_short_transactions.py` and `_Conn.fetchval` in `services/orion-hub/tests/test_retro_memory_export.py` to handle `to_regclass` probes; verified all 278 + 27 tests pass.
- **MUST-FIX #2 (`orion_hub` missing `orion_scope` schema usage and 21 `orion_scope.*` view reads):** Confirmed all 21 views in `orion/sky_trail/relations.py::SCOPED_VIEWS` live in `pg_views`, added them to `services.orion-hub.reads`, re-rendered `2026-12-11_create_role_orion_hub.sql` (now emits `GRANT USAGE ON SCHEMA orion_scope TO orion_hub;` and `GRANT SELECT` on all 21 views), and pinned them in `tests/test_d1_swing4_role_sql.py`.
- **MUST-FIX #3 (`orion_sql_writer` missing `SELECT, UPDATE` on `public.substrate_world_action_episodes`):** Added `orion-sql-writer` (`[UPDATE, SELECT]`, `orion/autonomy/world_episodes.py`) to `shared_writers`, re-rendered `2026-12-11_create_role_orion_sql_writer.sql`, and pinned it in `tests/test_d1_swing4_role_sql.py`.
- **MUST-FIX #4 (`orion_hub` missing 6 dynamic `public.*` table reads):** Added `chat_stance_belief_log`, `self_knowledge_items`, `substrate_node_biometrics_projection`, `substrate_node_signal_history`, `substrate_reverie_chain`, and `substrate_reverie_thought` to `services.orion-hub.reads`, re-rendered `2026-12-11_create_role_orion_hub.sql`, and pinned them in `tests/test_d1_swing4_role_sql.py`.
- **SHOULD-FIX #5 (PR report accuracy):** Corrected historical PR numbers in `## What came before` (`#4783`, `#4838`, `#5020`, `#5396`, `#5480`, `#5520`) and recorded real test counts.
- **SHOULD-FIX #6 (`topic-foundry` missing `lock_timeout` on `CREATE TABLE` branch + shallow `sql-writer` boot-DDL test):** Added `SET LOCAL lock_timeout` to the `CREATE TABLE` branch in `services/orion-topic-foundry/app/storage/repository.py`, added skip/create tests in `test_startup_ddl_lock.py`, and replaced the grep assertion in `tests/test_d1_swing4_boot_ddl.py` with direct runtime tests of `sql-writer`'s `_needs_create_all`.
- **SHOULD-FIX #7 (SQLite dialect safety):** Guarded `to_regclass` probes in `orion/substrate/{mutation_queue,policy_profiles,review_queue,review_telemetry}.py` so non-Postgres dialects fall through to standard `CREATE TABLE IF NOT EXISTS`.
- **NIT #8 (stale compose comment):** Updated the comment on `services/orion-hub/docker-compose.yml` to reflect `HUB_PG_DSN`.
- **CI & Orion Round 1 fixes:**
  - Removed stale `RECALL_PG_DSN` exemption from `HOST_SPECIFIC_EXAMPLE_KEYS["orion-hub"]` in `scripts/check_settings_defaults.py` (`Static repo gates`).
  - Updated `orion/dig/tests/test_project.py::test_readonly_grant_does_not_authorize_the_step_close` for `HUB_PG_DSN` (`Dig kit`).
  - Updated `tests/test_d1_role_sql_postgres.py` to create `SCHEMA orion_scope`, create `orion_scope.*` views, and test revoking all non-`public` schema grants (`apply` Postgres test).
  - Hardened all three Swing 4 compose files with fail-closed `${KEY:?...}` syntax (verified with `docker compose --env-file /dev/null config`) so even a manual `docker compose up` refuses to start with an unset role DSN.
  - Updated `services/orion-hub/scripts/reading_reread_backfill.py::resolve_dsn` to resolve `HUB_PG_DSN` first, with a unit test in `tests/test_d1_swing4_role_sql.py`.
- **Orion Round 2 fixes:**
  - Extracted `_missing_model_tables(bind)` and `_ensure_base_schema(bind)` in `services/orion-sql-writer/app/main.py` so missing Postgres tables log `boot_ddl_missing store=sql_writer_create_all missing_tables=<names>` and re-raise `42501` (`InsufficientPrivilege` / permission denied) instead of swallowing it into a warning; tested in `tests/test_d1_swing4_boot_ddl.py`.
  - Documented the pre-swap read-only dry-run gate, live `pg_hba_file_rules` / `pg_stat_activity` evidence, and rollback/ceiling playbook below.
- **Orion Round 3 notes & follow-up:**
  - Filed issue #5573 (`follow-up`, `area:infra`) to add a scripted live-role TCP read probe (`--probe-reads`) to `scripts/check_service_role_ready.py` across all three Swing 4 roles (and earlier D1 roles).
  - Documented below why `restart: unless-stopped` cannot boot an old image on a new role DSN during the swap window and why `services/*/evals/` stays intentionally outside `CodeReach` across all 31 services.

## Restart required

```text
No restart performed by this PR. After merge and Juniper's approval:
1. Sync new empty-password DSN keys into services/{orion-topic-foundry,orion-sql-writer,orion-hub}/.env (without --force-keys) and write 48-char hex passwords into TOPIC_FOUNDRY_SERVICE_PG_DSN, SQL_WRITER_PG_DSN, HUB_PG_DSN.
   (Safety note: existing running containers hold their original Config.Env from creation time and the pre-Swing-4 compose files never read HUB_PG_DSN, SQL_WRITER_PG_DSN, or TOPIC_FOUNDRY_SERVICE_PG_DSN, so `restart: unless-stopped` on an OOM/crash/reboot cannot start an old image with a new role DSN.)
2. Run command 2 from the header of each role SQL file to create orion_topic_foundry, orion_sql_writer, and orion_hub with SCRAM-SHA-256 verifiers and grants.
3. Pre-swap dry-run gate (before touching running containers):
   - Run scripts/check_service_role_ready.py --service <svc> for all three services (exits 0).
   - Run read-only TCP `SELECT 1 FROM <rel> LIMIT 1` probes as each of the three new roles (orion_hub, orion_sql_writer, orion_topic_foundry) — including all 21 orion_scope.* views, biometrics/lattice/felt-state/grammar tables for Hub — requiring zero 42501 errors before swapping containers (scripting this into check_service_role_ready.py is tracked in issue #5573).
4. Redeploy each service in a single action with `scripts/safe_docker_build.sh <service> up -d --build` (after ORION_DEPLOY_ASK approval) so image rebuild, role-ready gate, and container recreation happen together; then verify pg_stat_activity usename census and zero 42501s in Postgres/service logs.

Eval boundary:
- `services/*/evals/**` (including `services/orion-hub/evals/run_outreach_pass_spacing_replay.py`, which reads `public.chat_message`) is intentionally excluded from `CodeReach` across all 31 services because eval scripts are host/operator-run with `--dsn` rather than imported by container runtime code, keeping service roles strictly least-privilege.

Rollback playbook:
- Single missed grant: add the grant to config/integration/postgres_table_writers.yaml, re-render the role SQL, and apply command 1 (grants-only SQL). This fixes access immediately without changing passwords, restarting containers, or touching superuser_dsn_ceiling.
- Emergency full rollback to superuser: temporarily restoring a superuser DSN in live .env requires `ORION_ALLOW_ROLE_NOT_READY=1` on safe_docker_build.sh (never silent). Because `superuser_dsn_ceiling` checks tracked `*.env_example` files rather than live `.env`, any rollback left in place beyond incident recovery must open a PR updating the service's `.env_example`/registry entry and raising `superuser_dsn_ceiling` with a new `decided_on` entry so repo and live stay aligned.
```

## Risks / concerns

- Severity: medium
- Concern: `orion-hub` and `orion-sql-writer` have dynamic/ORM SQL paths outside literal strings that `sql_grant_scan.py` cannot inspect statically. If any dynamic path references an unlisted table or privilege, the limited role will receive `42501 permission denied` after swap (as happened on `orion_cortex_exec` in issue #5539).
- Mitigation: Audited all ORM `.delete()`/`replace_degraded_structure_row` sites, `PARTS_PRUNE_SQLS`, `grammar_truth.py` retention tables, `topic_foundry_datasets.source_table` rows, `felt_state_reader.py` lanes, `instruments.yaml` tables, and `orion/grammar/query.py` ORM models, and pinned them in `tests/test_d1_swing4_role_sql.py`. After swap, watch `docker logs orion-athena-sql-db` for any `permission denied` lines; re-running grants-only SQL fixes a missing grant without touching passwords.
- Issues opened during this work: issue #5539 (`orion_cortex_exec` missing `SELECT` on 6 `felt_state_reader.py` tables).
- Issues closed on merge: Fixes #5489.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5557
