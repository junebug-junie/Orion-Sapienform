## Why this exists

Almost every Orion service logs into Postgres as the superuser. Any code that can read one service's settings can run any SQL on the whole database. D1 gives each service its own login that can write only its own tables. Before any login changes, we need a true map of which service writes which table. This PR builds that map and a CI check that keeps it true. It changes nothing live.

## The broader arc

The safe-sandbox and mesh least-privilege arc, Swing D, item D1: per-service Postgres roles (docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md; D1 design docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md). The arc ends when no service holds a working superuser login.

## What came before

- D2 (live) added `config/integration/host_reach.yaml` with `superuser_dsn_ceiling: 24`, so the count of service env files holding the superuser login cannot grow.
- The D1 design (2026-12-06, defaults locked by Juniper 2026-12-05) planned patch 1 as inventory plus gate only. This is patch 1.

## Related tickets

- issue #4515: build D1, per-service Postgres roles. This is patch 1 of it.
- issue #4201: the superuser login is reachable over the network with a password from env. D1 is the fix path. This PR does not close it.
- issue #3680: the superuser is reachable through Docker exec. Same path, not closed here.
- issue #4782 (new): 49 tables have no writer in code and 78 more are never written; they need a keep-or-drop decision, not a writer role.

## What this changes

- `config/integration/postgres_table_writers.yaml` lists 424 tables: every migration table, every sql-writer model and every live table (408 live on 2026-12-09: 404 `public`, 4 `gpu_pool`). 373 have a named primary writer, 46 of them shared. 2 are written only by host operator scripts. 49 are unattributed, each with its evidence.
- It classifies the 30 services that hold a Postgres login: 24 writers and 6 read-only. Counts come from the gate's `--report` output.
- `scripts/check_postgres_table_writers.py` fails CI when a new migration table has no writer entry, a table has two primary writers, a registry table is stale, a service dir does not exist, a role name breaks `orion_<service_short>`, a service holding any Postgres login (superuser or not) is not classified, or a writer entry lists no write privilege.
- The gate also counts services that get the superuser login from the root `.env` through compose. The D2 ceiling cannot see those six.

## What this does not do

- No `CREATE ROLE`, no `GRANT`, no env or DSN change, no ceiling change, no live database write.
- It does not drop or clean any table (issue #4782 asks Juniper).
- It does not pick the patch 2 pilot. That is a question for Juniper (below).

## Summary

- New registry `config/integration/postgres_table_writers.yaml`, seeded from migrations, sql-writer models, app-side SQL in each service, and live `pg_stat_user_tables` (read-only).
- New gate `scripts/check_postgres_table_writers.py` with `--report`, `--json`, `--require-base`.
- 35 tests in `tests/test_check_postgres_table_writers.py`.
- CI step in `orion-static-gates`; `make check-postgres-table-writers`.
- Findings file `docs/superpowers/handoffs/2026-12-09-d1-inventory-findings.md`.

## Outcome moved

Before: who writes which table was spread across migration headers, models and ad hoc grep. After: one registry, checked in CI, that the D1 role swaps can be generated from.

## Current architecture

One database `conjourney` on `orion-athena-sql-db`. Every service connection is user `postgres` (`pg_stat_activity` shows only `postgres`). `orion_readonly` is the only limited role. The D2 ceiling counts 24 tracked `.env_example` files with `postgresql://postgres:`.

## Architecture touched

A new registry and a new static CI gate. No service, bus, schema or env change.

## Files changed

- `config/integration/postgres_table_writers.yaml`: the inventory.
- `scripts/check_postgres_table_writers.py`: the gate.
- `tests/test_check_postgres_table_writers.py`: gate tests.
- `.github/workflows/orion-static-gates.yml`, `Makefile`: wiring.
- `docs/superpowers/handoffs/2026-12-09-d1-inventory-findings.md`: findings and pilot advice.
- `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`: one pointer line.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: CI gains one static gate.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
python scripts/check_postgres_table_writers.py --require-base -> ok (373 tables with a writer, 46 shared, 49 unattributed, 30 services)
(After merging main: the gate caught 2 new body-car tables, embodied_action and embodied_body_event, from manual_migration_embodied_body_v1.sql. Both are now listed under orion-sql-writer.)
pytest tests/test_check_postgres_table_writers.py tests/test_agent_contract_docs.py -> 35 passed
python scripts/check_host_reach.py -> ok (24 superuser DSN files)
python scripts/check_cortex_routing.py -> ok
```

## Evals run

```text
None: a static registry and gate. The gate's fixture tests are its check: a new migration table without an entry,
a duplicate primary writer, a stale table, an unknown service, a bad role name, and a deleted entry each fail.
```

## Docker/build/smoke checks

```text
Not applicable: no service change. Live reads were read-only (pg_stat_user_tables, pg_stat_statements, has_table_privilege).
```

## Review findings fixed

- Finding: deleting a registry entry was not caught.
  - Fix: the gate compares with the merge base.
  - Evidence: fixture test.
- Finding: gpu-pool also writes the LangGraph `checkpoint*` tables (it moves them into its own schema at boot).
  - Fix: listed as a second writer.
  - Evidence: `services/orion-gpu-pool/app/store.py` `adopt_public_checkpoints`.
- Finding: the stale-reference check matched comments and schema-less names.
  - Fix: comments ignored; schema required for non-public tables.
  - Evidence: tests.
- Five minor findings fixed (comment and string parsing, headerless migrations, writers with no tables, the root-`.env` census, a git test for the merge-base logic).
- Orion review round 1, item 1: 15 Hub entries for `substrate_mutation_*` listed only SELECT.
  - Fix: Hub is the real writer. Its `SUBSTRATE_MUTATION_STORE` (`services/orion-hub/scripts/api_routes.py:452`) creates the 20 tables at boot and `_persist()` writes every one with INSERT ... ON CONFLICT DO UPDATE. All 19 row tables now list INSERT, UPDATE, SELECT; the active-surface table keeps DELETE. New gate rule 9: every writer entry lists INSERT, UPDATE or DELETE.
  - Evidence: `orion/substrate/mutation_queue.py` `_upsert_sql` and `_ROW_TABLES`; no other service builds the store; live `substrate_mutation_pressure` upd=3774. Rule 9 fixture test.
- Orion review round 1, item 2: the census only saw superuser logins.
  - Fix: rule 8 now covers any Postgres DSN in a service's `.env_example` or compose file. A service whose DSN user is not `postgres` must name it in `current_role`. Added `orion-harness-governor` (read-only, `current_role: orion_readonly`, `reads` list). It was the only service missing. The registry header now says reads are not inventoried and `target_role` is a placeholder.
  - Evidence: census over every `services/*/`; fixture tests for the DSN census, `current_role`, `reads` shape and commented-out DSNs.
- Orion review round 1, item 3: `orion-cortex-exec` lists 5 DSN keys but 1 table.
  - Fix: checked each key in code and wrote a per-key comment. Only the felt-state / endogenous-runtime DSN writes, and only `attention_salience_trace` (already listed). `ORION_ACTION_OUTCOME_DB_URL` reads `action_outcomes`. `ORION_AUTONOMY_STATE_DB_URL` is unused: nothing calls `orion/autonomy/state_store.py`.
  - Evidence: grep of INSERT/UPDATE/DELETE across `services/orion-cortex-exec/app` and the shared readers.
- Orion review round 1, item 4: counts and the "since stats began" wording.
  - Fix: findings doc uses 373 and names `--report` as the source of truth; `meta.live_census` is 408 with its schemas; new "Stats window" section (stats_reset NULL, postmaster up 2026-12-04 06:09Z, crash resets, `chat_history_log` 1,681 rows vs 418 inserts).
  - Evidence: read-only SELECTs on `pg_class`, `pg_stat_database`, `pg_stat_user_tables`.
- Orion review round 1, item 5: open design points.
  - Fix: findings doc section "Open design points from Orion's review": analytics roles, the shared `orion_readonly` concern, default privileges, boot DDL.
  - Evidence: live `pg_roles` and `pg_default_acl` (schema `analytics`, role `orion_analytics_transformer`).

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium (for the next patch, not this one)
- Concern: six writers (`orion-durable-runs`, `orion-gpu-pool`, `orion-hardware-watch`, `orion-memory-consolidation`, `orion-prediction`, `orion-vision-window`) get the superuser login from the root `.env`. The D2 ceiling misses them, so ceiling 0 alone would not close issue #4201.
- Mitigation: the registry marks them `dsn_from_root_env: true` and the new gate counts them.
- Concern: 11 services run `CREATE TABLE IF NOT EXISTS` at boot (93 table entries). A limited role may fail that on Postgres 15 even when the table exists. UNVERIFIED.
- Mitigation: test once with the pilot role before any swap; the house rule is to skip satisfied DDL.
- Concern: the stale check matches a table name as a word; it does not prove the line writes the table.
- Concern: after merge, every open PR that adds a table fails this gate until it adds one registry line. That is the point of rule 1. The failure text names the file and the shape. It already happened once here: main's body-car tables.
- Decision for Juniper: the patch 2 pilot. The spec picked `orion-recall`. The inventory suggests `orion-exo-exploration` first: it reads and writes only its own 4 tables and nothing depends on it. Recall reads 3 tables `orion_readonly` cannot read, alters its table at boot, and sits on the chat path.
- Concern: `ORION_AUTONOMY_STATE_DB_URL` in `services/orion-cortex-exec/.env_example` holds a superuser URL that no code reads. Left in place (env change is out of scope here); it still counts toward the ceiling.
- Issues opened: issue #4796 (dead superuser key ORION_AUTONOMY_STATE_DB_URL in cortex-exec), issue #4782; issue #4793 (live roles vs registry drift); issue #4794 (per-service read roles, not `orion_readonly`); issue #4795 (boot DDL skips satisfied statements before each swap). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4783

🤖 Generated with [Claude Code](https://claude.com/claude-code)
