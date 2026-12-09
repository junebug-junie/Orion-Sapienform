# D1 patch 1: who writes which Postgres table (findings, 2026-12-09)

Spec: `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`.
Registry: `config/integration/postgres_table_writers.yaml`. Gate: `scripts/check_postgres_table_writers.py`
(`--report` prints the full inventory).

## Counts

- 422 tables in the inventory: every table a migration creates, every sql-writer model, and every table in
  the live database (406 live tables on `orion-athena-sql-db`, database `conjourney`).
- 371 tables have a named primary writer service. 46 of them also have other writers ("shared").
- 2 tables are written only by an operator script on the host (`operator_writes`).
- 49 tables have no writer anywhere in the code (`unattributed`). Each entry says what was searched and
  what the live database showed. 31 of them have had no writes since the server's stats began, and 16 do not
  exist in the live database at all (their migration was never applied).
- 29 services are in the registry: 24 writers and 5 read-only services.
- The 24 files under the superuser ceiling (`superuser_dsn_ceiling.count: 24` in `host_reach.yaml`) are
  the root `.env_example` (operator tooling) plus 23 services: 18 writers and 5 read-only.
  The read-only five are `orion-actions`, `orion-equilibrium-service`, `orion-pageindex`,
  `orion-state-service` and `orion-world-pulse`. They need `orion_readonly` (or a few SELECT grants), not a
  writer role.

## Surprises from live data

1. **Six writers run as superuser but are not counted by the ceiling.** `orion-durable-runs`,
   `orion-gpu-pool`, `orion-hardware-watch`, `orion-memory-consolidation`, `orion-prediction` and
   `orion-vision-window` leave `POSTGRES_URI` empty in their own `.env_example`. Their compose files fill it
   from the root `.env`, which holds the superuser URL. The ceiling only reads service `.env_example` files,
   so it misses them. `orion-durable-runs` (36 tables) and `orion-gpu-pool` are among the busiest writers.
   The registry marks them `dsn_from_root_env: true`. Reaching ceiling 0 does not close issue #4201 until
   these six move too.
2. **Many services create their own tables at boot.** 11 services run `CREATE TABLE IF NOT EXISTS` for 93
   table entries (Hub 30, sql-writer 26, topic-foundry 13, LangGraph's checkpoint tables in durable-runs and
   gpu-pool, and others; `boot_ddl: true` in the registry).
   On Postgres 15 a role without CREATE on schema `public` may fail that statement even when the table
   already exists. UNVERIFIED: test it once with the pilot role before the swap. The safe fix is the house
   rule "boot DDL must skip satisfied statements" (check `to_regclass` first).
3. **Shared tables are mostly shared Python modules.** 46 tables have more than one writer. Most come from
   one `orion/` module imported by two services (memory cards: cortex-orch and Hub; crystallizations: Hub
   and memory-crystallizer; episode memory: durable-runs and memory-consolidation). One is a cross-schema
   move: gpu-pool copies durable-runs' LangGraph tables from `public` into its `gpu_pool` schema at boot and
   deletes the originals (`adopt_public_checkpoints` in `services/orion-gpu-pool/app/store.py`). Each shared
   writer will need its own GRANT on the same table.
4. **Dead tables.** 78 tables with a named writer had no writes since stats began, and most unattributed
   tables are empty. `field_channel_anomaly_score` (71,885 rows) lost its writer when the mood-arc encoder
   was retired (PR #4323). `spark_state_rollups`, `phi_rewards`, `notify_digest_runs` and the reverie tables
   are frozen history. These are candidates for a cleanup ticket, not for writer roles.
5. **Every connection is `postgres` today.** `pg_stat_activity` and `pg_stat_statements` (installed) show
   all sessions as user `postgres`, so live data proves which tables get written, not who writes them. Writer
   attribution comes from code; live data confirmed it for every table written since stats began, except
   `field_channel_anomaly_score` (retired writer, listed as unattributed).
6. **Half the migrations have no REQUIRED-BY header.** 132 of 265 `manual_migration_*.sql` files predate the
   header. Gate rule 1 covers every migration table anyway, headed or not, so all of them are in the
   registry (attributed from code, or listed as unattributed).

## Pilot for patch 2

The spec recommends `orion-recall`. Its write side is small: one table, `recall_telemetry` (INSERT). But its
read side changes the picture:

- It reads `memory_cards`, `memory_card_edges` and `referent_alias`, which `orion_readonly` cannot read
  today (checked with `has_table_privilege`). So the pilot needs a hand-written SELECT list, not the shared
  read role.
- At boot it runs `CREATE TABLE IF NOT EXISTS recall_telemetry` and `ALTER TABLE ... ADD COLUMN IF NOT
  EXISTS` (`services/orion-recall/app/worker.py`). Both need schema rights or a code fix first.
- Recall is on the chat path. A missing grant degrades every chat turn.

**Recommendation: pilot on `orion-exo-exploration` first, then `orion-recall`.** Exo-exploration writes and
reads only its own four tables (`exo_exploration_*`), holds a superuser URL in its `.env_example` (so the
ceiling still drops 24 to 23), runs live, and nothing in Orion's cognition depends on it. It has the same
boot-DDL question (`app/storage/ddl.py`), so it tests that fix too, at low risk. Once the
create-role / grant / swap / ceiling / pg_hba steps work there, recall is the second patch with its read list.

## Limits

- Privileges in the registry are seed-time evidence from code, not GRANTs. Patch 2 re-reads the code for the
  one service it migrates.
- Shared-module writes are credited to the service that imports the writing function. A service that
  imports a writer but never calls it would be over-credited; a write reached through two layers of imports
  is credited by hand (`substrate_node_signal_history`, the policy-profile tables, `referent_alias`).
