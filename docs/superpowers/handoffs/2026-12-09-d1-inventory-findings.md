# D1 patch 1: who writes which Postgres table (findings, 2026-12-09)

Spec: `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`.
Registry: `config/integration/postgres_table_writers.yaml`. Gate: `scripts/check_postgres_table_writers.py`
(`--report` prints the full inventory). The counts below are a snapshot; the gate's `--report` output is the
source of truth for registry counts.

## Counts

- 424 tables in the inventory: every table a migration creates, every sql-writer model, and every table in
  the live database. The live database `conjourney` on `orion-athena-sql-db` holds 408 tables on 2026-12-09
  (relkind r and p, every non-system schema: 404 in `public`, 4 in `gpu_pool`).
- 373 tables have a named primary writer service. 46 of them also have other writers ("shared").
- 2 tables are written only by an operator script on the host (`operator_writes`).
- 49 tables have no writer anywhere in the code (`unattributed`). Each entry says what was searched and
  what the live database showed. 31 of them show no writes in the stats window (see "Stats window" below), and 16 do not
  exist in the live database at all. Correction (Orion, PR #4838 review): each was created by a migration and
  later dropped on purpose by a `*_drop.sql` migration; they are retired, not unapplied. Do not recreate them.
- 30 services are in the registry: 24 writers and 6 read-only services. The sixth read-only service,
  `orion-harness-governor`, already logs in as `orion_readonly` (`ORION_MESH_EDGE_PG_DSN`); it reads
  `self_concept_history` and four memory tables through `orion/memory/mesh_edge.py`.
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
4. **Dead tables.** 78 tables with a named writer show no writes in the stats window, and most unattributed
   tables are empty. `field_channel_anomaly_score` (71,885 rows) lost its writer when the mood-arc encoder
   was retired (PR #4323). `spark_state_rollups`, `phi_rewards`, `notify_digest_runs` and the reverie tables
   are frozen history. These are candidates for a cleanup ticket, not for writer roles.
5. **Every connection is `postgres` today.** `pg_stat_activity` and `pg_stat_statements` (installed) show
   all sessions as user `postgres`, so live data proves which tables get written, not who writes them. Writer
   attribution comes from code; live data confirmed it for every table written in the stats window, except
   `field_channel_anomaly_score` (retired writer, listed as unattributed).
6. **Half the migrations have no REQUIRED-BY header.** 132 of 265 `manual_migration_*.sql` files predate the
   header. Gate rule 1 covers every migration table anyway, headed or not, so all of them are in the
   registry (attributed from code, or listed as unattributed).

## Stats window

Live write counts come from `pg_stat_user_tables` (`n_tup_ins`, `n_tup_upd`, `n_tup_del`). They are not
lifetime counts. `pg_stat_database.stats_reset` is NULL for `conjourney`, and the postmaster started
2026-12-04 06:09Z. Postgres 15 keeps these counters across a clean restart but loses them on a crash, so the
window start is unknown; it is at least 5 days. Example: `chat_history_log` holds 1,681 rows but shows only
418 inserts. "No writes" in this file means "no writes in that window". Any drop decision must re-read the
counters first.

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

## Open design points from Orion's review

- **Live roles outside the registry.** `orion_analytics_reader` and `orion_analytics_transformer` exist live
  (`services/orion-analytics/scripts/bootstrap_analytics_roles.sql`), with a `pg_default_acl` row in schema
  `analytics`. They are already limited roles, so they are out of D1's writer scope. Live drift between roles
  and the registry is tracked in issue #4793.
- **Shared `orion_readonly`.** The registry's `target_role: orion_readonly` for read-only services is a
  placeholder, not a decision. Moving the read-only services onto `orion_readonly` would widen Orion's own read
  role and its blind-arm boundary in `orion_scope`. Recommendation: one read role per service, with SELECT
  grants on the tables it reads, not `orion_readonly`. Tracked in issue #4794.
- **Default privileges.** No `ALTER DEFAULT PRIVILEGES` for `orion_readonly`: it would expose blind tables
  the moment they are created. Writer grants are generated from the registry instead, and gate rule 1 forces a
  registry entry for every new migration table.
- **Boot DDL.** Each service's boot `CREATE TABLE IF NOT EXISTS` must skip satisfied statements (check
  `to_regclass` first) before that service's role swap. Tracked in issue #4795.

## Limits

- Reads are not inventoried. The registry lists writers only; a read-only entry's optional `reads` list is a
  hint, not a full read set.
- Privileges in the registry are seed-time evidence from code, not GRANTs. Patch 2 re-reads the code for the
  one service it migrates.
- Shared-module writes are credited to the service that imports the writing function. A service that
  imports a writer but never calls it would be over-credited; a write reached through two layers of imports
  is credited by hand (`substrate_node_signal_history`, the policy-profile tables, `referent_alias`).

## Patch 2 answers (2026-12-09)

Pilot: `orion-exo-exploration` (Juniper's choice). PR report:
`docs/superpowers/pr-reports/2026-12-09-d1-patch2-exo-pilot.md`.

**Can a role without CREATE on `public` run `CREATE TABLE IF NOT EXISTS` on a table that exists? No.**
Tested in a throwaway `postgres:15` container (15.19, the same build as live), never on the live sql-db.
A role with USAGE on `public`, SELECT/INSERT on the table, and no CREATE:

- `CREATE TABLE IF NOT EXISTS t_exist (...)` (table exists) -> `ERROR 42501: permission denied for schema public`.
  Postgres checks the schema privilege before it looks for the table.
- `CREATE INDEX IF NOT EXISTS ix_t_exist ON t_exist(id)` (index exists) -> `ERROR 42501: must be owner of table t_exist`.
- `to_regclass('public.t_exist')` works, and INSERT works.

So every service with boot DDL must check `to_regclass` first, for tables AND indexes, before its role swap
(issue #4795). Exo-exploration does this now (`app/storage/ddl.py::missing_ddl`). A regression test runs the
service's boot as a limited role against real Postgres; on the old code it fails with the error above.

Live facts for the pilot (read-only as `orion_readonly`, 2026-12-09):

- PUBLIC has no CREATE on schema `public` (`has_schema_privilege('public','public','CREATE')` = f), so a new role
  gets none either.
- The four `exo_exploration_*` tables and their 9 indexes all exist, owned by `postgres`. No sequence depends on
  them (UUID / text keys), so the role needs no sequence grant.
- `orion_readonly` cannot read the exo tables (`has_table_privilege` f): the pilot role is the only non-superuser
  that will see them.

**Live drift (issue #4793).** `make check-postgres-live-drift` diffs the registry against `pg_class` and
`pg_roles` as `orion_readonly`. Before patch 2's lists, the diff was: 16 registry tables not live (all
unattributed, all retired on purpose by a DROP migration) and 3 live roles outside the registry (`postgres`,
`orion_analytics_reader`, `orion_analytics_transformer`). Patch 2 lists them in `meta.live_census`
(`dropped_tables` with the dropping migration, `known_roles`). On the patch 2 branch the check first reported one difference:
`orion_exo_exploration` is the pilot's current role and does not exist live yet. That is the intended alarm:
it stays red until deploy step 1 (apply the role SQL), and it would catch a deploy that skipped that step.

**After Orion's review of PR #4838 (2026-12-09, after the role was applied live at 09:44Z):**

- The check now also compares live table grants (`pg_class.relacl`) with the registry for every writer role
  that exists, and lists `pg_stat_activity` sessions per login role (`--require-sessions` makes a service role
  with no session a failure). Live run: `orion_exo_exploration` grants match the registry exactly (no missing,
  no extra). Sessions: `postgres=119`, `orion_readonly=1`, `orion_exo_exploration` none yet, because the
  container still runs the old DSN until the merge deploy.
- `public.orion_want_event` (PR #4787, a sql-writer model with no migration) is attributed to orion-sql-writer
  by gate rule 2; census 409.
- `dropped_tables` replaces `not_live_tables`: each entry names the migration that dropped it, the gate checks
  that file still drops it, and the drift check fails if a retired table turns up live.

**Round 2 (2026-12-09):** postgres:16.15 behaves the same as 15.19: `CREATE TABLE IF NOT EXISTS` on an existing table fails with `permission denied for schema public` for a role without CREATE (CI runs the integration test on 16). The exo service sets `application_name=orion-exo-exploration`; `orion_readonly` can read every session's `application_name` (not the query), so the drift check ties that name to the registry's `current_role`.
