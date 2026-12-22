# D1: Per-service Postgres roles (mesh least privilege)

Status: DESIGN (defaults locked by Juniper 2026-12-05 — ship).  
Date: 2026-12-06.  
Parent: `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md` (Swing D, item D1).  
Builds on: safe-autonomy issue #3680 (superuser through Docker/exec), issue #4201 (superuser reachable over TCP with env password), issue #3981 (superuser visible in `docker inspect` — harmless for DB after D1).  
Related: D2 `config/integration/host_reach.yaml` (`superuser_dsn_ceiling`), `scripts/check_host_reach.py`; grant pattern in `scripts/sql/`; migration contract `orion/sql_migration_drift.py` and `scripts/apply_post_pull_migrations.py`.

Patch 1 (registry + gate) built 2026-12-09: `config/integration/postgres_table_writers.yaml`, `scripts/check_postgres_table_writers.py`. Findings and pilot advice: `docs/superpowers/handoffs/2026-12-09-d1-inventory-findings.md`.

Patch 2 (pilot) built 2026-12-09 on `orion-exo-exploration` (Juniper's choice over `orion-recall`): role SQL `scripts/sql/2026-12-09_create_role_orion_exo_exploration.sql`, DSN swap, boot DDL skips satisfied statements (issue #4795), per-service read roles in the registry (issue #4794), live drift check `scripts/check_postgres_live_drift.py` (issue #4793), ceiling 24 -> 23. pg_hba `peer` stays out of patch 2 (follow-up). PR report: `docs/superpowers/pr-reports/2026-12-09-d1-patch2-exo-pilot.md`.

Swing 2 (five readers) shipped in PR #5396. On 2026-12-18 Juniper said apply the four roles that log in: `orion_actions`, `orion_equilibrium_service`, `orion_state_service`, and `orion_world_pulse` were created and granted SELECT only. Each logged in and read one table; INSERT was refused (`42501`). Those four containers were redeployed the same day. `orion_pageindex` was created that day too. Pageindex was not restarted, and its three journal URLs stay empty, so the running container still has no journal connection. The ceiling on main after that pull request is 18. Issues #5405 and #5406 are closed. Issues #4201 and #3680 stay open.

Swing 3 shipped in PR #5480, taking fourteen ordinary writers off `postgresql://postgres:` in their own `.env_example`: attention-runtime, cortex-exec, cortex-orch, dream, field-digester, graph-compression, graphiti-adapter, memory-crystallizer, mind, recall, social-memory, substrate-runtime, substrate-telemetry, and thought. That lowered the ceiling to 4.

Swing 4 (this change) takes the last three service writers off `postgresql://postgres:` in their own `.env_example`: `orion-topic-foundry`, `orion-sql-writer`, and `orion-hub`. Their role SQL (`scripts/sql/2026-12-11_create_role_orion_{topic_foundry,sql_writer,hub}.sql`) is in the branch and is not applied. It also finishes the serial/identity sequence census in `orion/postgres/role_sql.py` (issue #5489) and guards the remaining boot-DDL paths with `to_regclass`. The ceiling in this change is **1**, leaving only the root `.env_example` (host-side operator tooling). `pg_hba` peer is issue #4833 and is not this change.

## Arsonist summary

Thirty-five running containers still carry a Postgres superuser URL in env. The door now refuses `docker exec` into sql-db as `postgres`, but any allowed path that can read another container's env — or any service that still holds `postgresql://postgres:` — can run arbitrary SQL over TCP. That is issue #4201's remaining hole and the moral hazard behind issue #3680.

D1 is not "rotate the postgres password." It is a **table-to-writer inventory**, **one limited role per service directory that actually persists rows**, a **CI gate** so the inventory cannot drift, and a **deploy order** (create role and GRANT by hand, swap DSN, lower `superuser_dsn_ceiling` in the same PR). Tables stay owned by `postgres` in Phase 1; writers get explicit `GRANT` for the DML they need (and `SELECT` where they read their own or joined rows). sql-writer remains the shared bus persister for the large surface of bus-hydrated tables. Services that only publish events and never touch Postgres get no writer role. `orion_readonly`, blind arms, and `orion_scope` views stay on their own track — orthogonal to writer roles.

The ceiling ratchet already exists at **24** tracked `.env_example` files with `postgresql://postgres:` (verified in worktree: `git ls-files '*.env_example' | xargs grep -l 'postgresql://postgres:'` → 24; matches `config/integration/host_reach.yaml` `superuser_dsn_ceiling.count: 24`). Each migrated service **lowers** that count in the same PR; only Juniper **raises** it (same rule as host-reach `decided` entries).

## Current architecture

Checked lightly 2026-12-06 (code and config in repo; live cluster UNVERIFIED unless noted).

**Database and auth**

- Single mesh database `conjourney` on container `orion-athena-sql-db` (typical host port 55432). Most services use DSN env keys (`DATABASE_URL`, `POSTGRES_URI`, `RECALL_PG_DSN`, …) pointing at `orion-athena-sql-db:5432` with user `postgres`.
- Parent spec documents live `pg_hba` as `local all all trust` for local connections (handoff); the `pg_hba` file is **not in the repo**. Operator apply of SQL uses `docker exec -i orion-athena-sql-db psql -U postgres …` (documented in migration headers and `scripts/sql/`). UNVERIFIED: current live `pg_hba` and whether sql-db still publishes port 5432 only on localhost (PR #4411 intent).

**Who writes today**

- **`orion-sql-writer`**: primary persister for bus-driven tables (`services/orion-sql-writer/app/models/`, hundreds of INSERT/UPSERT paths). Holds superuser DSN in `.env_example` (`DATABASE_URL`, `POSTGRES_URI`). Migrations often tag `-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer` (largest share of `services/orion-sql-db/manual_migration_*.sql`).
- **Direct writers** (non–sql-writer services with app-side SQL writes): examples include `orion-recall` (`INSERT INTO recall_telemetry` in `services/orion-recall/app/worker.py`), `orion-prediction` (prediction tables; migrations tag `orion-prediction` — **no** superuser line in `services/orion-prediction/.env_example`, `POSTGRES_URI` empty placeholder), `orion-durable-runs`, `orion-hub`, `orion-substrate-runtime`, `orion-dream`, etc. Inventory is fragmented across migration headers, sql-writer models, and ad hoc grep.
- **Readers with superuser DSN**: many services in the 24-file ceiling use Postgres only for `SELECT` (e.g. `orion-state-service` hydrates from `spark_telemetry`; no INSERT in `services/orion-state-service/app/`). They should lose superuser without receiving a writer role (see below).
- **Bus-only producers**: emit on Redis streams / cortex; persistence lands in sql-writer. They do not need a writer role unless code also opens a Postgres connection for writes.

**Grants and roles**

- **`orion_readonly`**: broad read role for Orion/dig/governor (`ORION_MESH_EDGE_PG_DSN`). Expanded through hand-applied files under `scripts/sql/*_grant_orion_readonly_*.sql`. Blind-arm column hiding uses `orion_scope` views (`scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql`). Separate concern from writer roles.
- **Writer roles**: no systematic `orion_<service>` writers today. `CREATE ROLE` / `GRANT` for writers are **not** on the post-pull auto-apply allowlist (`scripts/apply_post_pull_migrations.py` — additive DDL only). Grant files are operator-applied, same as readonly grants (comments in migrations,e.g. `manual_migration_memory_page_guard_v1.sql`).

**Migration contract**

- Each `services/orion-sql-db/manual_migration_*.sql` carries `-- ORION-MIGRATION-REQUIRED-BY: <service>[, …]` or `none <reason>`. Parsed by `orion/sql_migration_drift.py` (`parse_required_by`). Deploy gate refuses a service until required migrations are applied (`scripts/safe_docker_build.sh`).
- `none` migrations are schema-only or operator-only; they do not imply a service writer.

**Ceiling gate (D2)**

- `scripts/check_host_reach.py` rule 4: fail if more than `superuser_dsn_ceiling.count` tracked `.env_example` files contain `postgresql://postgres:`. Count is 24 as of 2026-12-03 seed; re-verified 24 in this worktree.

**Gate pattern to copy**

- `config/integration/cortex_routing.yaml` + `scripts/check_cortex_routing.py`: registry file, seed audit, stale-entry ratchet, decided/unreviewed, CI in `orion-static-gates`. D1 copies this shape for `postgres_table_writers.yaml` + `check_postgres_table_writers.py`.

## Missing questions

Defaults below are **locked** (Juniper 2026-12-05). Open items are called out explicitly.

| Topic | Locked default | Still open (minor) |
| --- | --- | --- |
| Role naming | `orion_<service_short>` per `services/orion-<name>/` directory; hyphens → underscores (`orion-sql-writer` → `orion_sql_writer`) | Whether `SERVICE_NAME` in `.env_example` (e.g. `sql-writer`) ever diverges from directory short name — registry keys by **directory** `orion-*` |
| Table ownership | Phase 1: tables owned by `postgres`; `GRANT INSERT/UPDATE/DELETE` (+ `SELECT` as needed) | Phase 2: `REASSIGN OWNED` / writer-owned tables if GRANT proves insufficient (DDL leaks, default privs) |
| sql-writer | Stays shared bus writer; one `orion_sql_writer` role covering all bus-persisted tables | Splitting sql-writer by domain is out of scope |
| Bus-only organs | No writer role | — |
| Ceiling | Lower `superuser_dsn_ceiling.count` per migrated service in same PR | Root `.env_example` superuser (operator tooling) — last or exempt with decided entry |
| Read-only services | Remove superuser; each gets its own read role `orion_<service_short>` with `SELECT` grants on the tables it reads (issue #4794, decided by Juniper 2026-12-09). Not `orion_readonly`: that would widen Orion's own read role and its blind-arm boundary. Only `orion-harness-governor`, Orion's own reader, stays on `orion_readonly`. Gate rule 5 enforces it | — |
| Default privileges | No `ALTER DEFAULT PRIVILEGES` for `orion_readonly`: it would expose blind tables the moment they are created. Writer and reader grants come from the registry instead | — |
| pg_hba `peer` | Follow-up after the pilot swap (kept out of patch 2 so the pilot changes one thing) | Exact `pg_hba` lines UNVERIFIED live |
| Blind / readonly | Orthogonal; no change to D1 writer inventory rules | — |

## Proposed schema / API changes

### Registry: `config/integration/postgres_table_writers.yaml`

Single source of truth for **which role may write which tables**, keyed by service directory name (`orion-sql-writer`, `orion-recall`, …).

```yaml
# Illustrative shape — seed filled in implementation patch 1

meta:
  role_pattern: "orion_<service_short>"   # service_short = strip leading orion-, - -> _

services:
  orion-sql-writer:
    role: orion_sql_writer
    writer: true
    dsn_env_keys: [DATABASE_URL, POSTGRES_URI]
    tables:
      - name: public.orion_docker_call
        privileges: [INSERT, UPDATE, DELETE, SELECT]
    notes: Bus persister; table list seeded from sql-writer models + migrations

  orion-recall:
    role: orion_recall
    writer: true
    dsn_env_keys: [RECALL_PG_DSN, RECALL_COMPRESSION_PG_DSN]
    same_database: true          # both keys target conjourney unless env proves otherwise
    tables:
      - name: public.recall_telemetry
        privileges: [INSERT, SELECT]
    notes: Only INSERT in app code; broad SELECT needs enumerated in grant SQL

  orion-state-service:
    writer: false
    access: read_only
    target_role: orion_state_service  # own read role, SELECT only (issue #4794); no writer role

bus_persist_only: []   # explicit list: organs that never open PG for writes (documentation)

operator_superuser_env:
  - path: .env_example
    reason: host-side migration/drift tooling; not a service writer
```

**Rules encoded in YAML**

- **`writer: true`** ⇒ a Postgres role must exist in live DB (after swap patch) and env must use that role, not `postgres`.
- **`writer: false`** ⇒ migration removes superuser from `.env_example`; connection uses the service's own read role `orion_<short>` (issue #4794), or no DSN.
- **Multi-DSN**: one role covers all app DSN keys for that service directory unless a key clearly targets a **different database name** (document exception per key).
- **Co-writers on one table**: rare; migration header may list multiple services. Registry lists **one primary writer** per table for CI; shared tables get `shared_writers: [...]` with a `ref` to the migration — gate fails if ambiguous without a decided entry (same spirit as cortex `decided`).

### CI gate: `scripts/check_postgres_table_writers.py`

Deterministic gate (patch 1 — **design only here**; implement in next patch):

1. **Coverage**: every `CREATE TABLE` / `CREATE TABLE IF NOT EXISTS` in `services/orion-sql-db/manual_migration_*.sql` whose `-- ORION-MIGRATION-REQUIRED-BY` lists a real service (not `none`) maps to exactly one registry table assignment (primary writer).
2. **sql-writer models**: every table name referenced in `services/orion-sql-writer/app/models/*.py` SQLAlchemy `__tablename__` appears under `orion-sql-writer` (or documented exception).
3. **No orphan tables**: live registry tables must correspond to a migration-created name or sql-writer model (stale rows fail).
4. **Service exists**: every `services:` key is a directory under `services/orion-*`.
5. **Role name**: must match `orion_<service_short>` unless a `decided` exception entry with `ref` and `why`.
6. **No duplicate primary writer** for the same `public.<table>`.
7. **Ratchet (optional phase 1b)**: new migration adding a table without registry update fails.

Seed script logic for patch 1: parse all `ORION-MIGRATION-REQUIRED-BY` headers + `CREATE TABLE` identifiers; merge sql-writer model table names; human-edit pass for `bus_persist_only`, `read_only`, and shared tables.

**Not in patch 1**: env DSN swap, live `CREATE ROLE`, or lowering ceiling (patch 2+).

### SQL artifacts (patch 2+)

Per writer role, add under `scripts/sql/` (hand-applied, like readonly grants):

1. `YYYYMMDD_create_role_orion_<short>.sql` — `CREATE ROLE … LOGIN PASSWORD` (password from Juniper/secrets store, not committed).
2. `YYYYMMDD_grant_orion_<short>_<tables>.sql` — `GRANT` on listed tables; `GRANT USAGE ON SCHEMA public`; sequences if needed (`GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public` narrowly scoped if required).

`CREATE ROLE` and broad `GRANT` remain **outside** post-pull auto-apply. New table migrations continue to use `manual_migration_*.sql` for DDL; matching grant snippet added to `scripts/sql/` in the same PR.

**Phase 2 (deferred)**: `ALTER TABLE … OWNER TO orion_<short>` / `REASSIGN OWNED` for writers that must run DDL in migrations — only if Phase 1 GRANT misses real write paths (e.g. `ALTER` on own table). Named explicitly so Phase 1 does not block on ownership politics.

### Env / compose contract

- `.env_example`: replace `postgresql://postgres:` with `postgresql://orion_<short>:@orion-athena-sql-db:5432/conjourney` (password placeholder empty; operator fills `.env`).
- `settings.py`: no default to superuser; fail at startup if writer service lacks DSN (pattern already used in several services).
- **Ceiling ratchet**: in the same PR as the swap, decrement `superuser_dsn_ceiling.count` in `config/integration/host_reach.yaml` and update the comment listing remaining superuser files.

### pg_hba (paired with first role swap)

When the first non-operator service runs as `orion_<short>` over TCP, superuser local **trust** remains the break-glass problem. In the **pilot PR** (patch 2), document and apply operator change UNVERIFIED in repo:

- Tighten local socket auth for role `postgres` to `peer` (map to container `postgres` OS user).
- **Break-glass**: `docker exec -u postgres orion-athena-sql-db psql` (unix socket, peer auth) for migrations and grant scripts — not from arbitrary containers.
- TCP auth for `postgres` superuser: must not remain passwordless from the mesh network; exact live setting UNVERIFIED.

Blind/`orion_readonly` grants unchanged.

### Deploy order (per service, after pilot proven)

1. Apply `CREATE ROLE` + `GRANT` scripts on sql-db (operator).
2. Merge PR: registry already lists tables; `.env_example` + local `.env` use new role; `superuser_dsn_ceiling` lowered.
3. Deploy service (`safe_docker_build.sh` from clean `main`).
4. Smoke: service writes expected rows; `has_table_privilege('orion_<short>', …)` true; superuser connect from that container's env removed.
5. Live check for issue #4201 closure: no remaining container env with workable superuser DSN (arc acceptance in parent spec) — UNVERIFIED until census.

## Files likely to touch

**Patch 1 (inventory + CI only)**

- `config/integration/postgres_table_writers.yaml` (new, seeded)
- `scripts/check_postgres_table_writers.py` (new)
- `tests/test_check_postgres_table_writers.py`
- `.github/workflows/orion-static-gates.yml`, `Makefile`
- `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md` (this file)

**Patch 2+ (per-service swap)**

- `scripts/sql/YYYYMMDD_create_role_orion_*.sql`, `scripts/sql/YYYYMMDD_grant_orion_*.sql`
- `services/<svc>/.env_example`, `settings.py`, `docker-compose.yml` (DSN env names)
- `config/integration/host_reach.yaml` (`superuser_dsn_ceiling.count`)
- `config/integration/postgres_table_writers.yaml` (status / `swapped_on` metadata if added)
- Service README / sql-db migration comments where writer role is documented

**Parent spec**

- `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md` — one-line link in D1 paragraph.

## Non-goals

- Replacing or merging `orion_readonly` with writer roles; blind-arm views; column-level grants for Orion — separate pipelines.
- Auto-applying `CREATE ROLE` / `GRANT` via post-pull migrations (stays hand-applied in Phase 1).
- Phase 2 table ownership (`REASSIGN OWNED`) in the first swap.
- Rotating only the postgres password without per-service roles and inventory.
- Redacting DSNs in `docker inspect` (parent spec: D1 fixes DB blast radius; issue #3981 closes with that reasoning).
- AI Town / external databases / non-`conjourney` DSNs (document exceptions only if they appear in service env).
- Removing superuser from **host-side** operator tools in one shot (root `.env_example` may be last; requires decided ceiling entry).
- pg_hba changes in the inventory-only PR (patch 1).

## Acceptance checks

**Patch 1 (registry + gate)**

1. `python3 scripts/check_postgres_table_writers.py` exits 0 on main with seeded `postgres_table_writers.yaml`.
2. Gate runs in CI (`orion-static-gates`) and `make check-postgres-table-writers` (name TBD).
3. Fixture: migration adding `CREATE TABLE` without registry update → gate fails.
4. Fixture: duplicate primary writer for same table → gate fails.
5. Seed audit: every `orion-sql-writer` model `__tablename__` appears in registry (report mode lists gaps).

**Patch 2 (pilot service — `orion-exo-exploration`, Juniper 2026-12-09)**

1. Live: `has_table_privilege('orion_exo_exploration', 'exo_exploration_crawl_runs', 'INSERT')` true; any privilege on an unrelated table (e.g. `orion_docker_call`) false — UNVERIFIED until applied.
2. Service healthy; a new `exo_exploration_crawl_runs` row written after deploy; `pg_stat_activity` shows `usename = orion_exo_exploration`.
3. `services/orion-exo-exploration/.env_example` no longer matches `postgresql://postgres:`; `superuser_dsn_ceiling.count` is **23** in same PR.
4. Boot DDL skips existing tables and indexes (issue #4795); `make check-postgres-live-drift` is clean after the role exists (issue #4793).
5. pg_hba `peer` for local `postgres`: follow-up, not in patch 2.

**Arc completion (parent spec)**

1. `superuser_dsn_ceiling.count` → **0** (or only decided operator exception).
2. Issue #4201 and #3680 closed with evidence: no mesh container carries a workable superuser DSN; door refusal row for exec-as-postgres already live from A1.
3. Every writer service uses its `orion_<short>` role; sql-writer persists bus tables under `orion_sql_writer`.

## Recommended next patch

**Patch 1 — table inventory and CI gate only (no role creation, no DSN swap).**

1. Add `config/integration/postgres_table_writers.yaml` seeded from:
   - all `services/orion-sql-db/manual_migration_*.sql` `-- ORION-MIGRATION-REQUIRED-BY` + `CREATE TABLE` names;
   - all `services/orion-sql-writer/app/models/` `__tablename__` values;
   - manual pass for `writer: false` services among the 24 superuser `.env_example` files (read-only hydrators) and `bus_persist_only` services.
2. Add `scripts/check_postgres_table_writers.py` + tests; wire CI/Makefile.
3. Document seed gaps and `shared_writers` decisions in PR report; no `host_reach` ceiling change yet.

**Patch 2 — pilot role swap (pick one).**

| Option | Pros | Cons |
| --- | --- | --- |
| **`orion-recall`** (recommended) | Single app write target (`recall_telemetry`); one migration names `orion-recall` alone; still removes a superuser `.env_example` from the ceiling; two DSN keys exercise multi-key → one role default | Needs broad `SELECT` grants across read path — must enumerate carefully |
| `orion-sql-writer` | Validates the bus persister pattern early | Largest table surface (~37 migration tags); highest blast radius for first pilot |

**Recommendation: `orion-recall`** for patch 2, with **`orion-sql-writer`** as the third patch after recall proves create/grant/swap/ceiling/pg_hba docs.

Patch 2 also ships: `CREATE ROLE orion_recall` + grant SQL, `.env_example` swap, `superuser_dsn_ceiling` 24→23, pg_hba `peer` for local `postgres` with break-glass documented, live privilege smoke.

**Issues to close when arc done:** #3680, #4201 (with parent arc acceptance); comment progress on each per-service PR.