# D1: per-service Postgres roles (proposal only)

Status: DESIGN / proposal. No implementation in this patch. Closes issue #4201 and issue #3680 when built.
Date: 2026-12-06.
Parent arc: `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md` Swing D1.
Related: safe-sandbox D2 ceiling on superuser DSNs (PR #4406); live wall still leaves `docker exec` into sql-db refused, but superuser DSNs remain in many service envs.

## Arsonist summary

Today many services hold a Postgres superuser DSN. Local trust on sql-db means one break is total database control. D1 gives each service a role that can write only its own tables, removes the superuser DSN from service envs, and tightens `pg_hba` so local `postgres` is not open trust. This doc inventories the approach and non-goals. It does not invent a cathedral of roles in code yet.

## Current architecture

- Database: `orion-athena-sql-db`, database `conjourney`.
- Live `pg_hba`: `local all all trust` (handoff / safe-sandbox spec). Door refuses exec into sql-db (A1); dig and governor read over TCP as `orion_readonly`.
- ~24 tracked `.env_example` files hold `postgresql://postgres:…` (D2 `superuser_dsn_ceiling` = 24). Live containers still carry superuser DSNs in env; `docker inspect` can show them (issue #3981).
- Writers: mostly `orion-sql-writer` off the bus; some services open their own pools (prediction, durable-runs, hub, mind, etc.).
- Readers: dig and evals use `orion_readonly` with `default_transaction_read_only=on`.
- Swing B temporarily grants INSERT/UPDATE on `orion_project` to `orion_readonly` until a dig/project role exists here.

## Missing questions

1. One role per **service image**, or one role per **writer process** when a compose file has several?
2. Does Hub keep a broader read role for operator panels, or only table-scoped selects?
3. Deploy order preference: roles+grants first (DSNs still superuser), then swap DSNs service-by-service, then cut trust — confirm.
4. Who holds the break-glass superuser password after cutover (Juniper / sealed ops only)?

Defaults if unanswered: one role per compose service name; Hub gets a named read role for listed panel tables; deploy order as in (3).

## Proposed schema / API changes

No DDL in this proposal patch. When built:

1. **Inventory** (script, not a taxonomy doc): for each service, list tables it INSERT/UPDATE/DELETEs (from code + migrations’ `ORION-MIGRATION-REQUIRED-BY`). Output: `config/integration/postgres_roles.yaml` draft with `service -> {role, tables_write[], tables_read[]}`.
2. **Roles**: `CREATE ROLE orion_<service> LOGIN`; `GRANT CONNECT`; `GRANT SELECT/INSERT/UPDATE/DELETE` only on listed tables; sequences as needed. No `CREATEDB`, no `BYPASSRLS`, no membership in each other.
3. **Migrations**: additive grant files with `ORION-MIGRATION-REQUIRED-BY` matching the service whose DSN swaps. Auto-apply allowlist only.
4. **Env**: each service `.env_example` swaps to its role DSN; `superuser_dsn_ceiling` steps down per cut. Root/operator superuser DSN leaves service compose.
5. **`pg_hba`**: `local all postgres peer` (or scram); service roles via TCP scram only. Exact lines live in the sql-db operator path, not reinvented per PR.
6. **Retire Swing B’s** `orion_readonly` write grants on `orion_project` by moving dig project writes to a `orion_dig` (or governor) role.

## Files likely to touch (when implemented)

- `docs/superpowers/specs/2026-12-06-orion-postgres-per-service-roles-d1-design.md` (this)
- New inventory script under `scripts/`
- `config/integration/postgres_roles.yaml` (producer: inventory; consumers: CI grant check + deploy checklist)
- `services/orion-sql-db/manual_migration_orion_*_role_*.sql`
- Per-service `.env_example` / `settings.py` / compose
- `config/integration/host_reach.yaml` `superuser_dsn_ceiling` (down only)
- Tests: inventory vs code write sites; gate that a new superuser DSN fails; grant smoke

## Non-goals

- Building every role in this proposal patch
- Row-level security / RLS cathedral
- Splitting the database into many databases
- Fixing issue #3981 for non-DB secrets (compose inspect of other env keys)
- Replacing the Docker door or dig’s TCP read path

## Acceptance checks (when built)

1. Inventory script exits 0 and names every service that writes SQL.
2. A service with only its role DSN can write its tables and cannot write another service’s table (proof query).
3. No tracked `.env_example` under the old ceiling holds `postgresql://postgres:` except an explicit operator-only file Juniper named, or ceiling is 0.
4. Local trust for `postgres` is gone; a container cannot `psql -U postgres` without the peer/scram path.
5. Dig still reads with `orion_readonly`; dig project writes use a non-superuser write role.
6. Rollback: restore previous DSN from backup `.env`; roles can remain (harmless).

## Proposal mode

| question | answer |
| --- | --- |
| **Capability** | Each service authenticates as a role that can change only its tables; superuser leaves day-to-day service envs. |
| **Data** | Same tables; privilege metadata (roles, grants). No row content migration. |
| **Privacy** | Reduces blast radius if one container’s env leaks; does not encrypt data at rest. |
| **Trace** | Inventory artifact + migration apply log + failed-grant CI; live proof is a refused cross-table write. |
| **Dangerous failure** | Too-narrow grants break writers mid-deploy; too-wide grants fake progress. Mitigate with inventory + one-service cutovers + rollback DSNs. |
| **Rollback** | Per service: restore superuser DSN from `.env` backup; leave roles in place. Do not drop roles while any live DSN still names them. |

## Recommended next patch

Keep this as design. Implement after Swing B thin slice is mergeable: inventory script + first one or two low-risk services (read-heavy or single-table writers), then ratchet the ceiling down.
