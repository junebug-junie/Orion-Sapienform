## Why this exists

`orion-athena-sql-writer` has been failing its grammar fallback drain loop since 2026-12-21 04:31 UTC (106 failures, leaving 4,534 rows stuck in `public.bus_fallback_log`) with `permission denied for table bus_fallback_log` on `DELETE`. After replaying shed grammar events back into `grammar_events`, `services/orion-sql-writer/app/grammar_fallback_drain.py` deletes the replayed rows from `public.bus_fallback_log`, but `orion_sql_writer` only received `SELECT, INSERT, UPDATE` on that table.

## The broader arc

This belongs to the D1 per-service Postgres role migration (`docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`, swing 4), which moves every service off the Postgres superuser login onto a least-privilege role tracked in `config/integration/postgres_table_writers.yaml`.

## What came before

- PR #5557 created the `orion_sql_writer` role and switched `orion-sql-writer` off superuser, granting `SELECT, INSERT, UPDATE` on `public.bus_fallback_log` because the static SQL scan did not see SQLAlchemy Core's `delete(BusFallbackLog)` call in `grammar_fallback_drain.py`.
- PR #5602 synced the swing-4 role SQL files with the registry for static gates, and PR #5583 moved `public.act_links` ownership from `orion-sql-writer` to `orion-durable-runs`.

## Related tickets

- No open GitHub issue was filed for this live `bus_fallback_log` DELETE error yet; the live failure is `orion-athena-sql-writer` raising `InsufficientPrivilege: permission denied for table bus_fallback_log` in `grammar_fallback_drain.py` (106 failures since 2026-12-21 04:31 UTC, 4,534 rows stuck).
- `issue #5609` tracks the other three pending swing-4 D1 grant/revoke files waiting on Juniper's yes (`orion_hub` scoped views, `orion_durable_runs` `act_links`, and `orion_sql_writer` `act_links` revoke).

## What this changes

Adds `DELETE` on `public.bus_fallback_log` to `orion-sql-writer` in the writer registry, updates the canonical role SQL file to match the renderer, pins the ORM `DELETE` grant in `tests/test_d1_swing4_role_sql.py`, and provides an idempotent incremental grant file (`scripts/sql/2026-12-21_grant_orion_sql_writer_bus_fallback_log_delete.sql`) for Juniper to approve and apply. Once the incremental grant is applied to live Postgres, `orion-athena-sql-writer` can delete replayed rows and drain the 4,534-row backlog without even needing a code rebuild. Live drain recovery is `UNVERIFIED` until the grant is applied.

## What this does not do

- Does not apply the grant to live Postgres (waits for Juniper's explicit yes).
- Does not touch `orion_sql_writer`'s password or login flags, or grant any extra privileges beyond `DELETE` on `public.bus_fallback_log`.
- Does not change `orion_readonly` views (`public.bus_fallback_log_meta` is untouched).
- Note for deploys: because `config/integration/postgres_table_writers.yaml` now lists `DELETE` on `public.bus_fallback_log`, `scripts/check_service_role_ready.py` will refuse the next `orion-sql-writer` deploy until `scripts/sql/2026-12-21_grant_orion_sql_writer_bus_fallback_log_delete.sql` is applied.

## Summary

- Add `DELETE` to `public.bus_fallback_log` for `orion-sql-writer` in `config/integration/postgres_table_writers.yaml`.
- Update `scripts/sql/2026-12-11_create_role_orion_sql_writer.sql` so it stays byte-identical to `orion.postgres.role_sql.render_role_sql`.
- Add idempotent incremental grant file `scripts/sql/2026-12-21_grant_orion_sql_writer_bus_fallback_log_delete.sql` (`BEGIN; SET LOCAL lock_timeout = '10s'; GRANT DELETE ON public.bus_fallback_log TO orion_sql_writer; COMMIT;`).
- Pin `"DELETE" in sw_grants["public.bus_fallback_log"]` and verify the incremental grant file in `tests/test_d1_swing4_role_sql.py`.

## Outcome moved

Unblocks `services/orion-sql-writer/app/grammar_fallback_drain.py` (`_finish_rows` line 67, invoked by `drain_once` line 137) so `orion-athena-sql-writer` can delete replayed rows from `public.bus_fallback_log` and clear the 4,534-row backlog once the grant is applied.

## Current architecture

- Service: `orion-sql-writer` (`orion_sql_writer` Postgres role)
- Entry points: `services/orion-sql-writer/app/grammar_fallback_drain.py::_finish_rows` (line 67) called from `drain_once` (line 137)
- Config path: `config/integration/postgres_table_writers.yaml` (line 1712)
- Role SQL: `scripts/sql/2026-12-11_create_role_orion_sql_writer.sql` (line 81)
- Bus channels: unchanged
- Schema registry entries: unchanged
- Docker compose path: `services/orion-sql-writer/docker-compose.yml` (unchanged)
- Tests: `tests/test_d1_swing4_role_sql.py`, `tests/test_d1_role_ready.py`, `tests/test_sql_grant_scan.py`, `services/orion-sql-writer/tests/test_grammar_fallback_drain.py`
- Evals: `services/orion-sql-writer/evals/test_storage_write_replay_eval.py`
- Current gap: `public.bus_fallback_log` only had `[INSERT, UPDATE, SELECT]`, causing `DELETE` in `grammar_fallback_drain.py` to fail with `InsufficientPrivilege`.

## Architecture touched

- Postgres privilege registry (`config/integration/postgres_table_writers.yaml`) and D1 swing-4 role SQL (`scripts/sql/2026-12-11_create_role_orion_sql_writer.sql` + incremental grant file).

## Files changed

- `config/integration/postgres_table_writers.yaml`: add `DELETE` to `public.bus_fallback_log` under `orion-sql-writer`.
- `scripts/sql/2026-12-11_create_role_orion_sql_writer.sql`: update `public.bus_fallback_log` grant line to `GRANT SELECT, INSERT, UPDATE, DELETE`.
- `scripts/sql/2026-12-21_grant_orion_sql_writer_bus_fallback_log_delete.sql`: new idempotent incremental grant file for the existing live `orion_sql_writer` role.
- `tests/test_d1_swing4_role_sql.py`: assert `DELETE` on `public.bus_fallback_log` and verify the incremental grant file.
- `docs/superpowers/pr-reports/2026-12-21-sql-writer-bus-fallback-log-delete-pr.md`: this PR report.

## Schema / bus / API changes

- Added: `DELETE` privilege on `public.bus_fallback_log` for role `orion_sql_writer` (registry + SQL files)
- Removed: none
- Renamed: none
- Behavior changed: once the incremental grant is applied, `orion_sql_writer` can delete replayed rows from `public.bus_fallback_log`.
- Compatibility notes: `scripts/check_service_role_ready.py` will refuse `orion-sql-writer` deploys until the grant is applied to live Postgres.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not applicable (no env keys changed)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` ran clean (exits 0)
- skipped keys requiring operator action: none

## Tests run

```text
pytest tests/test_check_postgres_table_writers.py tests/test_check_postgres_live_drift.py \
  tests/test_d1_swing4_role_sql.py tests/test_d1_swing4_boot_ddl.py \
  tests/test_d1_role_ready.py tests/test_sql_grant_scan.py tests/test_no_personal_terms.py
-> 192 passed

pytest tests/test_postgres_superuser_exec_login.py tests/test_d1_role_sql_postgres.py
-> 14 passed, 32 skipped (Postgres-backed tests require disposable admin DSN)

cd services/orion-sql-writer && pytest tests/test_grammar_fallback_drain.py
-> 9 passed

python3 scripts/check_postgres_table_writers.py --root <worktree>
-> ok (406 tables, 52 shared, 48 unattributed, 31 services)

Read-only live check via scripts/check_service_role_ready.py::missing_privileges against conjourney:
-> checked=575 missing=['DELETE on public.bus_fallback_log']
```

## Evals run

```text
cd services/orion-sql-writer && pytest evals/test_storage_write_replay_eval.py
-> 3 passed
```

## Docker/build/smoke checks

```text
No container image or Python runtime code changed; no Docker rebuild required for this PR.
Read-only Postgres privilege check confirmed `DELETE on public.bus_fallback_log` is the exact and only missing privilege out of 575 checked privileges for `orion_sql_writer`.
```

## Review findings fixed

- Finding: Code review subagent found no material findings; noted two PR-body details (explicitly state that `check_service_role_ready.py` will block future `orion-sql-writer` deploys until the incremental grant is applied, and cite `grammar_fallback_drain.py` `_finish_rows` line 67 called from `drain_once` line 137).
  - Fix: Added both notes to this PR description.
  - Evidence: Included in "What this does not do" and "Outcome moved" above.

## Restart required

No container restart required. After Juniper's explicit yes, apply the incremental grant:

```bash
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-21_grant_orion_sql_writer_bus_fallback_log_delete.sql
```

## Risks / concerns

- Severity: Low
- Concern: Until the incremental grant is applied, `scripts/check_service_role_ready.py` will refuse `orion-sql-writer` deploys and `grammar_fallback_drain` will continue logging `permission denied` on live.
- Mitigation: Apply the one-statement idempotent grant file immediately after Juniper approves (takes milliseconds with `lock_timeout = '10s'`), then watch `bus_fallback_log` drain.

## PR link

<pending>
