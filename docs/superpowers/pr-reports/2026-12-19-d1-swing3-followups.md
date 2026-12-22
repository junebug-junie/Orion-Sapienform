## Why this exists

After the fourteen D1 swing-3 writers moved onto their own database logins, three small mismatches surfaced: the attention service could not read two signal-history tables it uses for ranking, the orchestrator still had write permission on control-surface tables it only reads, and memory crystallizer would crash on startup if its schema SQL file ever changed. This pull request records the fixed attention and orchestrator permissions in the registry and role files, and stops schema-fingerprint startup checks from running `CREATE` statements as roles that do not have `CREATE` permission.

## The broader arc

This belongs to the D1 per-service Postgres least-privilege design (`docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`) under the safe-sandbox and mesh least-privilege spec (`docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`). That arc replaces shared Postgres superuser logins with one narrow login per service, leaving only topic-foundry, sql-writer, Hub, and the operator root file for swing 4 before closing the superuser hole.

## What came before

- PR #4838 moved `orion-exo-exploration` onto its own role as the pilot for the per-service role pattern.
- PR #5020 (swing 1) moved the six root-env writers onto dedicated roles and added `to_regclass` boot-DDL skips.
- PR #5396 (swing 2) moved five read-only services onto dedicated `SELECT`-only roles.
- PR #5480 (swing 3) moved fourteen ordinary writers onto dedicated roles and lowered `superuser_dsn_ceiling` from 18 to 4. This pull request cleans up the three follow-ups found after PR #5480 deployed.

## Related tickets

- The attention service could not read the two signal-history tables its world-first ranking uses, so it logged permission denials until those two reads were granted live and recorded here: Fixes #5504 (issue #5504).
- The orchestrator still held unused `INSERT` and `DELETE` grants on the runtime control-surface tables that only Hub writes, so those writes were revoked live and moved to Hub in the registry: Fixes #5502 (issue #5502).
- Memory crystallizer's startup check would try to run `CREATE EXTENSION` and upsert `orion_schema_fingerprints` as a no-`CREATE` role if the schema file changed, so startup now skips DDL with a warning when the role lacks `CREATE` on the current schema: Fixes #5505 (issue #5505).
- Live verification of the fourteen swing-3 roles after PR #5480 deployed is tracked in issue #5490.
- The parent superuser-access hole stays open until swing 4 and local peer enforcement finish: issue #4201 and issue #3680.

## What this changes

- `orion-attention-runtime` can read `substrate_node_prediction_error_history` and `substrate_node_signal_history` cleanly with zero permission denials, and the registry and role SQL file match the live database.
- `orion_cortex_orch` holds `SELECT` only on `substrate_runtime_control_surface` and `substrate_runtime_control_surface_history`, matching the live database. `orion-hub`'s `INSERT, UPDATE, SELECT` entry on `substrate_runtime_control_surface` (and `INSERT, DELETE, SELECT` on history) is planned for swing 4 — there is no live `orion_hub` role yet, and Hub still logs in as `postgres`.
- `apply_schema_file_once` skips boot DDL with a clear warning (`reason=no_create_privilege`) when `force=False` and the connecting role lacks `CREATE` on the current schema, so editing `memory_crystallizations.sql` will not crash `orion-memory-crystallizer` on restart.

## What this does not do

- Does not start D1 swing 4 (`orion-topic-foundry`, `orion-sql-writer`, `orion-hub`, root `.env_example`) or change `superuser_dsn_ceiling`.
- Does not change `pg_hba.conf` (issue #4833) or close issue #4201 or issue #3680.
- Does not grant `orion_readonly` any new tables or views.
- Does not restart any live containers (the live `GRANT` for issue #5504 and `REVOKE` for issue #5502 were applied directly with Juniper's approval and need no restart; the `schema_fingerprint.py` code change takes effect on the normal post-merge rebuild of `orion-memory-crystallizer`).

## Summary

- Recorded `public.substrate_node_prediction_error_history` and `public.substrate_node_signal_history` in `orion-attention-runtime.reads` in `config/integration/postgres_table_writers.yaml` and regenerated `scripts/sql/2026-12-11_create_role_orion_attention_runtime.sql` (issue #5504).
- Moved `public.substrate_runtime_control_surface` and `public.substrate_runtime_control_surface_history` from `orion-cortex-orch.tables` to `orion-cortex-orch.reads` and `orion-hub.tables` (adding `UPDATE` for Hub's upsert on the surface table), and regenerated `scripts/sql/2026-12-11_create_role_orion_cortex_orch.sql` (issue #5502).
- Added `_can_create_in_schema(cur)` to `orion/core/storage/schema_fingerprint.py` so `apply_schema_file_once` logs `schema_apply_skipped ... reason=no_create_privilege` and returns `False` when `force=False` and the connecting role lacks `CREATE` on `current_schema()` (issue #5505).
- Added regression tests in `tests/test_d1_swing3_role_sql.py` and `tests/test_schema_apply_lock_timeout.py`.

## Outcome moved

- Live `orion-athena-attention-runtime` permission denials stopped at `2026-12-19 22:42:30 UTC` immediately after the two `SELECT` grants (down from 29,040 denials between `05:29:33Z` and `22:42:21Z`, ~1,669/hr). Runtime ranking proof: during the 17-hour denial window, prediction nodes left no trace in `substrate_attention_frames` (`node_targets` held 0 prediction-node candidates across 29,878 frames — all 405 populated `node_targets` were `world:reading`, and 0 `node:*` candidates won; for base rate, healthy prior days carried prediction-node candidates in ~29% of frames: 11,702/40,459 on 12-17 and 11,532/40,289 on 12-18, versus 2,987 total on 12-19). `NodePeHistoryCache.refresh()` (`orion/attention/pe_history_cache.py:58`) runs on every tick with no refresh delay, so reads resumed on the first tick after `22:42:30 UTC`; `node:prediction` entries reappeared in `node_targets` at `22:59Z` (17 minutes later, once prediction nodes rose above calm/sustained-body thresholds after chat quieted) with the first `node:prediction.room` win at `23:04:25Z` (389 wins between `23:04:25Z` and `23:52:58Z`).
- Live `scripts/check_postgres_live_drift.py` exits 0 (`missing grants: none`, `extra grants: none`) for the 22 live writer roles that have `current_role:` in the registry (`orion-hub` has no `current_role:` yet; its entry is planned for swing 4).
- `orion-memory-crystallizer` boot is protected against `InsufficientPrivilege` crashes when `memory_crystallizations.sql` changes before a privileged migration updates `orion_schema_fingerprints`.

## Current architecture

- `config/integration/postgres_table_writers.yaml` is the source of truth for per-service Postgres privileges, rendered into `scripts/sql/2026-12-11_create_role_<role>.sql` by `orion/postgres/role_sql.py` and checked live by `scripts/check_postgres_live_drift.py`.
- `orion/core/storage/schema_fingerprint.py::apply_schema_file_once` skips schema DDL only when the stored sha256 in `orion_schema_fingerprints` matches the file; on a mismatch it ran the SQL file unconditionally, which fails for no-`CREATE` service roles.

## Architecture touched

- Registry and generated role SQL: `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_attention_runtime.sql`, `scripts/sql/2026-12-11_create_role_orion_cortex_orch.sql`.
- Shared schema-bootstrap helper: `orion/core/storage/schema_fingerprint.py` (used by `apply_memory_crystallizations_schema` and `apply_memory_cards_schema`).

## Files changed

- `config/integration/postgres_table_writers.yaml`: add two signal-history reads to `orion-attention-runtime`; move the two control-surface tables from `orion-cortex-orch.tables` to `orion-cortex-orch.reads` and `orion-hub.tables` (with `UPDATE` for Hub's upsert).
- `scripts/sql/2026-12-11_create_role_orion_attention_runtime.sql`: regenerated from registry with the two `SELECT` grants.
- `scripts/sql/2026-12-11_create_role_orion_cortex_orch.sql`: regenerated from registry with `SELECT`-only on the two control-surface tables.
- `orion/core/storage/schema_fingerprint.py`: add `_can_create_in_schema(cur)` guard before running DDL when `force=False`.
- `tests/test_d1_swing3_role_sql.py`: add regression assertions for issue #5504 and issue #5502.
- `tests/test_schema_apply_lock_timeout.py`: add regression tests for issue #5505 (no-`CREATE` skip on hash mismatch, crystallizer skip, `force=True` override, and SQL `NULL` privilege result).
- `docs/superpowers/pr-reports/2026-12-19-d1-swing3-followups.md`: this PR report.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: `apply_schema_file_once(..., force=False)` now returns `False` and logs a `WARNING` (`reason=no_create_privilege`) instead of attempting DDL when `has_schema_privilege(current_user, current_schema(), 'CREATE')` is `False`.
- Compatibility notes: privileged roles (including Hub and `postgres`) and `force=True` callers are unchanged.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no (no env keys changed).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: yes (`--check` exits 0).
- skipped keys requiring operator action: none.

## Tests run

- `pytest tests/test_d1_swing3_role_sql.py tests/test_d1_swing3_boot_ddl.py tests/test_schema_apply_lock_timeout.py tests/test_sql_grant_scan.py tests/test_check_postgres_table_writers.py tests/test_check_postgres_live_drift.py -q` — 180 passed, 3 skipped (real-Postgres tests skipped when `RECALL_PG_DSN` is unset).
- After review fixes: `pytest tests/test_d1_swing3_role_sql.py tests/test_d1_swing3_boot_ddl.py tests/test_schema_apply_lock_timeout.py tests/test_check_postgres_table_writers.py tests/test_check_postgres_live_drift.py -q` — 88 passed, 3 skipped.
- `python scripts/check_postgres_table_writers.py` — ok.
- `python scripts/check_postgres_live_drift.py` — ok (live DB matches updated registry: 0 missing grants, 0 extra grants).
- `python scripts/sync_local_env_from_example.py --check` — ok.
- `python scripts/check_env_template_parity.py` — PASS.
- `git diff --check` — clean.
- Evals: no eval harness applies to Postgres role SQL / schema-fingerprint boot helpers (deterministic unit and live-drift gates cover this seam).

## Review findings fixed

- Finding: `_can_create_in_schema` treated a SQL `NULL` result `(None,)` (empty/invalid `search_path`) as `False`, which would log a misleading `reason=no_create_privilege` skip for a privileged role.
  - Fix: changed the guard to `if not row or row[0] is None: return True` and added `test_null_schema_privilege_result_does_not_skip_ddl`.
  - Evidence: `orion/core/storage/schema_fingerprint.py`, `tests/test_schema_apply_lock_timeout.py` (88 passed).
- Finding: `orion-hub`'s moved `public.substrate_runtime_control_surface` entry omitted `UPDATE`, which `mutation_control_surface.py` requires for `SELECT ... FOR UPDATE` and `ON CONFLICT ... DO UPDATE`.
  - Fix: set `privileges: [INSERT, UPDATE, SELECT]` on `orion-hub`'s `public.substrate_runtime_control_surface` entry in `config/integration/postgres_table_writers.yaml`.
  - Evidence: `scripts/check_postgres_table_writers.py` ok, `scripts/check_postgres_live_drift.py` ok.
- Finding: missing edge-case test pinning `force=True` with `can_create=False`.
  - Fix: added `test_force_attempts_ddl_even_when_role_lacks_create` in `tests/test_schema_apply_lock_timeout.py`.
  - Evidence: `pytest tests/test_schema_apply_lock_timeout.py -q` passed.

## Risks

- Until this PR merges and is pulled on primary, `scripts/check_service_role_ready.py --service orion-cortex-orch` on primary sees the pre-PR registry (which still expects the 3 revoked control-surface writes) and would refuse a `cortex-orch` recreate while leaving the running container up. Merging and pulling clears that.
- `orion-memory-crystallizer` running on live athena does not yet have the `schema_fingerprint.py` fix until this PR merges and the normal post-pull rebuild restarts it (live fingerprint still matches today, so current boot holds).
