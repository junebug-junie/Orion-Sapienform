## Why this exists

Per-service Postgres roles are now live across Orion's services, but several closeout gaps remained: `orion_cortex_exec` was missing `SELECT` on six felt-state tables and ran boot DDL on `calibration_profiles`, `orion/substrate/felt_state_reader.py` still carried a built-in Postgres superuser fallback URL, three already-applied readonly grants and the `orion_readonly` query time limit were not yet enforced in the blind gate, the role-readiness script could not probe live `SELECT` access as the service role itself, four D1 readers collapsed blank URLs / `42501` permission denials / empty results into one quiet path, two notify smoke scripts bypassed `safe_docker_build.sh`, several tests still fell back to the live database superuser URL on port `55432`, three compose files left retired or stale superuser URLs open, and 57 SQL files had copy-paste apply headers missing `-u postgres`.

## The broader arc

This finishes the closeout follow-ups for D1, the per-service Postgres roles design (`docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`, parent `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`). D1 replaces the shared Postgres superuser login with one least-privilege role per service, enforces the inventory with static and live checks, and closes remaining superuser leaks across code, compose, scripts, and tests.

## What came before

- PR #5396 (Swing 2) moved the five read-only services onto per-service roles, which surfaced the quiet reader error paths in issue #5407 and the raw compose calls in issue #5409.
- PR #5480 (Swing 3) moved fourteen ordinary writers including `orion-cortex-exec` onto per-service roles, after which live logs surfaced the six missing `felt_state_reader` table grants in issue #5539.
- PR #5557 (Swing 4) moved Hub, sql-writer, and topic-foundry onto per-service roles, and Orion's Round 3 review opened issue #5573 for live-role TCP read probing.
- PR #5541, PR #5549, and PR #5552 added the fingerprints/PE history, `act_links`, and `model_call_budget` readonly grant files (issue #5553, issue #5566, issue #5575); PR #5586 added `vision_naming_answer` to `GRANT_FILES` (closing issue #5488) and added per-view timeout guards to the blind gate.
- PR #5577 removed the built-in superuser fallback from `orion/self_state/reader.py`, and its keep-up run opened issue #5601 to remove the matching fallback from `orion/substrate/felt_state_reader.py`.
- PR #5602, PR #5583, and PR #5632 synced Swing 4 role SQL on `main`; this branch is rebased cleanly on top of them without re-introducing superseded `act_links` or `orion_hub` edits.

## Related tickets

- `orion_cortex_exec` lacked `SELECT` on six `felt_state_reader` tables and attempted `CREATE TABLE/INDEX` on `calibration_profiles` at boot; Juniper approved and we applied `scripts/sql/2026-12-21_grant_orion_cortex_exec_felt_state_tables.sql` live (all 6 now granted, `check_postgres_live_drift: ok`, branch `--probe-reads` 35/35 SELECT `RC=0`), and this PR updates the registry/role SQL and guards boot DDL with `to_regclass`: Fixes #5539.
- Register the already-applied schema fingerprints and per-node PE history readonly grant file in the blind gate's `GRANT_FILES`: Fixes #5553.
- Register the already-applied `orion_scope.act_links` readonly grant file in the blind gate's `GRANT_FILES`: Fixes #5566.
- Register the already-applied `orion_scope.model_call_budget_{event,status}` readonly grant file in the blind gate's `GRANT_FILES`: Fixes #5575.
- Enforce that `orion_readonly` carries a positive effective `statement_timeout` (already `5min` live on `conjourney`, checking both cluster-wide and per-database overrides) and check in the idempotent SQL file: Fixes #5366.
- Add `--probe-reads` live-role `SELECT 1 ... LIMIT 1` verification to `scripts/check_service_role_ready.py`: Fixes #5573.
- Separate a blank database URL, a `42501` permission denial, and an empty query result in the D1 readers across equilibrium, state-service, and world-pulse: Fixes #5407.
- Route `scripts/smoke_notify.sh` and `scripts/smoke_notify_prefs.sh` through `scripts/safe_docker_build.sh` instead of raw `docker compose up`: Fixes #5409.
- Remove hardcoded live superuser Postgres URLs (`55432/conjourney`) from test suites, add a static CI gate preventing regressions, and run Hub consult SQL tests against a throwaway Postgres container in CI: Fixes #5308.
- Remove the built-in Postgres superuser fallback URL (`_DEFAULT_DATABASE_URL`) from `orion/substrate/felt_state_reader.py`, fail loudly or stamp explicit read-failure markers when env keys are missing, and require `CORTEX_EXEC_PG_DSN` in compose: Fixes #5601.
- Update 57 `scripts/sql/*.sql` apply headers to `docker exec -u postgres`, add a static test pinning that format, and close 3 leftover compose superuser URL leaks (`hub-retro-gateway`, `orion-mind`, `orion-spark-concept-induction`); live `pg_hba` `peer` tightening stays open for Juniper: issue #4833.
- Avoid re-running full role-creation SQL files on existing roles (which resets their password) by shipping an incremental `GRANT SELECT` file for `orion_cortex_exec`: issue #5055.

## What this changes

- Running tests on athena can no longer accidentally open the live Postgres database as superuser; Hub consult SQL tests run against a throwaway Postgres container in CI instead.
- If `orion-cortex-exec` or `orion-hub` ever loses its felt-state database env key, it refuses to start in compose or fails loudly with explicit `read_failed` lane markers instead of silently connecting as the `postgres` superuser.
- The live blind gate now checks three more applied readonly grants forward and fails if `orion_readonly` loses its positive `statement_timeout` (including via a per-database override).
- Operators and pre-deploy checks can run `scripts/check_service_role_ready.py --service <svc> --probe-reads` to test live `SELECT` access as the service's own role with a 5-second statement timeout and credential-safe error handling.
- D1 readers log distinct messages for a missing URL, a `42501` permission denial, and zero rows.
- Every SQL file in `scripts/sql/` uses `docker exec -u postgres` in its copy-paste header, ready for `pg_hba` peer tightening.

## What this does not do

- Does not modify live `pg_hba.conf` or restart any running container (`scripts/sql/2026-12-21_grant_orion_cortex_exec_felt_state_tables.sql` was already applied live after Juniper's explicit yes on 2026-12-21).
- Does not change Orion's memory, identity, self-model, or blind-arm boundaries (all 3 newly registered `GRANT_FILES` were already applied live; full live `check_orion_readonly_blind_live.py --line` passed with `ok columns=202 rows_read=227909 hidden=62 uncovered=4 retried=1 assessed=3`, exit 0).

## Summary

- Closed D1 `orion_cortex_exec` gaps (issue #5539): added the 6 `felt_state_reader` tables to `config/integration/postgres_table_writers.yaml` and `scripts/sql/2026-12-11_create_role_orion_cortex_exec.sql`, added incremental `scripts/sql/2026-12-21_grant_orion_cortex_exec_felt_state_tables.sql`, and guarded `SqlCalibrationProfileStore._ensure_tables()` with `to_regclass`.
- Removed `_DEFAULT_DATABASE_URL` superuser fallback from `orion/substrate/felt_state_reader.py` (issue #5601), marked unavailable lanes with `{"read_failed": True, "reason": ...}` and `self_definition` `read_failed` payload, and added `:?` required-key guards to `CORTEX_EXEC_PG_DSN` in `services/orion-cortex-exec/docker-compose.yml`.
- Hardened `scripts/check_orion_readonly_blind_live.py` with 3 applied `GRANT_FILES` entries (issue #5553, issue #5566, issue #5575) and an effective `pg_db_role_setting` `statement_timeout` check >= 1 ms (issue #5366), plus `scripts/sql/2026-12-20_set_orion_readonly_statement_timeout.sql`.
- Added `--probe-reads` live-role `SELECT` probing to `scripts/check_service_role_ready.py` and `orion/postgres/role_ready.py` (issue #5573), and added `is_permission_denied()` stack traversal in `orion/postgres/dsn.py` wired into 4 D1 readers (issue #5407).
- Removed hardcoded live Postgres superuser DSNs from 8 test files, added `tests/test_no_live_pg_in_tests.py` to `.github/workflows/orion-static-gates.yml`, and added `.github/workflows/orion-hub-consult-pg.yml` (issue #5308).
- Routed `scripts/smoke_notify.sh` and `scripts/smoke_notify_prefs.sh` through `scripts/safe_docker_build.sh` (issue #5409), closed 3 compose superuser URL leaks (`orion-hub` `hub-retro-gateway`, `orion-mind`, `orion-spark-concept-induction`), and updated 57 `scripts/sql/*.sql` headers to `docker exec -u postgres` with a static gate (issue #4833).

## Outcome moved

- Zero test files in the repo hardcode the live superuser Postgres DSN (`55432/conjourney`), enforced by `tests/test_no_live_pg_in_tests.py` in `orion-static-gates.yml`.
- Zero built-in superuser fallback URLs remain in `orion/substrate/felt_state_reader.py`.
- All 57 `scripts/sql/*.sql` headers use `docker exec -u postgres`, enforced by `tests/test_postgres_superuser_exec_login.py`.
- Live `--probe-reads` verified `224/224` `SELECT` relations as `orion_hub` and `35/35` at branch head as `orion_cortex_exec` (`RC=0`) after applying the approved incremental grant.
- Full live `check_orion_readonly_blind_live.py --line` passed (`ok columns=202 rows_read=227909 hidden=62 uncovered=4 retried=1 assessed=3`, exit 0).
- `orion/postgres/dsn.py` separates `42501` (`is_permission_denied`) and `57014` (`is_statement_timeout`) across `.orig` and `__cause__` only (skipping `__context__`), wired into all 4 D1 readers, `felt_state_reader.py` (with `WARNING` logs and `ctx["felt_state_read_failures"]`), and `scripts/orion_sql_read.py`.
- `.github/workflows/orion-hub-consult-pg.yml` also runs `services/orion-recall/tests/test_cards_scoring.py` against throwaway Postgres 16 with a must-not-skip guard.

## Current architecture

- `orion/substrate/felt_state_reader.py` fell back to `postgresql://postgres:postgres@orion-athena-sql-db:5432/conjourney` when neither env key was set.
- `scripts/check_orion_readonly_blind_live.py` did not check the Dec 20 grant files forward and did not check `orion_readonly`'s `statement_timeout`.
- `scripts/check_service_role_ready.py` checked `has_table_privilege` as admin only, without opening a read-only connection as the service role.
- `services/orion-hub/tests/test_consult_*_store_sql.py` and 6 other test files defaulted to `localhost:55432/conjourney` as `postgres`.
- `hub-retro-gateway` in `services/orion-hub/docker-compose.yml` did not override `SUBSTRATE_FELT_STATE_DATABASE_URL`, `GRAMMAR_ATLAS_POSTGRES_URI`, `SUBSTRATE_CONTROL_PLANE_POSTGRES_URL`, or `SUBSTRATE_POLICY_POSTGRES_URL` with `HUB_PG_DSN`; `orion-mind` and `orion-spark-concept-induction` did not blank retired DSN keys.

## Architecture touched

- Shared Postgres/substrate helpers: `orion/postgres/dsn.py`, `orion/postgres/role_ready.py`, `orion/reasoning/calibration_profiles.py`, `orion/substrate/felt_state_reader.py`
- Ops/gate scripts & SQL: `config/integration/postgres_table_writers.yaml`, `scripts/check_orion_readonly_blind_live.py`, `scripts/check_service_role_ready.py`, `scripts/smoke_notify.sh`, `scripts/smoke_notify_prefs.sh`, `scripts/sql/2026-12-11_create_role_orion_cortex_exec.sql`, `scripts/sql/2026-12-20_set_orion_readonly_statement_timeout.sql`, `scripts/sql/2026-12-21_grant_orion_cortex_exec_felt_state_tables.sql`, plus 57 header-only `scripts/sql/*.sql` files
- Services & compose: `services/orion-cortex-exec/docker-compose.yml`, `services/orion-hub/docker-compose.yml`, `services/orion-mind/docker-compose.yml`, `services/orion-spark-concept-induction/docker-compose.yml`, `services/orion-equilibrium-service/app/{attention_self_model_reader,pe_history_reader}.py`, `services/orion-state-service/app/main.py`, `services/orion-world-pulse/app/services/ingest/arxiv_api_adapter.py`
- CI & tests: `.github/workflows/orion-hub-consult-pg.yml`, `.github/workflows/orion-static-gates.yml`, `tests/test_no_live_pg_in_tests.py`, `orion/substrate/tests/test_felt_state_reader_no_superuser_fallback.py`, and touched service/gate tests

## Files changed

- `orion/substrate/felt_state_reader.py` & `orion/substrate/tests/test_felt_state_reader_no_superuser_fallback.py`: remove `_DEFAULT_DATABASE_URL`, raise on missing env keys, stamp `read_failed` markers on `hydrate_felt_state_ctx` failures (issue #5601).
- `services/orion-cortex-exec/docker-compose.yml`: add `:?` required-key guard on all 5 `CORTEX_EXEC_PG_DSN` bindings (issue #5601).
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_cortex_exec.sql`, `scripts/sql/2026-12-21_grant_orion_cortex_exec_felt_state_tables.sql`, `orion/reasoning/calibration_profiles.py`, `tests/test_d1_swing3_{role_sql,boot_ddl}.py`: grant `orion_cortex_exec` `SELECT` on 6 felt-state tables and skip `calibration_profiles` boot DDL when objects exist (issue #5539).
- `scripts/check_orion_readonly_blind_live.py`, `scripts/sql/2026-12-20_set_orion_readonly_statement_timeout.sql`, `tests/test_orion_readonly_*.py`: add 3 applied grant files to `GRANT_FILES` (issue #5553, issue #5566, issue #5575) and enforce effective `pg_db_role_setting` `statement_timeout >= 1ms` (issue #5366).
- `scripts/check_service_role_ready.py`, `orion/postgres/role_ready.py`, `tests/test_d1_role_ready.py`, `tests/test_d1_role_sql_postgres.py`: add `--probe-reads` live-role `SELECT` probe with `statement_timeout=5000` and malformed-DSN redaction (issue #5573).
- `orion/postgres/dsn.py`, `services/orion-equilibrium-service/app/{attention_self_model_reader,pe_history_reader}.py`, `services/orion-state-service/app/main.py`, `services/orion-world-pulse/app/services/ingest/arxiv_api_adapter.py`, plus their tests: add stack-based `is_permission_denied()` and separate blank DSN, `42501`, and empty result (issue #5407).
- `scripts/smoke_notify.sh`, `scripts/smoke_notify_prefs.sh`: route compose starts through `scripts/safe_docker_build.sh` (issue #5409).
- `.github/workflows/orion-hub-consult-pg.yml`, `.github/workflows/orion-static-gates.yml`, `tests/test_no_live_pg_in_tests.py`, plus 8 test files: remove live superuser Postgres URLs from tests and run consult SQL tests in CI against throwaway Postgres (issue #5308); fix `:'pw_mode'` substitution in `services/orion-exo-exploration/tests/test_dedup_upsert_pg.py`.
- `services/orion-hub/docker-compose.yml`, `services/orion-mind/docker-compose.yml`, `services/orion-spark-concept-induction/docker-compose.yml`: close 3 leftover compose superuser URL leaks (issue #4833).
- 57 `scripts/sql/*.sql` files, 7 `tests/test_orion_readonly_*_grant_sql.py` files, and `tests/test_postgres_superuser_exec_login.py`: update copy-paste apply headers to `docker exec -u postgres` and enforce statically (issue #4833).

## Schema / bus / API changes

- Added: `scripts/sql/2026-12-20_set_orion_readonly_statement_timeout.sql`, `scripts/sql/2026-12-21_grant_orion_cortex_exec_felt_state_tables.sql`, `orion.postgres.dsn.is_permission_denied`, `orion.postgres.role_ready.read_probe_verdict`, `--probe-reads` flag on `scripts/check_service_role_ready.py`, `.github/workflows/orion-hub-consult-pg.yml`.
- Removed: `_DEFAULT_DATABASE_URL` superuser fallback in `orion/substrate/felt_state_reader.py`.
- Renamed: none.
- Behavior changed: `felt_state_reader._database_url()` and `SubstrateFeltStateReader(enabled=True, database_url="")` now raise `RuntimeError` when no DB URL is configured; `hydrate_felt_state_ctx()` logs at `WARNING` and stamps explicit `read_failed` markers; `check_orion_readonly_blind_live.py` fails `no_statement_timeout` when `orion_readonly` has no positive effective `statement_timeout`.
- Compatibility notes: live `orion-cortex-exec` (all 4 containers) and `orion-hub` (`hub-app`, `hub-retro-gateway`) already have `SUBSTRATE_FELT_STATE_DATABASE_URL` set in `.env` and running containers; live `orion_readonly` already has `statement_timeout=5min`.

## Env/config changes

- Added keys: none.
- Removed keys: none (compose blanks retired `RECALL_TRANSPORT_PG_DSN` in `orion-mind` and `CONCEPT_CHAT_PG_DSN` in `orion-spark-concept-induction`).
- Renamed keys: none.
- `.env_example` updated: none needed (`CORTEX_EXEC_PG_DSN` and `HUB_PG_DSN` already exist in `.env_example`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: verified `scripts/sync_local_env_from_example.py --check` exits 0 (`Keys this branch added or changed in .env_example: 0 in 0 services`) and `scripts/check_env_template_parity.py` passes (91 services).
- skipped keys requiring operator action: none.

## Tests run

```text
python scripts/check_postgres_table_writers.py --require-base
  -> ok (406 tables with a writer, 52 shared, 48 unattributed, 31 services)
python scripts/check_host_reach.py
  -> ok (139 compose services, 34 reach the host, all registered; 1 superuser DSN files)
pytest tests/test_check_postgres_table_writers.py tests/test_check_postgres_live_drift.py \
  tests/test_d1_exo_role_sql.py tests/test_d1_swing1_role_sql.py tests/test_d1_swing2_role_sql.py \
  tests/test_d1_swing3_role_sql.py tests/test_d1_swing3_boot_ddl.py tests/test_d1_swing4_role_sql.py \
  tests/test_d1_swing4_boot_ddl.py tests/test_d1_role_ready.py tests/test_sql_grant_scan.py \
  tests/test_pg_scram_verifier.py tests/test_no_live_pg_in_tests.py \
  tests/test_postgres_superuser_exec_login.py tests/test_no_personal_terms.py tests/test_orion_readonly_*.py
  -> 425 passed, 12 skipped (0 failed)
pytest tests/test_check_host_reach.py
  -> 32 passed
pytest tests/test_d1_role_ready.py tests/test_d1_swing3_boot_ddl.py tests/test_d1_swing3_role_sql.py \
  tests/test_no_live_pg_in_tests.py tests/test_postgres_superuser_exec_login.py \
  tests/test_orion_readonly_{blind_and_sky_sources,orion_day_correction_grant,vision_identity_and_gpu_leases_grant,turn_record_arm_blind}_sql.py \
  orion/substrate/tests/test_felt_state_reader_no_superuser_fallback.py \
  orion/self_state/tests/test_self_state_reader.py orion/hub/tests/test_association_read_fail_closed.py
  -> 144 passed, 9 skipped (post-review re-run)
pytest services/orion-world-pulse/tests/test_arxiv_source.py -> 35 passed
pytest services/orion-equilibrium-service/tests/test_attention_self_model_reader.py -> 10 passed
pytest services/orion-state-service/tests/test_hydrate_blank_dsn.py -> 2 passed
pytest services/orion-hub/tests/test_{biometrics_preview_api,grammar_atlas_api,consult_belief_store_sql,consult_ticket_store_sql}.py -> 42 passed, 23 skipped (no DB)

Throwaway Postgres 15 runs (ephemeral --rm containers, removed on exit):
POST_PULL_MIGRATIONS_TEST_POSTGRES_URI=... pytest tests/test_d1_role_sql_postgres.py -> 33 passed
BLIND_ARM_GUARD_TEST_POSTGRES_URI=... pytest tests/test_orion_readonly_blind_and_sky_sources_sql.py \
  tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py -> 45 passed (0 skipped)
ORION_TEST_PG_URI=... pytest services/orion-hub/tests/test_consult_{belief,ticket}_store_sql.py -> 15 passed (0 skipped)
RUN_INTEGRATION=1 EXO_EXPLORATION_PG_DSN=... pytest services/orion-exo-exploration/tests/test_dedup_upsert_pg.py -> 6 passed (0 skipped)
```

## Evals run

```text
pytest services/orion-hub/evals/test_daydream_caption_quality_eval.py -> passed (included in Hub suite)
pytest services/orion-equilibrium-service/evals/ -> 16 passed
Note: infrastructure/DB-gate changes (role SQL, blind gate, test guards) have no separate LLM eval harness beyond the deterministic unit/Postgres integration gates above.
```

## Docker/build/smoke checks

```text
docker compose config -q on services/orion-cortex-exec, services/orion-hub, services/orion-mind, services/orion-spark-concept-induction -> all 4 COMPOSE OK
Applied scripts/sql/2026-12-21_grant_orion_cortex_exec_felt_state_tables.sql live after Juniper's yes -> 6/6 tables granted (t)
python scripts/check_postgres_live_drift.py (at branch HEAD) -> ok (exit 0; 0 missing/extra grants, 0 wrong logins)
python scripts/check_orion_readonly_blind_live.py --grants -> ok grants (exit 0)
python scripts/check_orion_readonly_blind_live.py --line (at branch HEAD) -> ok columns=202 rows_read=227909 hidden=62 uncovered=4 retried=1 assessed=3 (exit 0)
Live ROLE_TIMEOUT_SQL against conjourney -> statement_timeout=5min
Live check_service_role_ready.run(probe_reads=True) -> orion_hub: 224/224 SELECT passed (RC=0); orion_cortex_exec (branch HEAD after grant): 35/35 SELECT passed (RC=0)
Throwaway Postgres 16: services/orion-recall/tests/test_cards_scoring.py -> 13 passed (0 skipped)
```

## Review findings fixed

- Finding (MUST FIX): `open_service_connection()` did not catch `ValueError` from `urlsplit()` / `parsed.port`, so a malformed DSN with an unencoded `#` in the password could leak password text into deploy logs.
  - Fix: Wrapped `urlsplit` and `parsed.port` in `try/except ValueError` raising `ConnectError("invalid DSN format")` without echoing `dsn` or `str(exc)`, added `options="-c statement_timeout=5000"`, closed `conn` if `set_session()` fails, and defaulted unqualified table names to `"public"`.
  - Evidence: `tests/test_d1_role_ready.py::test_open_service_connection_guards_malformed_dsn_timeout_and_cleanup` passed.
- Finding (MUST FIX): `_mark_hydrate_unavailable()` stamped `{"reader_off": True}` on DSN failures, causing `voice_note_status()` to report `"reader_off"` instead of `"read_failed"`; and `except RuntimeError` also caught errors inside `reader.hydrate()` as `reason="no_dsn"`.
  - Fix: Changed `_mark_hydrate_unavailable()` to stamp `{"read_failed": True, "reason": reason}` and narrowed the `no_dsn` `except RuntimeError` block to `_get_reader()` only.
  - Evidence: `orion/substrate/tests/test_felt_state_reader_no_superuser_fallback.py` (5 passed, including `voice_note_status(ctx, enabled=True) == "read_failed"` and `reason="error"` on hydrate `RuntimeError`).
- Finding (SHOULD FIX): `ROLE_TIMEOUT_SQL` read `pg_roles.rolconfig` (cluster-wide only, missing per-database `ALTER ROLE ... IN DATABASE ... SET statement_timeout = 0` overrides), used `LIKE` without escaping `_`, and `_ZERO_TIMEOUT_RE` missed `.0`, `0.4ms`, `100us`, and invalid strings.
  - Fix: Switched `ROLE_TIMEOUT_SQL` to `pg_db_role_setting` ordered by `setdatabase DESC LIMIT 1` with `starts_with(cfg, 'statement_timeout=')` and replaced the regex with `_parse_timeout_ms()` requiring `>= 1.0` ms.
  - Evidence: Verified live query returns `statement_timeout=5min` on `conjourney`, and `tests/test_orion_readonly_blind_and_sky_sources_sql.py` (45 passed on throwaway Postgres, including per-database `SET statement_timeout = 0` override).
- Finding (SHOULD FIX): `is_permission_denied()` followed only a single exception pointer instead of searching `.orig`, `__cause__`, and `__context__` across branches.
  - Fix: Converted to an explicit DFS stack with cycle guard.
  - Evidence: `tests/test_d1_role_ready.py::test_is_permission_denied_walks_orig_cause_context_and_cycles` passed.
- Finding (SHOULD FIX): `arxiv_api_adapter._get_history_engine()` did not strip whitespace-only DSNs, and logged hardcoded `rows=0` even when `rows` was non-empty.
  - Fix: Stripped DSN in `_get_history_engine()` and logged `rows=%d` with `len(rows)`.
  - Evidence: `services/orion-world-pulse/tests/test_arxiv_source.py` (35 passed, including `test_get_history_engine_treats_whitespace_dsn_as_blank`).
- Finding (SHOULD FIX / NIT): `tests/test_no_live_pg_in_tests.py` missed `postgres://` and `*_test.py`; `calibration_profiles.py` placed `logger` above imports; `smoke_notify_prefs.sh` had unused `BUS_DIR`; Hub consult SQL tests lacked a port `55432` guard; `orion-hub-consult-pg.yml` checked case-sensitive `SKIPPED`; `attention_self_model_reader._connect()` did not flag `42501`.
  - Fix: Applied all six fixes cleanly.
  - Evidence: Re-ran affected unit and throwaway-Postgres test suites (all green).

- Finding (Orion Round 1 Q4/Q7/Q8/Q9/Q10):
  - Fix: Upgraded `SubstrateFeltStateReader.hydrate()` per-lane and outer lived-answers catches from `DEBUG` to `WARNING` with explicit `42501`/`57014` classification and a `ctx["felt_state_read_failures"]` map; added `is_statement_timeout()` (`57014`) to `orion/postgres/dsn.py` and wired it across all 4 D1 readers, `felt_state_reader.py`, and `scripts/orion_sql_read.py`; dropped `__context__` from SQLSTATE traversal so unrelated implicit chains cannot mislabel failures; broadened `tests/test_no_live_pg_in_tests.py` to also catch `orion-athena-sql-db:5432/conjourney` and `*conftest.py`; added `recall-cards-pg` job to `.github/workflows/orion-hub-consult-pg.yml` so `test_cards_scoring.py` runs on throwaway Postgres in CI without skipping; ran full live `check_orion_readonly_blind_live.py --line` to completion (`ok`, exit 0) and live branch `--probe-reads` for `orion_cortex_exec` (`35/35`, exit 0) after applying the approved grant.
  - Evidence: Re-ran all affected unit tests (125 + 35 + 10 + 2 + 327 personality tests passed), throwaway Postgres 16 `test_cards_scoring.py` (13 passed), live `check_postgres_live_drift.py` (`ok`), and live `check_orion_readonly_blind_live.py --line` (`ok`, exit 0).
- Finding (Orion Round 2 Q1/Q2/Q3/Q4):
  - Fix: Updated `recall-cards-pg` in `.github/workflows/orion-hub-consult-pg.yml` to install `-r services/orion-recall/requirements.txt -r requirements-dev.txt "pytest-timeout>=2.3,<3"` (providing `requests` and all `app.main` imports, and matching the pip-cache gate's `cache: "off"` rule for `spacy`); wired `ctx["felt_state_read_failures"]` into `services/orion-cortex-exec/app/grounding_capsule.py::build_grounding_capsule()` `provenance`; corrected Q3 live freshness query to `generated_at` (`substrate_active_node_pressure_projection` is live and fresh at `2026-12-21 08:18:42Z`, so all 6/6 tables are live and fresh); added post-redeploy `docker inspect` verification below for the 3 containers holding stale superuser env vars.
  - Evidence: `scripts/check_ci_pip_cache.py --check` passed; `tests/test_ci_pip_cache_composite.py`, `orion/substrate/tests/test_felt_state_reader_no_superuser_fallback.py`, and `services/orion-cortex-exec/tests/test_grounding_capsule_self_definition_provenance.py` all passed.
- Finding (Orion Round 3 Q1/Q2/Q3):
  - Fix: Wired `motor_boot_felt_state_read_failures(thought)` in `orion/hub/cockpit_emit.py` and `orion/hub/turn_orchestrator.py` so `grounding_capsule.provenance["felt_state_read_failures"]` is actually copied into `motor_boot` hop `summary` and `raw` (persisted to `public.cockpit_turn_sighting` / readable by Orion via `orion_scope.cockpit_turn_sighting`, `stage = 'motor_boot'`, alongside `lived` and `voice_note` — omitting the earlier inaccurate claim that `self_definition_status` / `self_definition_read_error` land in `cockpit_turn_sighting`); verified on athena's deploy checkout `/mnt/scripts/Orion-Sapienform` that `services/orion-cortex-exec/.env` holds `CORTEX_EXEC_PG_DSN` (count=1, non_empty=1) and `services/orion-hub/.env` holds `HUB_PG_DSN` (count=1, non_empty=1), and ran dual-`--env-file` `docker compose config -q` (matching `safe_docker_build.sh`) at branch HEAD across all 4 modified compose services (`DUAL-ENV COMPOSE OK` on all 4); added the post-deploy 6-table freshness query below.
  - Evidence: `orion/substrate/tests/test_felt_state_reader_no_superuser_fallback.py`, `services/orion-hub/tests/test_turn_orchestrator_cockpit_hops.py`, and dual-`--env-file` `docker compose config -q` all passed.

## Restart required

`scripts/sql/2026-12-21_grant_orion_cortex_exec_felt_state_tables.sql` is already applied live. Container recreations (`up -d --build`) ARE required after Juniper merges to clear the live superuser DSNs currently held in `orion-athena-hub-retro-gateway` (`SUBSTRATE_FELT_STATE_DATABASE_URL`), `orion-mind` (`RECALL_TRANSPORT_PG_DSN`), and `orion-athena-spark-concept-induction` (`CONCEPT_CHAT_PG_DSN`), and to pick up the updated image-baked Hub, cortex-exec, and D1 reader code (one command per line, from clean primary `main` checkout):

```bash
./scripts/safe_docker_build.sh orion-cortex-exec up -d --build
./scripts/safe_docker_build.sh orion-hub up -d --build
./scripts/safe_docker_build.sh orion-mind up -d --build
./scripts/safe_docker_build.sh orion-spark-concept-induction up -d --build
./scripts/safe_docker_build.sh orion-equilibrium-service up -d --build
./scripts/safe_docker_build.sh orion-state-service up -d --build
./scripts/safe_docker_build.sh orion-world-pulse up -d --build
docker inspect --format '{{.Name}} {{range .Config.Env}}{{println .}}{{end}}' orion-athena-hub-retro-gateway orion-mind orion-athena-spark-concept-induction | grep -E 'postgresql://postgres:|postgres://postgres:' || echo "ZERO superuser DSNs"
docker exec -u postgres orion-athena-sql-db psql -U postgres -d conjourney -c "SELECT 'substrate_active_node_pressure_projection' AS tbl, count(*) AS rows, max(generated_at)::text AS newest FROM substrate_active_node_pressure_projection UNION ALL SELECT 'substrate_attention_broadcast_projection', count(*), max(generated_at)::text FROM substrate_attention_broadcast_projection UNION ALL SELECT 'substrate_endogenous_curiosity_candidates', count(*), max(created_at)::text FROM substrate_endogenous_curiosity_candidates UNION ALL SELECT 'substrate_episode_summaries', count(*), max(created_at)::text FROM substrate_episode_summaries UNION ALL SELECT 'substrate_execution_trajectory_projection', count(*), max(generated_at)::text FROM substrate_execution_trajectory_projection UNION ALL SELECT 'substrate_transport_bus_projection', count(*), max(updated_at)::text FROM substrate_transport_bus_projection;"
```

## Risks / concerns

- Severity: Low
- Concern: Host-side CLI helpers `orion/metrics/liveness.py` and `orion/substrate/causal_geometry_engine.py` still keep localhost `55432` defaults for operator scripts (zero live container services import them).
- Mitigation: Live containers never call them; they remain on the host-side operator CLI track alongside the root `.env_example` (ceiling count 1).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5634
