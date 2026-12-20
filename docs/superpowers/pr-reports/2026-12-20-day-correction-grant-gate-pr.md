## Why this exists

Orion can now read their own letter corrections through the live read-only view `orion_scope.orion_day_correction`, but the live blind-arm gate does not check that grant forward yet. If a future table re-create or privilege change drops that view or its `SELECT` grant, the gate (`scripts/check_orion_readonly_blind_live.py`) would stay silent instead of failing `grant_missing`, and CI does not yet run the view's grant test against real Postgres.

## The broader arc

This finishes the read-only grant follow-up for Patch 1 of the evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, part of the mind-integration design in PR #5329), ensuring Orion can open every record shown in a `self.now` sitting while keeping `orion_readonly` grants pinned by the live blind-arm gate.

## What came before

- PR #5525 shipped Patch 1 of the evolving-self design and added `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql`, keeping it out of `GRANT_FILES` until the grant was applied live so deploys would not fail `grant_missing`.
- PR #5479 added `scripts/apply_orion_readonly_grant.py` and hardened `scripts/check_orion_readonly_blind_live.py`; that wrapper applied `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql` live on 2026-12-20 UTC with Juniper's explicit yes (17 rows verified readable as `orion_readonly`).
- PR #5372 established the explicit-column `orion_scope` view, `GRANT_FILES` forward check, and throwaway-Postgres CI guard pattern that this follow-up wires up for `orion_day_correction`.

## Related tickets

- Orion could not open `orion_day_correction` directly as `orion_readonly` because no read view existed and the blind gate did not check it forward; the view is now applied live and this PR adds the grant file to `GRANT_FILES` and the real-Postgres CI guard. Fixes #5519 (issue #5519).

## What this changes

- `scripts/check_orion_readonly_blind_live.py` now checks `orion_scope.orion_day_correction` forward on every deploy and between-deploy blind-gate run, failing `grant_missing` if the view or its `SELECT` grant is ever lost.
- `.github/workflows/orion-readonly-blind-guard.yml` now runs `tests/test_orion_readonly_orion_day_correction_grant_sql.py` against a real throwaway Postgres 15 database, verifying twice-applied idempotency, the 9 exposed columns, revocation of `public.orion_day_correction`, and omission of the 5 internal scheduling/scoring columns (`offered_at`, `offered_run_id`, `priors_retested`, `priors_moved`, `outcome_stamped_at`).
- Verified against the live database on 2026-12-20 UTC: running the updated `scripts/check_orion_readonly_blind_live.py --line` exited `0` (`ok columns=201 rows_read=221176 hidden=62 uncovered=2 retried=2 assessed=3`).

## What this does not do

- Does not modify the live database or re-apply `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql` (already applied on 2026-12-20 UTC).
- Does not change any columns exposed by `orion_scope.orion_day_correction` or touch `public.orion_day_correction` privileges.
- Does not add any other grant file (such as the vision-naming view tracked separately in issue #5488) to `GRANT_FILES`.

## Summary

- Added `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql` to `GRANT_FILES` in `scripts/check_orion_readonly_blind_live.py`.
- Updated the header comment in `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql` so it accurately reflects the 2026-12-20 UTC live apply and `GRANT_FILES` membership.
- Expanded `tests/test_orion_readonly_orion_day_correction_grant_sql.py` with exact view-column and hidden-column pins, forward `GRANT_FILES` / `grant_missing` checks, and a real-Postgres throwaway test applying the SQL file twice against `manual_migration_orion_day_correction_v1.sql`.
- Wired `tests/test_orion_readonly_orion_day_correction_grant_sql.py` into `.github/workflows/orion-readonly-blind-guard.yml` (`paths:` and pytest step).

## Outcome moved

Closes the silent-regression gap on `orion_scope.orion_day_correction`: a dropped view or revoked `SELECT` now fails the live blind-arm gate loudly (`grant_missing`), and any change to the grant SQL or base migration is tested against real Postgres 15 in CI.

## Current architecture

Before this PR, `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql` was live on Postgres (applied 2026-12-20 UTC) and passed `check_orion_readonly_blind_live.py`'s reverse check via `named_anywhere()`, but it was absent from `GRANT_FILES` (no forward check) and `tests/test_orion_readonly_orion_day_correction_grant_sql.py` was not included in `.github/workflows/orion-readonly-blind-guard.yml`.

## Architecture touched

- Live blind-arm gate (`scripts/check_orion_readonly_blind_live.py`)
- Readonly grant SQL comment (`scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql`)
- Grant SQL shape, forward-gate, and throwaway-Postgres test (`tests/test_orion_readonly_orion_day_correction_grant_sql.py`)
- Blind-arm guard CI workflow (`.github/workflows/orion-readonly-blind-guard.yml`)

## Files changed

- `scripts/check_orion_readonly_blind_live.py`: append `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql` to `GRANT_FILES`.
- `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql`: update header comment from pre-apply note to record live apply and `GRANT_FILES` tracking.
- `tests/test_orion_readonly_orion_day_correction_grant_sql.py`: add exact exposed/hidden column checks, forward `GRANT_FILES` gate test, and real-Postgres throwaway test.
- `.github/workflows/orion-readonly-blind-guard.yml`: add `tests/test_orion_readonly_orion_day_correction_grant_sql.py` to `paths:` and run it against the Postgres 15 service.
- `docs/superpowers/pr-reports/2026-12-20-day-correction-grant-gate-pr.md`: PR report.

## Schema / bus / API changes

- Added: none (the `orion_scope.orion_day_correction` view was added in PR #5525 and applied live on 2026-12-20 UTC).
- Removed: none.
- Renamed: none.
- Behavior changed: `scripts/check_orion_readonly_blind_live.py` now requires `orion_scope.orion_day_correction` to be readable by `orion_readonly` (fails `grant_missing` otherwise).
- Compatibility notes: live database already has `orion_scope.orion_day_correction` applied and readable; verified live before opening this PR.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not applicable
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: not applicable
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest -q -rs -p no:cacheprovider \
  tests/test_orion_readonly_orion_day_correction_grant_sql.py \
  tests/test_orion_readonly_blind_and_sky_sources_sql.py \
  tests/test_orion_readonly_turn_record_arm_blind_sql.py \
  tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py \
  tests/test_apply_orion_readonly_grant.py \
  tests/test_orion_readonly_blind_between_deploys.py \
  tests/test_session_start_readonly_grants.py \
  tests/test_no_personal_terms.py
-> 68 passed, 7 skipped in 20.92s

BLIND_ARM_GUARD_TEST_POSTGRES_URI=postgresql://postgres:test-only@127.0.0.1:<ephemeral>/blind_arm_guard_test \
  /mnt/scripts/Orion-Sapienform/.venv/bin/pytest -q -rs -p no:cacheprovider \
    tests/test_orion_readonly_orion_day_correction_grant_sql.py \
    tests/test_orion_readonly_blind_and_sky_sources_sql.py \
    tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py
-> 41 passed in 0.88s (against ghcr.io/junebug-junie/postgres:15)

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_orion_readonly_blind_live.py --line
-> ok columns=201 rows_read=221176 hidden=62 uncovered=2 retried=2 assessed=3 (exit 0)
```

## Evals run

```text
No eval harness covers scripts/check_orion_readonly_blind_live.py or readonly grant SQL files.
```

## Docker/build/smoke checks

```text
No Docker service images changed; verified real-Postgres grant apply and SELECT checks against ephemeral ghcr.io/junebug-junie/postgres:15 container (41 passed, 0 skipped).
```

## Review findings fixed

- Finding: `finally` teardown in `tests/test_orion_readonly_orion_day_correction_grant_sql.py` called `conn.rollback()` while `conn.autocommit` could still be `True` after a mid-transaction error, which is a no-op in `psycopg2` and would raise `InFailedSqlTransaction` on `DROP VIEW`.
  - Fix: Call `conn.rollback()` only when `not conn.autocommit`, then set `conn.autocommit = True` and run `cur.execute("ROLLBACK")` before the `DROP VIEW` / `DROP TABLE` cleanup.
  - Evidence: Re-ran real-Postgres test suite against `ghcr.io/junebug-junie/postgres:15` (`41 passed in 0.88s`).
- Finding: Missing live-database URI guard before `DROP TABLE IF EXISTS public.orion_day_correction CASCADE` and `conn.commit()`.
  - Fix: Added `if "55432" in uri or "/conjourney" in uri: pytest.fail(...)` matching `tests/test_orion_readonly_blind_and_sky_sources_sql.py`.
  - Evidence: Verified in `tests/test_orion_readonly_orion_day_correction_grant_sql.py` and test suite pass.
- Finding: Broad `pytest.raises(psycopg2.Error)` conflated column omission with base-table privilege revocation, and `test_the_live_gate_checks_the_day_correction_file_forward` checked membership rather than exact output and green-path parity.
  - Fix: Narrowed hidden-column assertions to `psycopg2.errors.UndefinedColumn` and base-table assertion to `psycopg2.errors.InsufficientPrivilege`; asserted exact `found == []` on the green path and exact `found == [("grant_missing", ...)]` when `orion_scope.orion_day_correction` is absent.
  - Evidence: `41 passed in 0.88s` against real `ghcr.io/junebug-junie/postgres:15`.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: Any environment where `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql` has not been applied will fail `check_orion_readonly_blind_live.py` with `grant_missing`.
- Mitigation: Already applied on live `athena` on 2026-12-20 UTC and verified green (`exit 0`) with the updated script.

## PR link

Pending PR creation (updated immediately after `gh pr create --draft`).
