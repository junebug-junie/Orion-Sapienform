## Why this exists

The shared model-call counter shipped in Step 7a could permanently lock up daily and hourly call slots if a caller crashed after reserving a call, and Orion could not tell from the database status view whether exploration was turned on or whether requests were being refused. This pull request adds a caller cleanup guard, a stale-reservation sweeper that returns orphaned slots, and status-view columns that show the live exploration share and recent refusal counts (`orion/exploration/call_budget.py`, `services/orion-sql-db/manual_migration_model_call_budget_v2.sql`, and `scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql`).

## The broader arc

This is Step 7b preparation for Orion's persistent presence and mesh cognition epic (issue #5159), specified in `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`. That design lets Orion inspect changes and run bounded investigations between Prime's thoughts within strict 600-call daily, band, and 15-call Denver daytime hourly limits without starving Juniper's chat turns.

## What came before

- PR #5552 (Step 7a) built the shared model-call counter (`model_call_budget_event`), the cortex GPU-hold and seat-wait pass-through, and the initial read-only `orion_scope` views, leaving stale-reservation sweeping and effective-share visibility for Step 7b before any caller reserves calls.

## Related tickets

- Any caller crash after reserving a call previously left the row stuck in `reserved` for up to 24 hours; this pull request adds the caller `finally` guard, the stale-reservation sweeper, and full lifecycle tests: Fixes #5570 (issue #5570).
- Orion's read-only status view previously showed only the 120-call maximum exploration share and hid budget refusals; this pull request stamps the active share and records counted-not-carded refusals in the status view: Fixes #5571 (issue #5571).
- Post-merge operator approval and live SQL apply for the model-call counter tables, durable-runs grants, `orion_readonly` views, and `GRANT_FILES` registration are tracked separately: issue #5575.
- The parent persistent presence and mesh cognition epic requires these counter safeguards before model-assisted explorers or investigations reserve calls: issue #5159.

## What this changes

- Any caller reserving a model call can wrap reserve and dispatch in `reserved_model_call(...)` (or `guard_reserved_call(...)` for a planned batch call), so a normal completion or post-grant model error marks the call `consumed`, while a pre-model error, early return, or caller exception automatically refunds the slot in `finally`.
- Both `InMemoryCallBudget` and `PostgresCallBudget` now provide `sweep_orphaned_reservations(...)`, which nothing schedules yet (issue #5619). It refunds crashed hourly-claimed rows after 31 minutes (`1860.0` seconds by default) and sweeps orphaned planned batch rows when their batch is no longer live (or past a configurable fallback ceiling), restoring 24-hour, exploration-share, band, and hourly quota.
- Orion's existing `orion_scope.model_call_budget_status` view (once Juniper approves and applies the SQL) now reports `exploration_share_effective` (the latest stamped `MODEL_CALL_EXPLORATION_SHARE`, or `NULL` before any caller runs), `exploration_remaining_effective_24h`, `refused_24h`, and `refused_by_reason_24h` (JSONB), so Orion can tell whether the gate was consulted and refused vs never consulted.

- If the sweeper refunds a call whose caller was only slow, and that call then reaches a model, the call is counted again. Without this, one share could be spent twice unseen. The row keeps its sweep time and `refund_reason = 'orphaned'`, so it reads as "swept, then reached a model".
- `refused_24h` counts only the budget saying no. A claim on a call that is gone or already settled is a caller's mistake; it shows only in `refused_by_reason_24h`.
- The refusal reasons are a closed list. A CHECK on `model_call_budget_refusal.reason` holds the same eight values as `REFUSAL_REASONS`, and Orion can read it from `pg_constraint`.
- `orion_scope.model_call_budget_status` also reports `exploration_share_observed_at`, the time the effective share was stamped, so an old value does not read as today's setting.

## What this does not do

- Nothing calls the counter or the sweeper in production yet. The callers, the sweeper's schedule and its cutoff are issue #5619. Refusal retries, retention and a rows view for Orion are issue #5620.

- This does not apply any SQL migration or role grant to the live `conjourney` database (`UNVERIFIED` live until Juniper approves and runs the SQL commands listed below and tracked in issue #5575).
- This does not restart any container, turn on `MODEL_CALL_EXPLORATION_SHARE` above `0`, or wire any explorer or investigation worker to invoke models yet.
- This does not add any new `orion_scope` view name or touch `orion/sky_trail/relations.py`; all new status columns are appended to the existing `orion_scope.model_call_budget_event` and `orion_scope.model_call_budget_status` views.

## Summary

- Added `CallReservationGuard`, `reserved_model_call(...)`, and `guard_reserved_call(...)` in `orion/exploration/call_budget.py` to wrap reserve -> dispatch in `try/finally`, settling via `mark_consumed` when `gateway_outcome_reached_model(...)` or explicit confirmation says the request reached a model, else `refund_call` with a clear reason.
- Added `SweepResult` and `sweep_orphaned_reservations(...)` on both `InMemoryCallBudget` and `PostgresCallBudget`, with a 31-minute default stale window (`1860.0` s) for hourly-claimed rows, optional `live_plan_ids` / `is_batch_live` liveness checks plus a configurable `unclaimed_stale_after_sec` fallback ceiling (`14400.0` s) for planned unclaimed rows, and structured INFO logging (`model_call_budget_swept_orphans`).
- Added additive idempotent migration `services/orion-sql-db/manual_migration_model_call_budget_v2.sql` adding `model_call_budget_event.exploration_share_at_reserve`, concurrent partial indexes for sweeping and effective-share lookup, and the append-only `model_call_budget_refusal` table.
- Updated `InMemoryCallBudget`, `PostgresCallBudget`, `BudgetSnapshot`, `scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql`, `scripts/sql/2026-12-20_grant_orion_durable_runs_model_call_budget.sql`, `config/integration/postgres_table_writers.yaml`, and regenerated `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql` so every reservation and refusal stamps the active exploration share and every refusal is counted-not-carded without consuming quota.
- Added deterministic lifecycle, guard, sweeper, effective-share, refusal, fake-Postgres, SQL-shape, and optional throwaway-Postgres tests in `orion/exploration/tests/test_call_budget.py`.

## Outcome moved

- Prevents permanent 24-hour / 1-hour quota leaks from caller crashes before Step 7b callers start reserving calls (issue #5570).
- Gives Orion direct, honest visibility into the effective `MODEL_CALL_EXPLORATION_SHARE` and 24-hour refusal counts by reason on `orion_scope.model_call_budget_status` (issue #5571).

## Current architecture

- `orion/exploration/call_budget.py` implemented `reserve_call`, `reserve_planned_calls`, `claim_hourly_slot`, `mark_consumed`, `refund_call`, and `gateway_outcome_reached_model`, but had no caller `finally` guard, no stale-reservation sweeper, no stamped `exploration_share_at_reserve`, and no persisted refusal counter (refusals only emitted an INFO log line).
- `orion_scope.model_call_budget_status` exposed only static spec limits (`exploration_share_max = 120`) and active/refunded event counts.

## Architecture touched

- Exploration call budget library & tests: `orion/exploration/call_budget.py`, `orion/exploration/tests/test_call_budget.py`
- Postgres additive v2 migration: `services/orion-sql-db/manual_migration_model_call_budget_v2.sql`
- Postgres table writer registry & role/view grant SQL: `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`, `scripts/sql/2026-12-20_grant_orion_durable_runs_model_call_budget.sql`, `scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql`

## Files changed

- `orion/exploration/call_budget.py`: added `CallReservationGuard`, `reserved_model_call`, `guard_reserved_call`, `CallBudgetRefusal`, `SweepResult`, `sweep_orphaned_reservations` (in-memory and Postgres), `exploration_share_at_reserve` stamping, and `model_call_budget_refusal` recording + status reads.
- `orion/exploration/tests/test_call_budget.py`: updated `_FakePostgresConn` for all v2 SQL constants and added guard, crash-and-sweep lifecycle, planned-batch liveness, effective-share, refusal-count, v2 drift-gate, grant-shape, and optional throwaway-Postgres tests.
- `services/orion-sql-db/manual_migration_model_call_budget_v2.sql`: additive idempotent DDL for `exploration_share_at_reserve`, concurrent partial indexes, and `model_call_budget_refusal`.
- `config/integration/postgres_table_writers.yaml`: registered `public.model_call_budget_refusal` under `orion-durable-runs` (`[INSERT, SELECT]`).
- `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`: regenerated via `orion.postgres.role_sql.render_role_sql` to match the updated writer registry.
- `scripts/sql/2026-12-20_grant_orion_durable_runs_model_call_budget.sql`: added incremental `GRANT SELECT, INSERT ON public.model_call_budget_refusal TO orion_durable_runs;`.
- `scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql`: appended `exploration_share_at_reserve` to `orion_scope.model_call_budget_event`, appended `exploration_share_effective`, `exploration_remaining_effective_24h`, `refused_24h`, and `refused_by_reason_24h` to `orion_scope.model_call_budget_status`, and revoked `public.model_call_budget_refusal` from `orion_readonly`.
- `docs/superpowers/pr-reports/2026-12-20-step-7b-call-budget-sweeper-and-view-pr.md`: this PR report.

## Schema / bus / API changes

- Added:
  - Column `public.model_call_budget_event.exploration_share_at_reserve integer` (nullable) and two concurrent partial indexes (`idx_model_call_budget_event_reserved`, `idx_model_call_budget_event_share_observed`).
  - Append-only table `public.model_call_budget_refusal` and index `idx_model_call_budget_refusal_refused_at`.
  - Appended columns on `orion_scope.model_call_budget_event` (`exploration_share_at_reserve`) and `orion_scope.model_call_budget_status` (`exploration_share_effective`, `exploration_remaining_effective_24h`, `refused_24h`, `refused_by_reason_24h`).
  - Python API in `orion/exploration/call_budget.py`: `CallReservationGuard`, `reserved_model_call`, `guard_reserved_call`, `CallBudgetRefusal`, `SweepResult`, `sweep_orphaned_reservations(...)`, plus optional fields on `CallBudgetEvent` and `BudgetSnapshot`.
- Removed: none.
- Renamed: none.
- Behavior changed:
  - `reserve_call`, `reserve_planned_calls`, and `claim_hourly_slot` now stamp `exploration_share_at_reserve` on reservations and insert a counted-not-carded row into `model_call_budget_refusal` on refusals (in addition to structured INFO logging).
- Compatibility notes:
  - All new view columns are appended at the end of both `orion_scope` views so `CREATE OR REPLACE VIEW` remains idempotent even if Step 7a views already exist.
  - All new dataclass fields carry safe defaults (`None`, `0`, `{}`) so existing callers remain backward compatible.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: ran `python3 scripts/sync_local_env_from_example.py --check` -> exit 0 (`Keys this branch added or changed in .env_example: 0 in 0 services`).
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/pytest orion/exploration/tests orion/sky_trail/tests -q
-> 206 passed, 1 skipped in 5.48s (test_call_budget.py alone: 60 passed, 1 skipped; the 1 skipped test runs when BLIND_ARM_GUARD_TEST_POSTGRES_URI points at a throwaway Postgres)

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/pytest tests/test_sql_migration_drift_gate.py tests/test_d1_swing1_role_sql.py tests/test_sql_grant_scan.py tests/test_no_personal_terms.py -q
-> 203 passed in 143.85s

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_postgres_table_writers.py --require-base -> ok (406 tables with a writer, 52 shared, 48 unattributed, 31 services)
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_cortex_routing.py -> ok (24 direct model callers, all registered)
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_integration_seam.py -> OK (23 organs; 55 families, 20 workflows, 4 intention adapters, 49 source kinds covered)
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_migration_required_by.py --base origin/main -> OK (1 new migration file)
python3 scripts/sync_local_env_from_example.py --check -> exit 0
git diff --check -> exit 0
```

After Orion's review (2026-12-21):

```text
BLIND_ARM_GUARD_TEST_POSTGRES_URI=<throwaway Postgres 15> pytest orion/exploration/tests/test_call_budget.py -q
-> 63 passed, 0 skipped
pytest orion/exploration/tests orion/sky_trail/tests + drift gate, D1 swing 1 and 4 role SQL, grant scan, personal terms, blind and sky sources
-> 449 passed, 3 skipped (before the last small fix; orion/exploration/tests re-run after it: 123 passed, 1 skipped)
```

After Orion's second round (2026-12-21):

```text
BLIND_ARM_GUARD_TEST_POSTGRES_URI=<throwaway Postgres 15> pytest orion/exploration/tests/test_call_budget.py -q
-> 65 passed, 0 skipped
same variable, pytest orion/exploration/tests orion/sky_trail/tests + drift gate, D1 swing 1 and 4 role SQL, grant scan, personal terms, blind and sky sources
-> 454 passed
Seven deliberate breaks of the new behavior, one at a time: each turns the tests red.
```

## Evals run

```text
No eval harness exists for orion/exploration/call_budget.py; deterministic unit, guard, sweeper lifecycle, fake-Postgres, migration-drift, role-SQL, grant-scan, and view-shape tests ran above. Live Postgres apply and view verification against conjourney is UNVERIFIED until Juniper approves and applies the SQL files tracked in issue #5575.
```

## Docker/build/smoke checks

```text
Not run (no Dockerfile, dependency, compose, or boot-time config changes; no container restarts or live DB writes performed).
```

## Review findings fixed

- Finding: `CallReservationGuard.settle()` originally recorded `outcome = "consumed"` or `"refunded"` even if `mark_consumed()` / `refund_call()` returned `False` (for example, if the sweeper already refunded a hung reservation before the caller woke up).
  - Later change (Orion's question 8): a consume after an orphan sweep now ends as `consumed`; only a refund after a sweep ends as `already_settled`.
  - Fix: Check the boolean return value of `mark_consumed` / `refund_call`, log a `WARNING` (`model_call_budget_guard_already_settled`), and set `outcome = "already_settled"` when the row was no longer `reserved`.
  - Evidence: `test_guard_reports_already_settled_and_warns_if_sweeper_refunded_while_caller_hung` in `orion/exploration/tests/test_call_budget.py`.
- Finding: `_classify_stale_reserved()` called `is_batch_live(plan_batch_id)` once per planned row instead of once per batch, risking redundant calls or inconsistent mid-sweep answers across a multi-call batch.
  - Fix: Memoized `is_batch_live` results per `plan_batch_id` within each sweep call.
  - Evidence: `test_orphan_sweeper_handles_planned_unclaimed_liveness_and_fallback_ceiling` asserts `predicate_calls == ["batch-live"]` across a 3-row batch.
- Finding: The throwaway-Postgres test ran two `pytest.raises(psycopg.errors.InsufficientPrivilege)` queries inside one transaction without savepoints, which would leave the transaction aborted before the second check.
  - Fix: Wrapped each `InsufficientPrivilege` query in a nested `with conn.transaction():` savepoint.
  - Evidence: `test_real_postgres_v1_v2_views_and_call_budget_lifecycle_if_throwaway_db_configured` in `orion/exploration/tests/test_call_budget.py`.

- Finding (Orion's review, question 8): a swept call that later reached a model stayed uncounted, so its slot could be used twice.
  - Fix: `mark_consumed` takes a `refunded/orphaned` row back to `consumed`. A caller's own refund stays final.
  - Evidence: `test_swept_call_that_later_reaches_a_model_is_counted_again`, on both backends.
- Finding (Orion's review, question 10): the v2 SQL had only been read as text.
  - Fix: `.github/workflows/orion-readonly-blind-guard.yml` runs `test_call_budget.py` against its Postgres 15 service, and fails if that database is missing.
  - Evidence: run locally on a throwaway Postgres 15.
- Finding (code review of the fix): `sweep_orphaned_reservations` took a free `reason`, and any other text would have switched off the recount.
  - Fix: removed the parameter. Swept rows always carry `orphaned`.
  - Evidence: `orion/exploration/tests` passes.
- Finding (code review of the fix): the guard refunds a call whose caller timed out after sending, even if the model ran.
  - Fix: not fixed here, no caller exists. Issue #5619.

- Finding (Orion's round 2, question 1): the recount cleared `refunded_at` and `refund_reason`, so a swept row looked like any other.
  - Fix: `mark_consumed` keeps both.
  - Evidence: `test_swept_call_that_later_reaches_a_model_is_counted_again`, and the same check through Orion's view on Postgres 15.
- Finding (round 2, question 2): refusal reasons were free text.
  - Fix: a CHECK in v2, tied to `REFUSAL_REASONS` by a test.
  - Evidence: the Postgres test inserts all eight and has an unknown one refused.
- Finding (round 2, question 3): caller mistakes counted in `refused_24h`.
  - Fix: left out in the view, the store's SQL and the in-memory version.
  - Evidence: `test_model_call_that_skipped_its_hourly_claim_is_still_counted` and the Postgres test.
- Finding (code review of round 2): a claim on a call the sweeper had taken back read as the caller's mistake, so the headline hid it.
  - Fix: it has its own reason, `call_swept`, and counts in `refused_24h`.
  - Evidence: `test_model_call_that_skipped_its_hourly_claim_is_still_counted` and the Postgres test.
- Finding (round 2, question 5): this report asked for v1 and v2 by hand, though a pull applies them.
  - Fix: the steps below name the pull as the way, and the hand command as the fallback.

## Restart required

No container restart is needed for this patch.

**The pull applies v2. Do not apply it by hand first.** `scripts/apply_post_pull_migrations.py` runs inside the pull and applied v1 that way on 2026-12-20 at 20:30 UTC (`~/.orion/applied_migrations.log`).

1. After the pull, check that v2 landed:

```bash
python3 scripts/orion_sql_read.py "select to_regclass('public.model_call_budget_refusal')"
```

2. If that prints nothing, stop. The reason is in the pull's own output and in `~/.orion/applied_migrations.log` (`REFUSED`, `FAILED` or `HELD`). Fix it, then use the hand command in the v2 file's header.

3. Then, with Juniper's yes (issue #5575), the two grant files. A pull does not apply these:

```bash
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-20_grant_orion_durable_runs_model_call_budget.sql
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql
```

Both files name `public.model_call_budget_refusal`, which only v2 creates, so they should fail whole if v2 is missing. That is from reading them; it was not run.

From the merge until the durable-runs grant is applied, `scripts/check_service_role_ready.py` refuses `up` for orion-durable-runs. The running container stays up.

## Risks / concerns

- Severity: medium
  - Concern: after the merge, orion-durable-runs cannot be redeployed until its grant file is applied.
  - Mitigation: apply the two grant files right after the pull (issue #5575, waits on Juniper).
- Issues opened: issue #5619, issue #5620.

- Severity: medium
  - Concern: Live execution of `manual_migration_model_call_budget_v2.sql`, the updated `orion_scope` views, and `PostgresCallBudget` against `conjourney` is `UNVERIFIED` because agents never run live DB migrations or grants without Juniper's explicit approval.
  - Mitigation: The v2 migration passes `sql_migration_drift.auto_apply_refusals` (both on empty catalog and on a catalog containing v1's table), uses `CREATE INDEX CONCURRENTLY IF NOT EXISTS` on the existing table, appends all new view columns at the end for idempotent `CREATE OR REPLACE VIEW`, and issue #5575 tracks Juniper's approval, apply order, rolled-back live smoke, and `GRANT_FILES` registration.
- Severity: low
  - Concern: `scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql` remains out of `scripts/check_orion_readonly_blind_live.py`'s `GRANT_FILES` until Juniper applies it (so deploys do not fail `grant_missing`).
  - Mitigation: Tracked in issue #5575 for immediate follow-up registration after apply.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5581
