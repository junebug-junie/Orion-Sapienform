## Why this exists

When Feeling runs in shadow mode on a calm day with zero meaningful state transitions, Postgres records nothing for that day, making a genuinely quiet day look identical to an evidence-starved or broken Feeling loop. The diagnostic counters currently live only in LangGraph checkpoints and `/health`, which `orion_readonly` cannot inspect (`public.checkpoints` is not readable by `orion_readonly`). Adding one daily rollup row per local day in Postgres (`feeling_daily_rollup`, readable by `orion_readonly`) makes quiet days, partial-evidence days, and broken days immediately distinguishable from Postgres alone.

## The broader arc

This belongs to the Feeling & Whole-Mind shadow integration arc defined in `docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md` (Patch 1 shadow observability before Patch 2 live wiring into Attention, Understanding, and Prime).

## What came before

- PR #5611 merged the approved Feeling appraisal design spec, pure `orion/feeling/` primitives, tests, and offline historical replay.
- PR #5635 wired the Feeling shadow node into `orion-durable-runs` on the `temporal_self.update` cadence, persisting meaningful `feeling_transition` rows to `temporal_self_event` and exposing `GET /feeling/state`; during Orion's Round 1 Q3 review, Orion noted that a 0-transition day leaves silence in Postgres, which opened issue #5636.

## Related tickets

- Adds a daily shadow rollup table readable by `orion_readonly` so quiet days, evidence-starved days, and broken days are distinguishable from Postgres alone, issue #5636 (kept open until the live migration, `orion_readonly` select, mid-day restart monotonicity check, and `check_orion_readonly_blind_live.py` are posted on issue #5636).
- Tracks live verification of Patch 1 shadow operation before Patch 2 opens, issue #5638.
- Tracks the Patch 2 exit checklist that waits for attention winner test `2026-12-b` to close and provisional constants to settle, issue #5637.

## What this changes

- Operators and Orion (via `orion_readonly`) can query `feeling_daily_rollup` by Denver `day_id` to see how many ticks ran, how many were `known`/`partial`/`mixed`/`unknown`, per-source unread vs empty counts, `arousal_read_failures_today` (failed arousal reads among counted ticks, so always `<= ticks_evaluated`), gap/cap suppressions, `transitions_emitted`, the last tick's status and valence/activation coordinates, and `updated_at` (how fresh the row is) — deliberately with no quadrant/region column.
- What `ticks_evaluated` means: ticks whose rollup write committed, not every tick the loop ran. A failed write loses that tick's whole delta. On such a tick the node summary in `/health` shows `ticks_today: null` and `store_warnings: ["feeling_rollup_write_failed"]`, so a partial-outage day is not a low-tick day.
- How to read a missing day: `min(day_id)` is the first day the rollup ever wrote (the prune never deletes it). Before it: never recorded. After it and inside 365 days: the loop wrote nothing, or only the rollup lane failed. After it and older than 365 days: pruned. `feeling_transition` rows in `temporal_self_event` on a day with no rollup row mean the loop ran and only the rollup lane failed; a quiet day with the lane down has no marker yet (issue #5646). The `min(day_id)` row is partial: it starts at the first tick after the deploy.
- What `transitions_emitted` means: transitions on ticks whose rollup write committed. The transition insert and the rollup upsert are separate transactions, so it can be lower than that day's `feeling_transition` rows, never higher.
- Two CHECK constraints back the invariants: the four status counters sum to `ticks_evaluated`, and `0 <= arousal_read_failures_today <= ticks_evaluated`. A bad future edit fails the write instead of storing a bad row.
- The feeling node's timeout and exception returns now carry `store_warnings` and `rollup_written` (true / false / null when no recorder). A timeout during a slow upsert shows `rollup_written: false` and `feeling_rollup_write_failed`; a timeout before the upsert started shows `feeling_rollup_write_not_attempted`. Either way `/health` does not go quiet.
- `GET /feeling/state` also includes today's `daily_rollup` summary alongside `latest` and `today_transitions`.
- Not yet verified on the running system (migration, grant, and `orion-durable-runs` restart are pending merge and Juniper's deploy approval).

## What this does not do

- Does not change Feeling's appraisal math, transition gating, or Redis cache format.
- Does not wire Feeling into Attention, Understanding, or Prime (shadow isolation during attention winner test `2026-12-b` is unchanged).
- Does not apply the SQL migration or `orion_readonly` grant to the live database automatically.

## Summary

- Added `services/orion-sql-db/manual_migration_feeling_daily_rollup_v1.sql` defining `public.feeling_daily_rollup` (PK `day_id`, additive tick/coverage/per-family/suppression/transition counters, last-tick snapshot columns, and `updated_at`).
- Added explicit column-named `orion_readonly` grant script `scripts/sql/2026-12-21_grant_feeling_daily_rollup.sql` (with `SET LOCAL lock_timeout = '10s'` and defensive `REVOKE`), registered `feeling_daily_rollup` under `orion-durable-runs` in `config/integration/postgres_table_writers.yaml`, and regenerated `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`.
- Replaced whole-row overwrite persistence with an atomic SQL delta upsert (`UPSERT_FEELING_DAILY_ROLLUP_SQL`) in `services/orion-durable-runs/app/feeling_store.py` so a post-`feeling` crash or stale checkpoint can never rewind persisted daily counts backward, and wired `record_daily_rollup` / `load_feeling_rollup` into `temporal_self_graph.py` and `GET /feeling/state` in `main.py`.
- Counted `arousal_read_failed` ticks even when `seed_failed=True` so a broken arousal reader is never silently dropped from `arousal_read_failures_today`.
- Added unit and restart-safety tests in `services/orion-durable-runs/tests/test_feeling_node.py` covering delta aggregation, `seed_failed` arousal failure counting, date validation, and graceful DB failure degradation.

## Outcome moved

- `orion_readonly` observability of Feeling shadow operation on 0-transition days (issue #5636): moves from opaque silence in `temporal_self_event` to a single inspectable daily row per Denver `day_id` with explicit coverage, unread/empty source family counts, failure counts, and suppression counts.

## Current architecture

Before this patch, `feeling_node` in `services/orion-durable-runs/app/temporal_self_graph.py` only persisted `feeling_transition` rows to `temporal_self_event` when a meaningful transition cleared the gap/cap gates, leaving diagnostic counters solely in LangGraph checkpoints (unreadable by `orion_readonly`) and ephemeral `/health` snapshots.

## Architecture touched

- Postgres schema: `public.feeling_daily_rollup` (new table, owned/written by `orion-durable-runs`, read-only column grants for `orion_readonly`).
- Writer registry & role DDL: `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`.
- Durable-runs runtime: `services/orion-durable-runs/app/feeling_store.py`, `temporal_self_graph.py`, `main.py` (`GET /feeling/state`).

## Files changed

- `services/orion-sql-db/manual_migration_feeling_daily_rollup_v1.sql`: creates `public.feeling_daily_rollup` with `day_id` PK, counters, per-family JSONB maps, last-tick state, and `updated_at`.
- `scripts/sql/2026-12-21_grant_feeling_daily_rollup.sql`: explicit column-named `SELECT` grant on `public.feeling_daily_rollup` to `orion_readonly` with lock timeout and defensive revoke.
- `config/integration/postgres_table_writers.yaml`: registers `feeling_daily_rollup` under `orion-durable-runs`.
- `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`: regenerated via `orion.postgres.role_sql.render_role_sql` to grant `orion_durable_runs` DML on `feeling_daily_rollup`.
- `services/orion-durable-runs/app/feeling_store.py`: adds `UPSERT_FEELING_DAILY_ROLLUP_SQL` (atomic additive delta upsert), `LOAD_FEELING_DAILY_ROLLUP_SQL`, `advance_daily_rollup` (one tick's delta), `merge_daily_rollups` (pure mirror of the upsert for graph tests), `record_daily_rollup`, and `load_daily_rollup`.
- `services/orion-durable-runs/app/temporal_self_graph.py`: invokes `record_daily_rollup` on every Feeling tick (including `seed_failed` ticks with `arousal_read_failed`), removes dead `"feeling_rollup"` from `CARRIED_KEYS`.
- `services/orion-durable-runs/app/main.py`: includes today's `daily_rollup` in `GET /feeling/state` (fail-open with `None` on read error).
- `services/orion-durable-runs/tests/test_feeling_daily_rollup_postgres.py`: runs the real migration, grant and upsert on a throwaway Postgres (Orion r2 Q2): additive merge, a retired family key kept and visible to the reader, Python mirror equals Postgres, `orion_readonly` reads every granted column, prune keeps the first-day row.
- `.github/workflows/orion-durable-runs-tests.yml`: the migration and grant files now trigger that workflow.
- `services/orion-durable-runs/tests/test_feeling_node.py`: expands unit tests to 25 tests covering delta upsert, `seed_failed` arousal failure counting, `datetime` rejection, and fail-open `GET /feeling/state`.

## Schema / bus / API changes

- Added: Postgres table `public.feeling_daily_rollup`; additive field `daily_rollup` on `GET /feeling/state` response.
- Removed: None.
- Renamed: None.
- Behavior changed: Every `feeling` shadow tick atomically increments today's `feeling_daily_rollup` row in Postgres.
- Compatibility notes: Additive table and additive response field; `GET /feeling/state` degrades cleanly to `daily_rollup: null` if the migration has not yet been applied.

## Env/config changes

- Added keys: None.
- Removed keys: None.
- Renamed keys: None.
- `.env_example` updated: N/A (no env keys changed).
- local `.env` synced: N/A.
- skipped keys requiring operator action: None.

## Tests run

```text
PYTHONPATH=.:services/orion-durable-runs .venv/bin/pytest -q services/orion-durable-runs/tests/test_feeling_node.py
-> 25 passed in 4.07s

cd services/orion-durable-runs && PYTHONPATH=../..:. python -m pytest -q tests/test_feeling_node.py tests/test_feeling_daily_rollup_postgres.py
-> 28 passed in 7.56s (local initdb Postgres for the 3 new tests)

PYTHONPATH=. .venv/bin/pytest -q \
  tests/test_d1_swing1_role_sql.py \
  tests/test_check_postgres_table_writers.py \
  tests/test_sql_grant_scan.py \
  tests/test_sql_migration_drift_gate.py \
  tests/test_apply_orion_readonly_grant.py \
  tests/test_blind_experiment_arms_sql.py
-> 241 passed in 102.66s

.venv/bin/python3 scripts/check_attention_test_reads.py --base origin/main
-> ok: test 2026-12-b, open=True, Prime reads 49 named things
```

## Evals run

No LLM prompt/eval harness touched (pure Postgres rollup + deterministic counter aggregation). Shadow isolation gate (`check_attention_test_reads.py`) passed.

## Docker/build/smoke checks

Not yet deployed or smoke-tested on live Postgres (`UNVERIFIED` live until migration, grant, and `orion-durable-runs` restart are applied after merge).

## Review findings fixed

- Finding (MAJOR-1): `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql` was out of sync with `config/integration/postgres_table_writers.yaml`, failing `tests/test_d1_swing1_role_sql.py`.
  - Fix: Regenerated role SQL via `orion.postgres.role_sql.render_role_sql(reg, "orion-durable-runs")`.
  - Evidence: `tests/test_d1_swing1_role_sql.py` and `tests/test_check_postgres_table_writers.py` pass (241/241).
- Finding (MAJOR-2): Full-row checkpoint overwrite in `UPSERT_FEELING_DAILY_ROLLUP_SQL` could rewind persisted counters backward if `temporal_self_graph` crashed after `feeling` committed its rollup but before the graph checkpoint saved.
  - Fix: Switched `UPSERT_FEELING_DAILY_ROLLUP_SQL` to an atomic SQL additive delta upsert (`col + EXCLUDED.col`, per-family JSONB addition; `arousal_read_failures_today` is also plain addition since Orion r2 Q1) and removed dead `"feeling_rollup"` from `CARRIED_KEYS`.
  - Evidence: `test_feeling_node.py` tests delta accumulation and SQL structure (25/25 passing).
- Finding (MAJOR-3): Ticks where `seed_failed=True` and `arousal_read_failed=True` returned early before recording `arousal_read_failures_today` in the daily rollup.
  - Fix: Passed `arousal_read_failed=bundle.arousal_read_failed` through `advance_daily_rollup` and `record_daily_rollup` on `seed_failed` ticks.
  - Evidence: New unit test in `test_feeling_node.py` verifies `seed_failed=True` increments `arousal_read_failures_today` and `ticks_unknown`.
- Finding (MINOR-4 to MINOR-7): `load_feeling_rollup` lacked fail-open `try/except`; grant SQL lacked `SET LOCAL lock_timeout = '10s'` and defensive `REVOKE`; `cutoff_day` sat outside `try:`; `deserialize_daily_rollup` accepted `datetime` subclasses of `date`.
  - Fix: Hardened all four paths and added explicit unit tests.
  - Evidence: `test_feeling_node.py` (25/25) and `test_sql_grant_scan.py` + `test_apply_orion_readonly_grant.py` (241/241).

## Restart required

After merge and Juniper's explicit deploy approval (apply migration and role/grant SQL before restarting):

```bash
psql "$ORION_POSTGRES_DSN" -v ON_ERROR_STOP=1 -f services/orion-sql-db/manual_migration_feeling_daily_rollup_v1.sql
psql "$ORION_POSTGRES_DSN" -v ON_ERROR_STOP=1 -f scripts/sql/2026-12-11_create_role_orion_durable_runs.sql
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-21_grant_feeling_daily_rollup.sql
docker compose -f services/orion-durable-runs/docker-compose.yml up -d --build orion-durable-runs
```

## Orion round 2 fixes

- Q1: one definition of `arousal_read_failures_today`: +1 per counted tick whose arousal read failed. Removed the `max(prev+1, frame counter)` fold, the dead `delta_arousal_failures` param and the `arousal_read_failed` argument of `record_daily_rollup`; `merge_daily_rollups` is now plain addition and is checked against Postgres.
- Q2: real-Postgres test added (above). Stored family keys outside `EVIDENCE_FAMILIES` are now kept by `FeelingDailyRollup` and `deserialize_daily_rollup`, so `GET /feeling/state` shows them.
- Q4: the feeling node summary carries `store_warnings` (rollup read/write, Redis projection), apart from the appraisal's `frame.warnings`.
- Q5: retention 180 -> 365 days; the prune keeps the earliest row as the floor.
- Q6: `updated_at` is loaded and served; report says `day_id`.
- Code review (subagent): `GET /feeling/state` never actually served `daily_rollup`, though this report said it did. Added `_feeling_daily_rollup_today()` (fail-open, 2 s timeout) and a route test.

## Risks / concerns

- Severity: Low
- Concern: If `orion-durable-runs` restarts before `manual_migration_feeling_daily_rollup_v1.sql` is applied, daily rollup writes will log errors and `GET /feeling/state` will return `daily_rollup: null` until the migration runs (never crashing the temporal-self loop).
- Mitigation: Run the migration and grant SQL before restarting `orion-durable-runs`, as listed above.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5639
