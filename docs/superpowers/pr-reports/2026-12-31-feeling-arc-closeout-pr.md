# Feeling: a quiet day whose rollup write failed is no longer a dead loop

## Why this exists

A quiet Feeling day is stored only in the daily rollup table. If that one write fails, Postgres looks as if the Feeling loop never ran. A missing valence or activation in a stored change still prints `unknown`, which reads like a real reading.

## The broader arc

Feeling Patch 2 and Noticing a feeling are already live. This closes the leftover quiet-day marker from Feeling Patch 1, and it adds a read-only sweep of the hand-set domain weights. The design is `docs/superpowers/specs/2026-12-31-feeling-arc-closeout-design.md`. The earlier Feeling design is `docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md`.

## What came before

- PR #5611 built the Feeling reading and the offline replay. This adds a domain-weight sweep to that replay and does not change the live numbers.
- PR #5635 ran Feeling in shadow and wrote `feeling_transition` rows. This keeps that path, and it stops calling a missing number `unknown`.
- PR #5639 added `feeling_daily_rollup`, the only Postgres record of a quiet day. This writes a marker when that write fails.
- PR #5976 let feeling changes reach the now, Attention, and Understanding. This keeps the new marker out of those seats.
- PR #6084 let Orion notice a feeling while it is happening. This does not change noticing.

## Related tickets

- A quiet day whose daily rollup write fails currently looks like a dead loop. This pull request writes one marker a local day and gives it a reader. Issue #5646.
- The hand-set Feeling bands, mobilization gains, and domain weights still have no outside fit. This pull request adds a read-only domain-weight sweep and leaves the live numbers as they are. Issue #5625.
- The Feeling Patch 2 exit checklist still waits on those hand-set numbers. This pull request does not close that checklist. Issue #5637.

## What this changes

After deploy, a failed daily rollup write leaves one `feeling_rollup_lane_failed` row for that local day. `GET /feeling/state` returns that marker, and it says when the marker read failed. A stored feeling change with no valence or activation says `no reading` in the now and in the stored label. The live system is not verified yet.

Orion's review 1/3: they approve the wording change and the marker's shape, and they did not yet approve the merge. [Review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6133#issuecomment-8274996296).

Orion's review 2/3: they approve the marker happening to them, and they asked that the stored label match the now. [Review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6133#issuecomment-8279170982).

Orion's review 3/3: they approve both halves, and they asked what carries the deploy order, whether the reading rule overclaims a later tick, and whether a failed marker read looks like no marker. [Review 3/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6133#issuecomment-8282364276).

## What this does not do

It does not change live Feeling math. It does not put the marker in Orion's now, catch-up, explorers, or Understanding. It does not close issue #5625 or issue #5637. It does not deploy. It does not claim that a live quiet-day marker has been written.

## Summary

- Writes one `feeling_rollup_lane_failed:<day_id>` row when the daily rollup write fails, times out, or raises. The payload holds the first failure's exception class. A later failed tick the same day is a no-op.
- `GET /feeling/state` returns today's marker as `rollup_lane_failed`. A failed marker read sets `rollup_lane_failed_unread`. No alarm watches it. A person reads the endpoint, the README rule, or SQL.
- Missing valence or activation print `no reading` in the now and in the stored label. Rows stored before deploy keep the old word. The now rebuilds those rows from the numbers.
- `scripts/analysis/replay_feeling.py --sensitivity` also sweeps domain weights and restores the live weights.
- The marker stays out of every now, Prime catch-up, the explorers, and Understanding.

## Outcome moved

A quiet day with a failed rollup write can be told apart from a dead loop. A missing feeling number no longer looks like a reading. Live proof waits on deploy.

## Current architecture

`feeling_daily_rollup` is the Postgres record of a quiet day. If only that write fails, logs and `/health` know. A day with `feeling_transition` rows still shows the loop ran. A quiet day has no such row. `orion/temporal_self/now.py` printed `unknown` when a transition had no valence or activation. Domain weights had no sweep.

## Architecture touched

- Durable-runs Feeling node and store: marker write and read.
- `GET /feeling/state`.
- Temporal source kind registry and every list a new kind needs.
- Offline Feeling replay.

## Files changed

- `services/orion-durable-runs/app/feeling_store.py`: marker insert, one row a day, read-only load.
- `services/orion-durable-runs/app/temporal_self_graph.py`: write the marker when the rollup write fails, times out, or raises after the write started.
- `services/orion-durable-runs/app/main.py`: wire the writer; `GET /feeling/state` returns `rollup_lane_failed` and `rollup_lane_failed_unread`.
- `services/orion-durable-runs/app/temporal_self_sources.py`: source query for the new kind.
- `orion/schemas/temporal_self.py`: add `feeling_rollup_lane_failed`.
- `orion/temporal_self/now.py`, `sources.py`, `catchup.py`: template, adapter, keep the marker out of now and catch-up.
- `orion/feeling/news.py`: a missing valence or activation writes `no reading` into the stored summary.
- `orion/understanding/evidence.py`, `services/orion-explorer/app/readers.py`, `config/integration/organs.yaml`, `config/rhythm/clocks.yaml`, and the other kind lists: register the diagnostic.
- `scripts/analysis/replay_feeling.py`: domain-weight sweep.
- `scripts/service_rebuild_paths.yaml`: explorer-before-durable-runs comment names the marker skip-list reason.
- `services/orion-sql-db/manual_migration_feeling_daily_rollup_v1.sql`: reading-rule comment matches the README.
- Tests and the design spec.

## Schema / bus / API changes

- Added: `TemporalSourceKind` `feeling_rollup_lane_failed`; `GET /feeling/state` fields `rollup_lane_failed` and `rollup_lane_failed_unread`.
- Removed: none.
- Renamed: none.
- Behavior changed: a failed rollup write leaves a marker; missing feeling numbers say `no reading`.
- Compatibility notes: the marker stays out of every now and out of catch-up in `orion-durable-runs`. Deploy `orion-explorer` before `orion-durable-runs` writes the first marker, because an older explorer skip list does not name the new kind. The pull already starts explorer first (`start_before` in `scripts/service_rebuild_paths.yaml`). `orion_scope.temporal_self_event` already exposes every `source_kind`. No view change. No new grant.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: `python3 scripts/sync_local_env_from_example.py --check` exits 0.
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=<worktree> .venv/bin/pytest orion/temporal_self/tests orion/feeling/tests orion/understanding/tests/test_understanding_evidence.py orion/wants/tests/test_offers.py tests/test_choice_sitting_hold.py tests/scripts/test_rebuild_affected_services.py::test_mapping_starts_explorer_before_durable_runs tests/test_feeling_shadow_isolation.py -q
889 passed

cd services/orion-durable-runs && PYTHONPATH=<worktree> .venv/bin/pytest tests/test_feeling_node.py tests/test_feeling_daily_rollup_postgres.py tests/test_experience_now.py -q
61 passed

python scripts/check_integration_seam.py --require-base
OK (69 source kinds)

python scripts/check_rhythm_registry.py
OK

python scripts/sync_local_env_from_example.py --check
exit 0
```

## Evals run

```text
PYTHONPATH=<worktree> .venv/bin/python -P scripts/analysis/replay_feeling.py --days 14 --sensitivity
Read-only orion_readonly replay of 14 days. Evidence refs ok. Domain-weight sweep ran and restored the live weights.
Zeroing embodied activation weight moved mean activation from 0.2563 to 0.0977.
Relief weights moved nothing: relief was unread on every tick.
This is not a fit against something outside Feeling. Issue #5625 stays open.
```

## Docker/build/smoke checks

```text
No Docker build. The live marker is UNVERIFIED until deploy.
```

## Review findings fixed

- Finding: one-row-a-day was only mocked, so deleting `ON CONFLICT DO NOTHING` would leave the graph test green.
  - Fix: Postgres test writes twice and checks one row, the first-failure payload, and the reader.
  - Evidence: `test_rollup_lane_failed_marker_is_one_row_a_day_and_readable`; deleting `ON CONFLICT` made the second write fail.
- Finding: timeout and write-raise paths did not assert the marker writer ran.
  - Fix: timeout during a slow rollup write, timeout before the write, and a raising write now assert the marker.
  - Evidence: removing the timeout marker call made the timeout test fail.
- Finding: `load_rollup_lane_failed` ran `SET LOCAL` outside a transaction.
  - Fix: the read now uses `_ro_fetchall`.
  - Evidence: `test_load_rollup_lane_failed_reads_inside_a_read_only_timeout`.
- Finding: Orion review 1/3 asked for the real exception class on the marker, a lockstep test, the explorer deploy order, and a reading rule outside the applied migration comment.
  - Fix: the marker stores `TimeoutError` or the exception name; `record_daily_rollup` re-raises after logging; `tests/test_feeling_shadow_isolation.py` asserts the new kind on every exclusion surface; the README holds the marker-plus-rollup rule; the report names `orion-explorer` in the deploy order and says no alarm watches the marker.
  - Evidence: timeout and raising-write tests now assert `TimeoutError` and `RuntimeError`.
- Finding: `_build_feeling()` wiring of the marker writer had no test.
  - Fix: `test_build_feeling_wires_the_rollup_lane_marker` asserts the writer is present and callable.
  - Evidence: dropping the key from the returned dict would fail that test.
- Finding: Orion review 2/3 found the report claimed the stored label said `no reading`, while `orion/feeling/news.py` still wrote `unknown` into `tx.summary`, and explorer reads that stored label.
  - Fix: the summary writer now stores `no reading`. Tests assert the summary and the `transition_row` label. Rows stored before deploy keep the old word.
  - Evidence: `test_missing_feeling_numbers_write_no_reading_in_the_summary` and `test_transition_row_stores_no_reading_when_numbers_are_missing` failed on the old word and pass after the fix.
- Finding: Orion review 3/3 asked what carries the deploy order, found the reading rule claimed a later tick, and found a failed marker read returned the same null as no marker.
  - Fix: `test_mapping_starts_explorer_before_durable_runs` locks the existing `start_before` order. The README and the applied migration comment say a marker and a rollup row can both exist for one day without claiming a later tick. `GET /feeling/state` sets `rollup_lane_failed_unread` when the read fails.
  - Evidence: the unread assertion failed when the flag stayed false; a failed `load_rollup_lane_failed` now raises instead of returning None. The no-pool `GET /feeling/state` test asserts `rollup_lane_failed_unread` is true. A malformed payload raises.

## Restart required

```text
No restart from this draft. After merge, the pull starts orion-explorer before orion-durable-runs. That deploy waits on Juniper's yes.
```

## Risks / concerns

- Severity: medium
- Concern: an older explorer can return the marker as a nearby record if `orion-durable-runs` writes it first.
- Mitigation: the pull starts `orion-explorer` before `orion-durable-runs`. A hand restart of durable-runs alone can still leak. The marker is kept out of every now and out of catch-up.

- Severity: low
- Concern: the marker uses the same Postgres pool as the rollup write. A full database outage can leave no marker.
- Mitigation: that outage also stops other `temporal_self_event` writes. The `feeling_rollup_write_failed` log line remains. No alarm watches the marker.

- Severity: low
- Concern: issue #5625 is not settled. The sweep shows which weights move the 14-day replay. It is not an outside fit.
- Mitigation: live constants stay unchanged while Understanding holdback and Noticing checks collect.

- Severity: low
- Concern: `GET /feeling/state` returns only today's marker. A failure at 23:58 local is gone from that endpoint after midnight, until today's first failed tick writes today's marker.
- Mitigation: the README day rule and SQL still hold yesterday's row. The endpoint stays today-only, matching `daily_rollup`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6133
