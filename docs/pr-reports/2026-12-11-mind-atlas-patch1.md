## Why this exists

Orion's bus forgets a thought path after a day. The raw log keeps 24 hours, and the graph keeps only running averages, so there is nothing for the mind atlas to draw. This patch stores each path that hops from one organ to another, and keeps it for 180 days.

## The broader arc

The mind atlas, designed in PR #4942. That design puts the picture in the Inner Sky card and builds it from stored history. This is the storage the later picture and the later summary both read. I searched `docs/superpowers/specs/` on this branch (the spec is not here; it lives on the design branch) and the open issue list for "mind atlas".

## What came before

PR #3282 stored one row per 5-minute bucket of bus traffic, which is the table this patch adds publisher counts to. PR #4942 is the design this code follows. It is still open. This is the first code patch in that design.

## Related tickets

Issue #4988 is the live check after deploy. Issue #5014 is the path key, which has no node until a second mirror exists. The design this follows is PR #4942. I searched the issue list for "mind atlas" and did not find an older ticket for this storage.

## What this changes

A path is kept once one organ hands work to another. It closes after two quiet minutes, or when the mirror stops. Closed paths are written to `bus_tract`, one row per path, and rows older than 180 days are deleted. Each 5-minute traffic row also says who published on which channel. None of this is on the running system yet.

## What this does not do

It does not draw the atlas. It does not build the cloud, mesh, block, or cites views. It does not summarize paths into concepts. It does not fill the `calls` or `gpu` columns. Those are later patches. Windows and concepts are not stored here, and they are not pruned.

## Summary

- The bus mirror records a step before it waits on the raw log, so a slow write cannot drop a path that already arrived.
- A path exists only after a hop between two organs. The same organ and channel again only refreshes the idle clock.
- Closed paths go out once a minute, up to 500 per message, on `orion:bus:tract`. The message id is new. It is not the path's id.
- The sql writer stores one row per path and deletes rows whose start is older than 180 days.
- The mirror does not count its own path messages as traffic, hops, or new paths.
- Publisher counts, dropped-path counts, and the mirror's own path-message count are new columns on the 5-minute rollup. Old rows read as empty or zero.

## Outcome moved

A thought path can survive past the 24-hour raw log. The atlas has no rows until this is deployed, so nothing on the running system has changed.

## Current architecture

The bus mirror writes every bus message into a sqlite file that keeps 24 hours, and it publishes one 5-minute traffic summary. The sql writer stores that summary in `bus_traffic_rollup_5m`. Nothing stores the sequence of organs a single correlation id passed through.

## Architecture touched

- `orion-bus-mirror` records paths in memory and publishes batches.
- `orion-sql-writer` stores the batches and prunes them.
- Bus channel `orion:bus:tract`, kind `bus.tract.batch.v1`.
- Table `bus_tract`, plus three columns on `bus_traffic_rollup_5m`.
- The path channel is marked measurement, not experience, in `config/integration/organs.yaml`.

## Files changed

- `orion/schemas/bus_traffic.py`: path and publisher shapes, and the new rollup fields.
- `orion/schemas/registry.py`: registers those shapes.
- `orion/bus/channels.yaml`: the path channel.
- `services/orion-bus-mirror/app/tract_recorder.py`: in-memory paths.
- `services/orion-bus-mirror/app/main.py`: record the step before the log write, publish batches, drain on stop.
- `services/orion-bus-mirror/app/rate_rollup.py`: publisher counts and the two path counters.
- `services/orion-bus-mirror/app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: the six path settings.
- `services/orion-sql-writer/app/models/bus_tract.py`: the table and the 180-day delete.
- `services/orion-sql-writer/app/tract_persist.py`: one row per path, skip a duplicate.
- `services/orion-sql-writer/app/worker.py`: a batch is not stored as one row.
- `services/orion-sql-writer/app/models/bus_traffic_rollup.py`: the three new columns.
- `services/orion-sql-writer/app/settings.py`, `.env_example`: route and subscribe list.
- `services/orion-sql-db/manual_migration_mind_atlas_tract_v1.sql`: the live-table change.
- `config/integration/organs.yaml`: the path channel is not experience.
- `config/integration/postgres_table_writers.yaml`: who writes `bus_tract`.
- Tests for the recorder, the wiring, the table, and the catalog.

## Schema / bus / API changes

- Added: `BusTrafficPublishV1`, `BusTractStepV1`, `BusTractV1`, `BusTractBatchV1`. Rollup fields `publishes`, `tracts_dropped`, `self_published`. Channel `orion:bus:tract`. Table `bus_tract`.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: the mirror publishes path batches. The sql writer stores them. The mirror skips its own path channel when it counts traffic.
- Compatibility notes: the new rollup fields have defaults, so an old in-flight summary still parses. The new columns are an ALTER. `CREATE TABLE IF NOT EXISTS` would not add them to the live table. Apply the migration before the new sql writer starts, or the insert fails.

## Env/config changes

- Added keys: `MIRROR_TRACT_ENABLED`, `MIRROR_TRACT_IDLE_SEC`, `MIRROR_TRACT_SWEEP_SEC`, `MIRROR_TRACT_MAX_STEPS`, `MIRROR_TRACT_BATCH_SEC`, `MIRROR_TRACT_MAX_PENDING`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: `orion-bus-mirror` and `orion-sql-writer` (the route map and the subscribe list).
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes. New mirror keys added. The two sql-writer JSON values updated with `--force-keys` after a key diff showed the only additions were `bus.tract.batch.v1` and `orion:bus:tract`.
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=.:services/orion-bus-mirror pytest \
  services/orion-bus-mirror/tests/test_tract_recorder.py \
  services/orion-bus-mirror/tests/test_rate_rollup.py \
  services/orion-bus-mirror/tests/test_main_tract.py \
  services/orion-bus-mirror/tests/test_main_traffic_rollup.py -q
24 passed (tract wiring file after the review fix; earlier full rollup file also passed)

PYTHONPATH=.:services/orion-sql-writer pytest \
  services/orion-sql-writer/tests/test_bus_tract_sql_shape.py \
  services/orion-sql-writer/tests/test_bus_traffic_rollup_sql_shape.py \
  services/orion-sql-writer/tests/test_route_map_completeness.py -q
21 passed

PYTHONPATH=. pytest tests/test_bus_traffic_rollup_bus_catalog.py tests/test_agent_trace_schema_registry.py -q
6 passed

python scripts/check_integration_seam.py  OK (the new exemption is printed for a reviewer)
python scripts/check_postgres_table_writers.py  ok
python scripts/check_migration_required_by.py  OK
python scripts/sync_local_env_from_example.py --check  exit 0
```

## Evals run

```text
No eval for this patch. The replay eval that checks real rows is Patch 2 in the design (PR #4942). This patch only stores the rows that eval will read.
```

## Docker/build/smoke checks

```text
Not run. This patch is not deployed. The migration is not applied on the live database.
```

## Review findings fixed

- Finding: the idle sweep could drop a path while its next message was waiting on the sqlite write.
  - Fix: the path step is recorded before that write. The 5-minute counts stay after the commit.
  - Evidence: `test_tract_step_is_recorded_before_the_sqlite_write` locks that order. The wiring tests passed after the change.
- Finding: the publish test used a path id of `c1` and only checked that the envelope id was some uuid, so it did not prove the envelope id is not the path id.
  - Fix: the fixture path id is a uuid, and the test asserts the envelope id and correlation id both differ from it.
  - Evidence: `test_failed_publish_restores_the_batch_and_success_counts_self` passed.
- Finding: the rollup comment and the README said the 5-minute count matches the raw log. Path messages stay in that log and stay out of `message_count`.
  - Fix: both texts now say the path channel is stored, left out of the count, and counted in `self_published`. The day-after check compares hop ids.
  - Evidence: comment in `services/orion-bus-mirror/app/main.py` and the traffic-rollup section of that service's README.
- Finding: same-organ channel changes before the first hop were dropped, and the row still said the path was complete.
  - Fix: `step_count` includes those dropped steps, and `truncated` is true.
  - Evidence: `test_same_organ_steps_between_first_and_latest_are_counted`. 34 tract tests passed.
- Finding: a container stop never ran the shutdown drain. The mirror is process 1 and had no stop handler, so open paths died with the process and left no log.
  - Fix: SIGTERM and SIGINT cancel the mirror task, which publishes open paths. Compose allows 30 seconds for that stop. A stop logs `bus tract shutdown published N segments`.
  - Evidence: `test_stop_signal_cancels_the_mirror_task`. A real container stop is still UNVERIFIED. Issue #4988 asks for the log line, a `closed_by=shutdown` row, and an exit inside 30 seconds.
- Finding: `organ_count` includes an organ the 200-step cap then left out of the stored list. The reply had described it as the organs in the stored steps.
  - Fix: the model docstring and the README state the real rule.
  - Evidence: `test_cap_keeps_the_first_steps_and_the_last` already expects `organ_count == 6` with four organs stored.
- Finding: one prune delete ran in the same transaction as the inserts. A large backlog could roll the new rows back and then dead-letter every later batch.
  - Fix: the delete runs after the insert commits, and it deletes at most 2000 old rows per batch.
  - Evidence: `test_prune_failure_keeps_the_inserted_rows` and `test_prune_deletes_the_oldest_row_up_to_the_limit`.
- Finding: the static gate failed because the new path channel was not in the metric lock.
  - Fix: the lock now records `orion:bus:tract` as a medium addition. That is the only definition this branch changes.
  - Evidence: `python scripts/check_definition_drift.py --gate` passed after the re-lock.

## Restart required

```text
No restart required.
```

This is not deployed. When it is, apply the migration first, then restart the sql writer, then the bus mirror:

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_mind_atlas_tract_v1.sql
```

## Risks / concerns

- Severity: low
- Concern: until the migration is applied, a new sql writer will fail the rollup insert because the live table does not have the new columns.
- Mitigation: the migration file is in this patch, and the writer must not start ahead of it. Old summaries still parse, so the writer can ship before the mirror starts sending the new fields.

- Severity: low
- Concern: the path channel is a new exemption from the experience seam. A reviewer has to read it.
- Mitigation: `check_integration_seam.py` prints the exemption. No organ reads the channel.

- Issues opened: issue #4988 (live check after deploy), issue #5014 (path key has no node). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4977
