# PR report: Close Layer A1

Fixes #4499 Fixes #4500 Fixes #4501 Fixes #4502 Fixes #4503 Fixes #4504

## Summary

- The daily clock census now collapses ticks in SQL and checks the checkpointer pool out one statement at a time.
- Measure rows older than 30 days are deleted after the pass writes. The kill switch stays off in the example file.
- Phase is counted from the Unix epoch using the median tick gap, so a missed tick does not move it, and two Denver days of the same rhythm share a phase.
- Every `temporal_self_event` clock names `correlation_id` as its tick id.
- One census experience per Denver day is written into the now when at least one clock was measured. A pass that only skipped writes nothing. The read-back is an exemption: the census does not choose from other organs' experiences.
- `orion_readonly` can SELECT the source tables. Checked live 2026-12-06 21:38 UTC: every grant row is true, including `vision_scene_inventory`. `public.temporal_self_event` stays false. `orion_scope.temporal_self_event` is true.

## Outcome moved

A full pass no longer pulls every source row into Python. A regular clock's phase no longer slides when the window moves one Denver day, and a missed tick does not move it either. Orion can SELECT the source tables. Privileges were checked live on 2026-12-06 21:38 UTC. Perception of the census in the now is UNVERIFIED until the chronicle writes a measured row and the now readers are rebuilt.

## Current architecture

Layer A1 (PR #4484) writes one `rhythm_clock_measure` row per clock per Denver day. The pass SELECTs every source row into Python, holds one checkpointer-pool connection for the whole pass, and counts phase from the sliding window start. Nothing prunes the table. The now never hears that a pass ran. `orion_readonly` can read the measure table and not the source tables.

## Architecture touched

- orion-durable-runs measure loop, settings, and the chronicle reader
- `config/rhythm/clocks.yaml` and `config/integration/organs.yaml`
- `TemporalSourceKind` value `rhythm_measure`
- grant file for the source tables

No bus channel. No A2 graph.

## Files changed

- `services/orion-durable-runs/app/rhythm_measure_loop.py`: SQL collapse, per-statement pool checkout, retention delete, pass log
- `orion/rhythm/measure.py`: phase from the Unix epoch; aggregate row matches the SQL
- `orion/rhythm/store.py`: delete rows older than the cutoff
- `orion/rhythm/registry.py`: a `temporal_self_event` clock must name `correlation_id` or `source_ref`
- `config/rhythm/clocks.yaml`: tick keys; exemptions for `rhythm_measure` and `project_step`
- `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_sources.py`: one census experience
- `config/integration/organs.yaml`: organ `rhythm`, with an exempt read
- `scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql`: SELECT for the source tables
- `services/orion-durable-runs/.env_example`, `settings.py`, `docker-compose.yml`: `RHYTHM_MEASURE_RETENTION_DAYS`
- tests for the phase, the tick collapse, the pool checkout, the grant list, and the census event

## Schema / bus / API changes

- Added: `TemporalSourceKind` value `rhythm_measure`. One event per Denver day, id `rhythm_measure:<window end>`.
- Removed: none
- Renamed: none
- Behavior changed: `last_event_phase` is counted from 1970-01-01 UTC using the median tick gap, not the mean rate and not `window_start`. A window with `measured_count` 0 writes no census event. The measure query returns one aggregate row, not the source rows. Prune runs after the writes.
- Compatibility notes: an old reader that validates the kind list will reject a now that contains `rhythm_measure`. Deploy the now's readers with this commit before the chronicle writes the first census event.

## Env/config changes

- Added keys: `RHYTHM_MEASURE_RETENTION_DAYS` (default 30). 0 keeps every row.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes, default 30. `RHYTHM_MEASURE_ENABLED` stays false.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: `--all-keys orion-durable-runs` added `RHYTHM_MEASURE_RETENTION_DAYS=30` on the primary checkout. It left the live `RHYTHM_MEASURE_ENABLED=true` alone.
- skipped keys requiring operator action: none for this change. `--check` recorded ok for this HEAD.

## Tests run

```text
pytest orion/rhythm/tests/test_measure.py orion/rhythm/tests/test_registry.py orion/rhythm/tests/test_acceptance_a1.py services/orion-durable-runs/tests/test_rhythm_measure_loop.py services/orion-durable-runs/tests/test_rhythm_routes.py orion/temporal_self/tests/test_sources.py orion/temporal_self/tests/test_now.py orion/temporal_self/tests/test_goal_episode_source.py tests/test_check_integration_seam.py
70 passed (rhythm + durable-runs rhythm + acceptance), then 92 passed (temporal self + integration seam tests), then the census adapter test passed again after the burst-count fix.

python scripts/check_rhythm_registry.py
OK (155 period keys, 38 source kinds, 19 kinds on clocks, 149 exemptions)

python scripts/check_integration_seam.py
OK (19 organs). One new exemption: organs.rhythm.exempt_read

python scripts/check_env_template_parity.py
PASS

python scripts/check_service_env_compose_parity.py orion-durable-runs
OK

Round 3 (2026-12-07), from this worktree. POSTGRES_URI was set only so importing app.main can build Settings. This worktree has no service .env.
144 passed: orion/rhythm/tests/test_measure.py, orion/temporal_self/tests/test_sources.py, orion/temporal_self/tests/test_now.py, services/orion-durable-runs/tests/test_rhythm_measure_loop.py, services/orion-durable-runs/tests/test_rhythm_routes.py, services/orion-thought/tests/test_reverie_question_cites.py
16 passed: services/orion-hub/tests/test_curiosity_now.py
19 passed: services/orion-durable-runs/tests/test_dream_carry_now.py
```

## Evals run

```text
No eval harness covers the measure aggregate. Gate tests cover the math, the SQL shape, the phase across two Denver days, and the pool checkout. A live pass timing is UNVERIFIED.
```

## Docker/build/smoke checks

```text
Not run. This patch does not deploy. The live measure flag is already true; the new code runs only after a rebuild from main.
```

## Review findings fixed

- Finding: a skipped clock is also `burst`, so the census label counted it twice.
  - Fix: the burst count requires `skip_reason IS NULL`.
  - Evidence: `test_rhythm_measure_is_one_census_per_window` asserts that SQL fragment.
- Finding: `project_step` was a source kind with no clock and no exemption, so `check_rhythm_registry` was already red on this base.
  - Fix: exemption `temporal_kind:project_step` with a reason.
  - Evidence: `check_rhythm_registry.py` prints OK.

## Restart required

Apply the SQL before the durable-runs rebuild. The pass omits a missing column, so an old table does not kill the pass. It also will not write the span or carry a phase until the column exists.

Post-pull auto-apply runs `services/orion-sql-db/*.sql` in filename order, from the clean primary checkout on `origin/main`. A refused file holds every later file. The phase-check rewrite is not in that directory, so it cannot hold the vision index.

```bash
# After merge, from the clean primary checkout on origin/main.
# Rebuild the now's readers in the same rollout, before durable-runs restarts.
# thought drops one bad now item instead of blanking the read. That code is
# UNVERIFIED until this rebuild.
scripts/safe_docker_build.sh orion-thought up
scripts/safe_docker_build.sh orion-hub up
scripts/safe_docker_build.sh orion-mind up
scripts/safe_docker_build.sh orion-prediction up
scripts/safe_docker_build.sh orion-durable-runs up

# 1. Table. Only if rhythm_clock_measure does not exist. The live table exists.
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_rhythm_clock_measure_v1.sql

# 2. Additive columns. Auto-applies on merge. Hand-apply to get phase_carried_from
# before that. ADD COLUMN IF NOT EXISTS. Live already has source_first_tick_at
# and source_coverage_sec. phase_carried_from is not on the live table.
# This session did not apply it.
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_rhythm_clock_measure_v2.sql

# 3. Vision index. Auto-applies. CREATE INDEX CONCURRENTLY. Do not wrap in
# BEGIN/COMMIT. Live index already exists (read 2026-12-07). A second apply is a no-op.
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_vision_scene_inventory_observed_at_idx.sql

# 4. Hand only. Not auto-applied, and it does not hold file 3.
# DROP CONSTRAINT + ADD CONSTRAINT ... NOT VALID. No VALIDATE CONSTRAINT:
# old rows can store a phase whose median gap is under 30 s, and VALIDATE would fail.
# The drift checker does not read pg_constraint. After apply, verify:
#   SELECT conname, convalidated
#   FROM pg_constraint
#   WHERE conrelid = 'public.rhythm_clock_measure'::regclass
#     AND conname IN (
#       'rhythm_clock_measure_regular_phase',
#       'rhythm_clock_measure_coverage'
#     );
# Expect 2 rows. convalidated = false is the NOT VALID state.
# Live already has both checks, NOT VALID, with median gap >= 30 (read 2026-12-07).
# This session did not re-run this file. Re-running drops and re-adds the same checks.
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-07_rhythm_clock_measure_phase_check.sql

# Grant file. Applied live 2026-12-06. Command if a fresh database needs it.
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql
```

## Risks / concerns

- Severity: medium
- Concern: the grant was checked live on 2026-12-06. Whether a cold aggregate finishes inside the 120 second statement timeout is still UNVERIFIED. Live rows with `skip_reason=statement_timeout`: 0.
- Mitigation: the pass logs `elapsed_sec` and `peak_rows`. One clock that times out returns its pool connection before the next clock. Read one pass log after the rebuild.

- Severity: low
- Concern: two tick ids that share only a non-minimal timestamp stay two ticks. The full union-find still lives in `collapse_to_ticks` for tests. The SQL groups by tick id, then by time.
- Mitigation: the case Orion measured is many stamps on one `correlation_id`. That collapses.

- Severity: medium
- Concern: live `rhythm_clock_measure` has 0 rows with `skip_reason=statement_timeout` (read 2026-12-07). The store path is tested. A live timeout write is UNVERIFIED.
- Mitigation: one clock that times out returns its pool connection before the next clock. Read `skip_reason` after a cold vision scan once the new code is deployed.

- Severity: medium
- Concern: `phase_carried_from` is not on the live table. Until v2 is applied, the pass omits the three optional columns and does not copy yesterday's phase.
- Mitigation: Juniper applies v2 by hand. `ADD COLUMN IF NOT EXISTS` leaves the two span columns that are already there.

## Recommended next

A2's first patch is the edge table, not the graph engine.

Add `experience_edge` (from ref, to ref, kind, weight, evidence ref, who wrote it, when). One writer turns one existing cite into one `cites` row. Postgres is the record. Do not build the FalkorDB projection, the backfill, or a replicant in that patch. The check is: a cite you already know is one row you can SELECT, and a missing cite does not invent an edge.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4528

## Orion round 2 (PR #4528)

- A clock that hits `statement_timeout` stores `skip_reason=statement_timeout`.
- `vision_scene_inventory(observed_at)` index is a new migration. The census filters `observed_at` alone. The existing `(stream_id, observed_at)` index cannot serve that. Live re-run on 2026-12-07 (warm cache, index not applied): 301,378 rows in 1.636s. The cold 125.9s scan is still the reason for the index. The index itself is UNVERIFIED live until the migration is applied by hand outside a transaction.
- Phase: fresh when spread < 0.9 and median gap ≥ 30s. Null when spread ≥ 1 or the gap is under 30s. Spread in [0.9, 1) keeps yesterday's phase, else null.
- `RHYTHM_CENSUS_EMIT_ENABLED` defaults false. The measure table can be written. The chronicle does not insert `rhythm_measure` until the flag is on. Live `.env` stays false.
- The experience payload keeps id, rate, median gap, spread, phase, burst, and skip reason. Hourly shares stay on the measure row.
- `exempt_read` says the 46 rows exist. The wait is reader rebuilds.
- `source_first_tick_at` and `source_coverage_sec` are columns (v2 migration). 30-day retention stays. Overlapping 14-day windows make day-over-day deltas weak.
- #4501 registry side names `tick_key`. 18 kinds are `pending_producer` because live `correlation_id` is null. Only `prime_thought` collapses. Producer stamps are issue #4566. `Fixes #4501` does not close that producer work.

## Orion round 3 (PR #4528)

- The phase-check rewrite moved to `scripts/sql/2026-12-07_rhythm_clock_measure_phase_check.sql`. It is hand-apply only. It is not in the auto-apply filename queue, so it cannot hold `manual_migration_vision_scene_inventory_observed_at_idx.sql`. v2 is `ADD COLUMN` only and sorts before that index.
- The gap rule is 30 seconds. `PHASE_MIN_GAP_SEC` is 30.0. The SQL check uses `>= 30` and `< 30`. A test reads the constant and the migration text. 60 was not the design. `attention_frames` (~2 s) and `vision_scene_inventory` (~5 s) sit under 30 s, and their last-tick fraction is not a usable phase.
- A copied phase records `phase_carried_from`. The copy stops when that origin is more than 2 Denver days before the current window. The census label says how many clocks carried a phase. The payload adds the span columns and the carry age when they are present. One chronicle event per `window_end`.
- A bad now item is dropped in thought, hub, and the dream reader. The rest of the now stays.
- `GET /rhythm/clocks` includes `census_emit_enabled`, read from settings. The live flag is `RHYTHM_CENSUS_EMIT_ENABLED=false` on the host bind `services/orion-durable-runs/.env`. It was not turned on. Orion cannot see that file. The JSON field is UNVERIFIED until durable-runs is rebuilt.
- Read-only live check, 2026-12-07: span columns present, `phase_carried_from` absent, both new checks present and `convalidated=false`, vision index present, `statement_timeout` rows = 0. This session applied no SQL.

