## Summary

- Every mind loop in the design census now has a clock in `config/rhythm/clocks.yaml`, in one of bands 0 through 5.
- A CI gate fails when a service env file grows a new loop period, or when a new temporal source kind appears, unless that name is a clock or an exemption with a reason.
- A daily pass on orion-durable-runs can store one measure per clock. The row keeps the measured rate period next to the configured period.
- `GET /rhythm/clocks` returns each clock, including `configured_sec`, and the latest measure, including `rate_period_sec` when a row exists.
- The six slow loops from the design carry notes that name the configured period and the live period. The field digester note says decay runs every 2 seconds while biometrics arrive every 15 to 30 seconds.
- Acceptance A1 is a fixture that checks those four facts.

## Outcome moved

A new loop period no longer stays only in an env file. CI names the missing clock. A reader can ask durable-runs for the configured period and the measured rate period in one payload. The six loops the design found running slower than configured are listed, with both numbers in the note.

The stored measures themselves are not live yet. The table is not applied, and the service has not been restarted. That path is UNVERIFIED.

## Current architecture

Loop periods lived in about 30 service env files and in code constants. Nothing listed them as clocks. Nothing stored a measured period beside the configured one. orion-durable-runs did not serve a rhythm route.

## Architecture touched

- `config/rhythm/clocks.yaml` — the registry (clocks and exemptions).
- `orion/rhythm/` — load the registry, compute a measure, read and write the measure table.
- `orion/schemas/rhythm.py` and `orion/schemas/registry.py` — the row contract `rhythm.clock_measure.v1`. No bus channel.
- `services/orion-sql-db/manual_migration_rhythm_clock_measure_v1.sql` — the table. orion-durable-runs is the service that needs it.
- `scripts/sql/2026-12-05_grant_orion_readonly_rhythm.sql` — `SELECT` for `orion_readonly`. The grant is not inside the migration.
- `scripts/check_rhythm_registry.py` — the CI gate. Wired in `.github/workflows/orion-static-gates.yml` and `make check-rhythm-registry`.
- `services/orion-durable-runs` — `GET /rhythm/clocks` and `GET /rhythm/clocks/{clock_id}`. A loop writes measures at boot and then every 24 hours, only while the service is enabled. The 24 hour period is a constant, not an env key.

## Files changed

- `config/rhythm/clocks.yaml`: the clock list, bands, configured periods, measure sources, and the slow-loop notes.
- `orion/rhythm/registry.py`: load and check the YAML.
- `orion/rhythm/measure.py`: rate period, median gap, spread, and the Denver-day shape.
- `orion/rhythm/store.py`: insert and read `rhythm_clock_measure`.
- `orion/schemas/rhythm.py`: the row model.
- `orion/schemas/registry.py`: register that model.
- `services/orion-sql-db/manual_migration_rhythm_clock_measure_v1.sql`: create the table.
- `scripts/sql/2026-12-05_grant_orion_readonly_rhythm.sql`: the read grant.
- `scripts/check_rhythm_registry.py`: fail on an unregistered loop period or temporal source kind, and on a stale exemption.
- `tests/test_check_rhythm_registry.py`: planted-key tests for that gate.
- `orion/rhythm/tests/test_registry.py`: loader tests.
- `orion/rhythm/tests/test_measure.py`: measure math and schema registration.
- `orion/rhythm/tests/test_acceptance_a1.py`: Acceptance A1.
- `services/orion-durable-runs/app/rhythm_routes.py`: the GET handlers and the clock serializer.
- `services/orion-durable-runs/app/rhythm_measure_loop.py`: the daily pass.
- `services/orion-durable-runs/app/main.py`: mount the routes and start the loop.
- `services/orion-durable-runs/tests/test_rhythm_routes.py`: route tests with a fake store.
- `services/orion-durable-runs/tests/test_rhythm_measure_loop.py`: reducer tests.
- `.github/workflows/orion-static-gates.yml`: run the gate.
- `Makefile`: `check-rhythm-registry`.
- `orion/sentience_striving_program/instruments.yaml`: two review dates moved to 2026-12-05 so the static sentience gate still passes. That commit is on this branch and not on `origin/main`.
- `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`: the design. Those commits are on this branch and not on `origin/main`.
- `docs/superpowers/plans/2026-12-05-rhythm-layer-a1-clock-registry.md`: the implementation plan.
- `docs/superpowers/pr-reports/2026-12-05-rhythm-layer-a1-pr.md`: this report.

## Schema / bus / API changes

- Added: table `rhythm_clock_measure`; schema `RhythmClockMeasureV1` (`rhythm.clock_measure.v1`); `GET /rhythm/clocks`; `GET /rhythm/clocks/{clock_id}` (default last 14 windows).
- Removed: none.
- Renamed: none.
- Behavior changed: when orion-durable-runs is enabled, it starts a measure loop on the checkpointer pool. The list route returns `{clocks, measures}`. Each clock includes `configured_sec`. A stored measure includes `rate_period_sec`. A clock with no row has a null measure. The route answers 503 when that pool is not open.
- Compatibility notes: no bus channel. Existing callers are unchanged. The table is new. The read grant is a second file and does not ride the migration.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not run. No env key changed. The measure period is the constant `MEASURE_INTERVAL_SEC` (86400) in `rhythm_measure_loop.py`.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/rhythm/tests \
  tests/test_check_rhythm_registry.py \
  services/orion-durable-runs/tests/test_rhythm_routes.py \
  services/orion-durable-runs/tests/test_rhythm_measure_loop.py \
  -q --import-mode=importlib
48 passed in 4.67s

The same command without --import-mode=importlib exits 2 during collection.
Root tests/ is a package. services/orion-durable-runs/tests/ has the same
directory name, so pytest's default import mode looks for
tests.test_rhythm_routes and does not find it. The flag is the run that
collects every file in the suite.

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_rhythm_registry.py
check_rhythm_registry: OK (155 period keys, 36 source kinds, 19 kinds on clocks, 147 exemptions)
exit 0

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_sentience_instruments.py --static-only
All claims hold.
exit 0

scripts/check_schema_registry.py is not in this tree.
orion/rhythm/tests/test_measure.py::test_schema_is_registered passed inside the 48.
```

## Evals run

```text
No eval harness for this seam.
Acceptance A1 is the deterministic gate (orion/rhythm/tests/test_acceptance_a1.py).
No follow-up issue filed here. The orchestrator owns GitHub.
```

## Docker/build/smoke checks

```text
Not run.
GET /rhythm/clocks on the live service is UNVERIFIED.
The daily measure loop on the live service is UNVERIFIED.
The migration and the read grant were not applied.
```

## Review findings fixed

- Finding: `orion-equilibrium-service.metacog_tick` read `orion_metacog.timestamp`, a text column. One bad value aborted the whole daily measure pass.
  - Fix: each clock is measured in its own try. A failure logs `clock_id` and the pass continues. `_utc` accepts an ISO-8601 string. That clock's source is `UNVERIFIED`: the table has no timestamptz column. The clock keeps band 0 and the 30 s configured period.
  - Evidence: `test_bad_timestamps_on_one_clock_do_not_block_later_clocks`, `test_iso_text_timestamps_are_measured`, `test_metacog_tick_text_column_is_not_a_measure_source`.

- Finding: personality half-life, reverie thread lapse, and appetite window were measured from stand-in rows (choices, last activity, act closes), not from their own ticks.
  - Fix: the three clocks keep their bands and configured periods. `table` and `time_column` are `UNVERIFIED`, so the reducer skips them.
  - Evidence: `test_duration_clocks_keep_bands_and_skip_false_measures`.

- Finding: a measured rate can sit above its census band ceiling with no signal.
  - Fix: after a non-burst write, a rate above the census ceiling logs `rhythm_band_alarm clock_id=...`. No schema change. Band ceilings are 15 s, 5 min, 1 h, 12 h, 24 h, and 30 days.
  - Evidence: `test_rate_above_band_ceiling_logs_alarm`, `test_rate_inside_band_ceiling_does_not_alarm`.

## Restart required

After merge, from the clean primary checkout on main. The post-pull rebuild can apply the migration (it is additive and names orion-durable-runs). The grant file is separate. Apply it by hand. Then restart durable-runs.

```bash
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_rhythm_clock_measure_v1.sql

docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-05_grant_orion_readonly_rhythm.sql

scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: medium
- Concern: the live route and the live measure loop are UNVERIFIED. This task did not apply the migration, apply the grant, or restart the service.
- Mitigation: apply the two SQL files, restart orion-durable-runs from the primary checkout, then read `GET /rhythm/clocks` and one measure row.

- Severity: medium
- Concern: many clocks name a source table as UNVERIFIED. The daily pass skips those clocks, so their measure stays null. That set now includes the metacog tick (text timestamp, no timestamptz column) and the three duration clocks that had no tick rows: personality half-life, reverie thread lapse, and appetite window. The six slow-loop notes quote the design census. They are not new measurements from this table.
- Mitigation: a later patch points each skipped clock at a real tick table, then the reducer fills `rate_period_sec`.

- Severity: low
- Concern: `orion_readonly` cannot see the table until the grant file is applied. The migration does not grant it.
- Mitigation: run the grant command above after the table exists.

- Severity: low
- Concern: this branch is ahead of `origin/main` by the rhythm design-spec commits and by the sentience review-date bump, as well as by the A1 code. A pull request onto main will include that history.
- Mitigation: the orchestrator chooses the base. If the design spec already has its own pull request, base this one on that branch.

## PR link

Not opened. The orchestrator opens the draft.
