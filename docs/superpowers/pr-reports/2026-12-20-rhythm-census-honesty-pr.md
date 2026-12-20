## Why this exists

The daily clock census could misreport two kinds of missing data as ordinary fourteen-day rhythm. When a real table returned zero rows inside the fourteen-day window, the measure pass stored `skip_reason` as null, so a stopped writer looked measured and quiet instead of skipped. When a table only held a few days of rows inside that fourteen-day window, nothing compared the covered span to the window length, so a three-day retention table read the same as fourteen full days.

## The broader arc

This is Layer A1 of the mind-rhythm design: one registry of Orion's clocks (`config/rhythm/clocks.yaml`) and a daily measure of how often each clock actually fires. The design lives in `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`, opened as PR #4204. The registry, measure pass, and census experience shipped in PR #4484 and PR #4859; this pull request closes two honesty gaps in what those measures report.

## What came before

PR #4204 defined the six-band clock census and fixed fourteen-day measure window. PR #4484 built the registry, the `rhythm_clock_measure` table, and the daily measure pass in `orion-durable-runs`. PR #4859 turned on the daily `rhythm_measure` experience event in the chronicle and added per-clock band verdicts. PR #4981 wired six more real source tables into the census, and PR #5051 fixed percent-sign escaping in clock filters so `reminiscence` could run. This pull request follows those patches by making zero-row tables explicit skips and flagging short coverage spans.

## Related tickets

A clock whose real source table returns zero rows in the window is stored with a null skip reason, making a stopped writer look measured and quiet: issue #4998.

The rhythm census stores how many seconds a clock's rows spanned, but never compares that span to the fourteen-day window, so a short-retention table reads as fourteen days of rhythm: issue #5010.

## What this changes

A real table that returns zero rows in the fourteen-day window now stores `skip_reason = "no_rows"` instead of null, while a clock with one real tick stays a non-skipped burst (`silent`). The daily pass counts `no_rows` clocks under `skipped` and `skipped_reasons` (and reports them on `/health`), `GET /rhythm/clocks` reports them as `skipped`, and the chronicle `rhythm_measure` event counts them as skipped rather than measured or unwired.

Every measured (non-burst, non-skipped) clock now computes `coverage_share` (`source_coverage_sec / window_length_sec`) and `partial_coverage` (`true` when `coverage_share < 0.5`, meaning less than seven days of a fourteen-day window). Short-coverage clocks such as `orion-attention-runtime.attention_frames` (~21.7% on 2026-12-11) and `orion-field-digester.receipt_poll` (~21.4% under 72-hour retention) are marked on `MeasureResult`, enforced by `RhythmClockMeasureV1`, derived on read in `orion/rhythm/store.py` (including for historical rows), surfaced on `GET /rhythm/clocks` and `GET /rhythm/clocks/{clock_id}`, logged and exposed on `/health` during the measure pass, and included with a `partial_coverage_count` and label count on the `rhythm_measure` chronicle event.

## What this does not do

It does not add a database column, SQL migration, or role grant: `rhythm_clock_measure` already stores `window_length_sec` and `source_coverage_sec`, and `orion_readonly` already holds `SELECT` on the table. It does not reject historical pre-patch database rows that have `tick_count = 0` and `skip_reason = null` when reading them back through `RhythmClockMeasureV1`. It does not deploy or restart `orion-durable-runs`, so the live census path is `UNVERIFIED` until `orion-durable-runs` is rebuilt and runs its next daily pass.

## Summary

Fixes #4998.
Fixes #5010.

- Added `NO_ROWS_SKIP_REASON = "no_rows"`, `PARTIAL_COVERAGE_THRESHOLD = 0.5`, `coverage_share()`, and `is_partial_coverage()` to `orion/rhythm/measure.py`, and attached `skip_reason`, `coverage_share`, and `partial_coverage` to `MeasureResult` for both `measure_ticks()` and `measure_from_aggregate()`.
- Added `coverage_share` and `partial_coverage` to `RhythmClockMeasureV1` (`orion/schemas/rhythm.py`) with validation rejecting any non-burst short-coverage measure that omits `partial_coverage=True`, while staying backward-compatible with pre-existing stored rows (`tick_count=0, skip_reason=None`, or pre-v2 null `source_coverage_sec`) and zero-length windows.
- Updated `orion/rhythm/store.py` (`measure_from_row`) to derive `coverage_share` and `partial_coverage` from stored `source_coverage_sec` and `window_length_sec` on every read.
- Updated `services/orion-durable-runs/app/rhythm_measure_loop.py` to persist `skip_reason="no_rows"` for zero-row real tables (skipping the unnecessary `_previous_phase` query and counting them in `skipped` / `skipped_reasons`), log `rhythm_partial_coverage`, and expose `partial_coverage` on `MeasurePass` and `RhythmMeasureLoop.health()["last"]`.
- Updated `services/orion-durable-runs/app/rhythm_routes.py`, `services/orion-durable-runs/app/temporal_self_sources.py`, `services/orion-durable-runs/evals/fixtures/temporal_self_source_tables.sql`, and `orion/temporal_self/sources.py` so both `GET /rhythm/clocks` and the `rhythm_measure` chronicle experience expose `coverage_share`, `partial_coverage`, and `partial_coverage_count`.

## Outcome moved

Failure modes removed:
1. A stopped writer whose table exists no longer stores `skip_reason = null` and no longer counts as measured in the daily pass, `/rhythm/clocks`, or the `rhythm_measure` chronicle event.
2. A measured clock covering less than half of its window (`source_coverage_sec / window_length_sec < 0.5`) can no longer be validated, served, or chronicled without an explicit `partial_coverage` flag and `coverage_share`.

Live runtime verification after deploy: `UNVERIFIED` (no container build or restart run in this worktree).

## Current architecture

Before this patch, `measure_from_aggregate()` in `orion/rhythm/measure.py` returned `burst=True` and no skip reason when `tick_count == 0`, and `_measure_clock()` in `services/orion-durable-runs/app/rhythm_measure_loop.py` stored that row with `skip_reason=None`. `rhythm_clock_measure` stored `window_length_sec` and `source_coverage_sec`, but nothing compared them: `RhythmClockMeasureV1`, `GET /rhythm/clocks`, `MeasurePass`, and the `rhythm_measure` chronicle SQL (which did not select `window_length_sec`) emitted no partial-coverage flag or coverage share.

## Architecture touched

- `orion/rhythm/measure.py` — measure math and coverage helpers.
- `orion/schemas/rhythm.py` — `RhythmClockMeasureV1` contract and validator.
- `orion/rhythm/store.py` — read-time derivation in `measure_from_row`.
- `services/orion-durable-runs/app/rhythm_measure_loop.py` — daily measure pass, skip handling, logging, health.
- `services/orion-durable-runs/app/rhythm_routes.py` — `GET /rhythm/clocks` and `GET /rhythm/clocks/{clock_id}` summaries.
- `services/orion-durable-runs/app/temporal_self_sources.py` — `rhythm_measure` chronicle query (`window_length_sec` added to JSON object).
- `services/orion-durable-runs/evals/fixtures/temporal_self_source_tables.sql` — fixture DDL synced with live `rhythm_clock_measure.window_length_sec` column.
- `orion/temporal_self/sources.py` — `rhythm_measure` experience event payload and label.

No bus channels, no new database tables/columns, no SQL migrations, no role grants, no `.env` keys.

## Files changed

- `orion/rhythm/measure.py`: added `NO_ROWS_SKIP_REASON`, `PARTIAL_COVERAGE_THRESHOLD`, `coverage_share()`, `is_partial_coverage()`, and `skip_reason` / `coverage_share` / `partial_coverage` fields on `MeasureResult`.
- `orion/schemas/rhythm.py`: added `coverage_share` and `partial_coverage` fields and validation on `RhythmClockMeasureV1` (including `math.isfinite` guard).
- `orion/rhythm/store.py`: derived `coverage_share` and `partial_coverage` in `measure_from_row()`.
- `orion/temporal_self/sources.py`: added `coverage_share` and `partial_coverage` to `_census_clock()` and `partial_coverage_count` + label segment to `rhythm_measure()`.
- `services/orion-durable-runs/app/rhythm_measure_loop.py`: wired `no_rows` skip handling and `partial_coverage` logging/health; added `"first_tick": None` to `_empty_aggregate()`.
- `services/orion-durable-runs/app/rhythm_routes.py`: surfaced `coverage_share` and `partial_coverage` on `clock_payload()`.
- `services/orion-durable-runs/app/temporal_self_sources.py`: selected `COALESCE(window_length_sec, extract(epoch FROM (window_end - window_start)))` in `SourceQuery("rhythm_measure")`.
- `services/orion-durable-runs/evals/fixtures/temporal_self_source_tables.sql`: added `window_length_sec double precision` to the `rhythm_clock_measure` fixture table.
- `orion/rhythm/tests/test_measure.py`: updated `_same_measure` and added regression tests for issue #4998, issue #5010, single-tick burst, zero-length window, schema rejection, and historical row compatibility.
- `orion/temporal_self/tests/test_sources.py`: pinned `window_length_sec` in `SourceQuery("rhythm_measure")` and added `test_rhythm_census_marks_partial_coverage_and_counts_it`.
- `services/orion-durable-runs/tests/test_rhythm_measure_loop.py`: updated two existing tests (`test_health_records_skip_reasons` and `test_each_statement_checks_out_its_own_pool_connection`, which previously relied on zero-row windows counting as written) and added end-to-end regression tests for `no_rows` and `partial_coverage`.
- `services/orion-durable-runs/tests/test_rhythm_routes.py`: added `test_no_rows_skip_is_skipped_and_partial_coverage_is_exposed`.
- `docs/superpowers/pr-reports/2026-12-20-rhythm-census-honesty-pr.md`: this report.

## Schema / bus / API changes

- Added: `coverage_share` (`float | None`, default `None`) and `partial_coverage` (`bool`, default `False`) on `RhythmClockMeasureV1`, `MeasureResult`, `GET /rhythm/clocks` clock summaries, and `rhythm_measure` chronicle event clocks (`partial_coverage_count` on the event payload); `partial_coverage` list on `MeasurePass` and `RhythmMeasureLoop.health()["last"]`; `skip_reason = "no_rows"` value for zero-row real tables.
- Removed: none.
- Renamed: none.
- Behavior changed: zero-row real tables are persisted with `skip_reason = "no_rows"` and counted as skipped rather than written/measured; measured non-burst clocks with `source_coverage_sec / window_length_sec < 0.5` require `partial_coverage = True` and are flagged across API, logs, health, and chronicle events.
- Compatibility notes: no SQL migration or role grant is needed. `rhythm_clock_measure` already has `window_length_sec` (since v1) and `source_coverage_sec` (since v2), and `orion_readonly` already has `SELECT` on `rhythm_clock_measure`. Historical stored rows with `tick_count = 0, skip_reason = None` or pre-v2 `source_coverage_sec = None` still validate cleanly through `measure_from_row()`.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no (no env key changed).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` exits 0 (0 keys added or changed by this branch).
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=/mnt/scripts/Orion-Sapienform-rhythm-census-honesty \
POSTGRES_URI=postgresql://unused/unused \
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/rhythm/tests \
  orion/temporal_self/tests/test_sources.py \
  services/orion-durable-runs/tests/test_rhythm_measure_loop.py \
  services/orion-durable-runs/tests/test_rhythm_routes.py \
  services/orion-durable-runs/tests/test_temporal_self_chronicle.py \
  tests/test_check_rhythm_registry.py \
  tests/test_schema_registry_import_light.py \
  -q --tb=short -p no:cacheprovider --import-mode=importlib
164 passed in 14.99s

git diff --check -> exit 0
scripts/check_rhythm_registry.py -> OK (158 period keys, 49 source kinds, 19 kinds on clocks, 163 exemptions)
scripts/check_integration_seam.py -> OK (23 organs; 55 families, 20 workflows, 4 intention adapters, 49 source kinds covered)
scripts/check_env_template_parity.py -> PASS (91 service(s) compared)
scripts/check_definition_drift.py -> 768 metric definitions (0 changed, 0 high severity)
```

## Evals run

```text
No dedicated eval harness exists for the rhythm measure pass in services/orion-durable-runs/evals/.
Layer A1 acceptance tests (orion/rhythm/tests/test_acceptance_a1.py) passed inside the pytest run above.
```

## Docker/build/smoke checks

```text
Not run: no Docker build, deploy, container restart, or live DB write was performed from this worktree.
Live runtime path is UNVERIFIED until orion-durable-runs is rebuilt from main after merge.
```

## Review findings fixed

- Finding: `test_each_statement_checks_out_its_own_pool_connection` had timestamps 1-3 hours before `NOW` (`17:00 UTC`), which sat after `denver_window_end(NOW)` (`07:00 UTC`), producing 0 ticks inside the window that previously passed only because zero-row windows counted as written.
  - Fix: anchored the test's two ticks relative to `denver_window_end(NOW)` so they fall inside the window.
  - Evidence: `services/orion-durable-runs/tests/test_rhythm_measure_loop.py` passes with `result.written == 1`.
- Finding: `abs(self.coverage_share - expected_share) > 1e-6` in `RhythmClockMeasureV1` would silently accept `float("nan")` because comparisons with `NaN` return `False`.
  - Fix: added `not math.isfinite(self.coverage_share)` before the tolerance comparison in `orion/schemas/rhythm.py`.
  - Evidence: `test_partial_coverage_flags_short_span_and_clears_full_span` and `test_measure_model_rejects_short_span_without_partial_coverage_mark` pass.
- Finding: in `_census_clock()` (`orion/temporal_self/sources.py`), OR-ing `bool(src.get("partial_coverage"))` with `is_partial_coverage(...)` allowed a stale caller flag to override real `source_coverage_sec / window_length_sec` math.
  - Fix: trust `is_partial_coverage(cov, win, ...)` whenever both `source_coverage_sec` and `window_length_sec` are present, falling back to `src.get("partial_coverage")` only when span or window length is absent.
  - Evidence: `orion/temporal_self/tests/test_sources.py` passes.
- Finding (Orion review on PR #5542, question 5): `rhythm_measure` only called out `unverified_source` in the chronicle skip label, so a `no_rows` skip sat inside the bare skipped count.
  - Fix: added `no_rows_count` to the `rhythm_measure` event payload and named `N with no rows` in the skip parenthetical of the chronicle label alongside `with no verified source yet`.
  - Evidence: `test_rhythm_census_marks_partial_coverage_and_counts_it` in `orion/temporal_self/tests/test_sources.py` (covers both `no_rows` alone and mixed `unverified_source` + `no_rows`).
- Finding (Orion review on PR #5542, question 8): needed explicit proof that the `_measure_clock` -> `RhythmClockMeasureV1` -> `upsert_measure` persist path never turns valid `no_rows`, burst, short-span, boundary-span, or full-span rows into `measure_failed`.
  - Fix: added `test_persist_path_writes_all_span_shapes_without_measure_failed` covering all six shapes end-to-end through `run_rhythm_measure_once` and `measure_from_row`, and validated all 644 live `rhythm_clock_measure` rows read-only through `measure_from_row` (`644 validated, 46 partial, 0 failed`).
  - Evidence: `services/orion-durable-runs/tests/test_rhythm_measure_loop.py` passes (`164 passed`).
- Finding (Orion Round 2 review on PR #5542, question 1): `rhythm_measure` still left error skips (`measure_failed`, `statement_timeout`, `missing_table`, `upsert_failed`) unnamed in the chronicle label and omitted a per-reason breakdown from the payload.
  - Fix: added `skip_reasons` (`dict[str, int]`) to the `rhythm_measure` payload and listed every non-null skip reason in the chronicle label parenthetical (`unverified_source`, `no_rows`, and any failure reason such as `measure_failed` or `statement_timeout`).
  - Evidence: `test_rhythm_census_explains_unverified_source_skips_in_label` and `test_rhythm_census_marks_partial_coverage_and_counts_it` in `orion/temporal_self/tests/test_sources.py`.

## Restart required

After merge, rebuild and restart `orion-durable-runs` from the clean primary `main` checkout (no SQL migration or role grant needed):

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: low
- Concern: `PARTIAL_COVERAGE_THRESHOLD = 0.5` flags any non-burst clock whose first-to-last tick span is under 7 days inside a 14-day window. A newly deployed table will legitimately be marked `partial_coverage = True` during its first 7 days of history until its ticks span half the window.
- Mitigation: `partial_coverage` is derived at read/measure time (not frozen in a database column), so it clears automatically on the first pass where coverage reaches 50% and can be tuned later with no schema migration or backfill.
- Issues closed by this PR: issue #4998, issue #5010.
- Follow-up issues opened during Orion's Round 1 review:
  - issue #5558: check `services/orion-durable-runs/evals/fixtures/temporal_self_source_tables.sql` DDL against live Postgres columns.
  - issue #5559: record optional `expected_retention_hours` on `config/rhythm/clocks.yaml` so retention-bounded tables separate cleanly from thin rhythm.
  - issue #5562: record `measured_at` on `rhythm_clock_measure` and schedule `RhythmMeasureLoop` relative to Denver midnight rather than arbitrary container boot time.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5542
