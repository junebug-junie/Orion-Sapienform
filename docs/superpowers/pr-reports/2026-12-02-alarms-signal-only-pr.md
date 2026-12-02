## Summary

- The three alarms (cabinet, strain, street) now read their history from the signal table only. Before, every reader joined the signal table with the alarms' old prediction-error rows. Those old rows are gone (0 rows live, 2026-12-02), so the join did nothing.
- The cameras still read only current-scale rows (`scale IN ('v2','v2_partial')`). The alarms get their own branch with no scale filter, because every alarm row is scale `v1`. Reusing the camera filter would have hidden every alarm row.
- The two-table read rule is removed in full: the `READ_BOTH` mode, the `READ_BOTH_*` SQL, `merge_signal_rows`, `_require_read_both`, and the three read-both store helpers.
- The strain news restart seed and warm-up count now call `fetch_alarm_event_times` / `count_alarm_signal_history` (signal table, alarms only; a camera id is refused).
- Three evals that read alarm values straight from the prediction-error table (now 0 alarm rows) read the shared history source instead.
- The shared history SQL now runs word for word on a real Postgres in CI (`tests/test_pe_alarms_off_pe_postgres.py`, a postgres service in `retired-pe-guards.yml`). Before, only a sqlite rewrite of it ran.
- The ladder liveness check watches the alarms live (#4234): three rungs on the signal table, and a red card if any alarm row lands in the PE table again.
- `AlarmReadMisuse` is a plain `Exception`, so none of the worker's many `except ValueError` blocks can swallow it.

## Outcome moved

Failure mode removed: a dead second table in every alarm history read. Future failure mode blocked: a moved node that is neither an alarm nor a camera now raises instead of silently getting the unscaled branch.

## Current architecture

`orion/prediction/signal_history_sql.py` builds one derived table (`HISTORY_WITH_MOVED_SOURCE_SQL`) that every history reader uses (substrate-runtime seed, attention-runtime, equilibrium, thought self-readings, Hub node-history dig tool). The alarms were `read_both`: signal-table rows unioned with their old PE rows, deduped on `(node_id, observed_at)`. The cameras were `signal_only` with the scale predicate. The substrate-runtime strain seed used separate read-both SQL.

## Architecture touched

- Shared history SQL builder (`orion/prediction/signal_history_sql.py`): three branches now (PE rows for other nodes; alarms from the signal table, no scale filter; cameras from the signal table, current scale).
- `orion/substrate/signal_history.py`: read-both SQL and merge helper removed; `ALARM_COUNT_SINCE_SQL` / `ALARM_EVENT_TIMES_SQL` added.
- orion-substrate-runtime store and worker (strain news seed).
- CI fence `scripts/check_pe_alarm_readers.py`: docstring; its builder check now also catches a camera id moved into the alarm branch (mutation test updated).

## Files changed

- `orion/prediction/signal_history_sql.py`: alarms signal_only, separate unscaled alarm branch, `READ_BOTH` removed, refuses a moved node that is neither alarm nor camera, docstrings.
- `orion/substrate/signal_history.py`: remove read-both SQL and `merge_signal_rows`; add the alarm count / event-time SQL.
- `services/orion-substrate-runtime/app/store.py`: remove three read-both helpers and `_require_read_both`; add `count_alarm_signal_history`, `fetch_alarm_event_times`, `_require_alarm_signal_node`.
- `services/orion-substrate-runtime/app/worker.py`: strain seed and warm count call the new helpers.
- `services/orion-substrate-runtime/evals/run_street_attention_eval.py`, `services/orion-thought/evals/run_self_readings_live_eval.py`, `services/orion-attention-runtime/evals/replay_world_first.py`: read the shared history source, not the PE table.
- `scripts/check_pe_alarm_readers.py`, `config/substrate/prediction_error_readers.yaml`, `orion/introspect/node_history.py`, `orion/regulation/strain_news.py`, `services/orion-attention-runtime/app/store.py`, `services/orion-equilibrium-service/app/pe_history_reader.py`, `services/orion-thought/app/self_readings_cue.py`, `services/orion-substrate-runtime/evals/run_pe_magnitude_live_sanity.py`, `services/orion-substrate-runtime/README.md`: comments and docs no longer describe the two-table read.
- `orion/substrate_ladder_liveness.py`, `scripts/check_substrate_ladder_liveness.py`: three alarm signal rungs (`ALARM_SIGNAL_MAX_AGE` 30 min) and the alarm PE-absence check (#4234).
- `.github/workflows/retired-pe-guards.yml`: postgres service, a step that runs the Postgres test and fails if it skips, path filters.
- `tests/test_pe_alarms_off_pe_postgres.py` (new), `tests/scripts/test_substrate_ladder_liveness.py`.
- Tests: `tests/test_pe_alarms_off_pe.py` (new executed sqlite test: alarm v1 rows are read, camera v1 rows are not, a stale alarm PE row is not), `tests/test_pe_cameras_scene_change.py`, `tests/test_check_pe_alarm_readers.py`, `orion/substrate/tests/test_signal_history.py`, `services/orion-substrate-runtime/tests/test_store_signal_history.py`, `test_strain_news_tick.py`, `test_alarm_signal_writer.py`.

## Schema / bus / API changes

- Added: `ALARM_COUNT_SINCE_SQL`, `ALARM_EVENT_TIMES_SQL`; store methods `count_alarm_signal_history`, `fetch_alarm_event_times`; ladder `ALARM_PE_ABSENCE_SQL`, `AlarmPeAbsenceResult`, `LadderReport.alarm_pe_absence` (JSON key `alarm_pe_absence`, debounce key `alarm_pe_absence`).
- Removed: `READ_BOTH`, `READ_BOTH_SINCE_SQL`, `READ_BOTH_COUNT_SQL`, `READ_BOTH_EVENT_TIMES_SQL`, `merge_signal_rows`; store `fetch_signal_history_read_both`, `count_signal_history_read_both`, `fetch_signal_event_times_read_both`.
- Renamed: none.
- Behavior changed: alarm history reads no longer touch `substrate_node_prediction_error_history`. No table, column, bus channel or schema change.
- Compatibility notes: same rows today (live check below). No migration.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=. pytest tests/test_pe_alarms_off_pe.py tests/test_pe_cameras_scene_change.py tests/test_check_pe_alarm_readers.py
  tests/test_pe_alarm_refile.py tests/test_retired_pe_step5_readers.py orion/substrate/tests orion/prediction orion/introspect
  (+ every root test importing signal_history, + the retired-pe-guards.yml "shared readers" list)   -> 794 passed
PYTHONPATH=services/orion-substrate-runtime:. pytest <retired-pe-guards.yml substrate-runtime list>
  + test_store_signal_history.py + test_worker_perception_honest_input.py                          -> 95 passed
After review fixes: focused root set 135 passed; substrate-runtime signal/strain/alarm tests 27 passed
services/orion-substrate-runtime full tests: 25 failed/errored, identical set on clean main (pre-existing; none touch this code)
orion-thought -k self_readings: 26 passed, 2 skipped; orion-equilibrium-service -k history: 1 passed
python scripts/check_pe_alarm_readers.py -> OK (62 files touch prediction_error, all accounted for)
tests/test_agent_contract_docs.py -> 4 passed

Round 2 (after merging origin/main, /mnt/scripts/Orion-Sapienform/.venv/bin/python):
PYTHONPATH=. pytest tests/test_pe_alarms_off_pe.py tests/scripts/test_substrate_ladder_liveness.py
  tests/test_check_pe_alarm_readers.py tests/test_pe_cameras_scene_change.py tests/test_pe_alarm_refile.py
  orion/substrate/tests/test_signal_history.py orion/prediction                                  -> 189 passed
ORION_PE_ALARMS_TEST_DSN=<throwaway postgres:16 container> pytest tests/test_pe_alarms_off_pe_postgres.py -> 4 passed
  mutation by hand: alarm branch given the camera scale predicate -> 2 failed (both history tests); reverted
  CI step simulated with bash -e + set -o pipefail: passes on green; a run with no DSN (skipped) exits 1
PYTHONPATH=services/orion-substrate-runtime:. pytest test_strain_news_tick.py test_store_signal_history.py
  test_alarm_signal_writer.py test_worker_signal_history_dual_write.py test_retired_pe_step5.py
  test_worker_scene_change.py                                                                     -> 60 passed
python scripts/check_pe_alarm_readers.py -> OK (64 files touch prediction_error, all accounted for)
rg -n "read_both|READ_BOTH" outside docs/ -> only services/orion-recall concept_region.py (unrelated variable)
```

## Evals run

```text
Read-only live sanity against orion-athena-sql-db (conjourney), last 7 days, rows per node:
                                      old read_both SQL   new SQL
node:substrate.cabinet                      2850           2850
node:substrate.strain                       2843           2843
node:substrate.street                       2850           2850
node:substrate.perception                   2803           2803
node:substrate.perception_walkway           2803           2803
Alarm rows left in substrate_node_prediction_error_history: 0
Signal-table scales (7 d): every alarm row is v1 (cabinet 2850, strain 2843, street 2850) -> the camera
scale filter would have read 0 alarm rows.
Strain seed source: 11 strain events (value > 0) in 7 d; street 24 h via the new source: 390 rows.
The three touched evals were compiled (py_compile), not run end to end.
```

Orion r1 (keep-up run, 2026-12-02): parity re-run live and recorded with the exact queries, role
(`postgres`) and time in `docs/superpowers/pr-reports/2026-12-02-alarms-signal-only-evidence.md`,
plus EXPLAIN (ANALYZE) of attention-runtime's read before and after. Parity holds on all five nodes.
The three touched evals are still not run live: UNVERIFIED, tracked in #4235.

## Docker/build/smoke checks

```text
No Docker build run: no dependency, compose or Dockerfile change. Not deployed (per task).

Ladder check, read-only live, no --notify (2026-12-02 22:32Z, --skip-docker --skip-migrations):
ok  signal:substrate.cabinet: newest 2026-12-02T22:28:30Z (4m old, limit 30m)
ok  signal:substrate.strain: newest 2026-12-02T22:25:59Z (6m old, limit 30m)
ok  signal:substrate.street: newest 2026-12-02T22:28:40Z (4m old, limit 30m)
ok  alarm_pe_absence: 0 alarm rows in substrate_node_prediction_error_history in the last 60m
GREEN
(The full run with docker and migrations is RED for reasons outside this PR: a FieldGoalProvenanceV1
skew to orion-sql-writer and two unapplied migrations from other merged PRs.)

Alarm gaps in substrate_node_signal_history, 7 d to 2026-12-02 22:27Z, as orion_readonly, lag() over observed_at:
cabinet max 8.1 min, p95 6.1, p50 3.5
strain  max 16.4 min (2026-12-02 15:49Z, 16 min after a 1.0 event at 15:32Z), p95 6.1, p50 3.5
street  max 8.0 min, p95 6.1, p50 3.3
The rung query touches only substrate_node_signal_history and runs as orion_readonly.
orion_readonly has no grant on substrate_node_prediction_error_history, so the PE-absence check
runs as the cron role (postgres).
```

## Review findings fixed

- Finding: the unscaled branch was "every moved node that is not a camera", so a future moved node could get no scale filter silently.
  - Fix: the branch is built from `ALARM_NODE_IDS`; a signal_only node that is neither alarm nor camera raises `ValueError`.
  - Evidence: `test_history_source_sql_refuses_unsafe_literals_and_unknown_modes` covers it.
- Finding: three evals read alarm values from the PE table, which has 0 alarm rows, so their alarm results were always empty.
  - Fix: they read `HISTORY_WITH_MOVED_SOURCE_SQL`.
  - Evidence: py_compile; live query of the same source returns 390 street rows in 24 h.
- Finding (Orion r1 Q4): a wrong-node refusal from the alarm-only SQL went through the same broad
  `except` as a DB outage, so a code bug read as a flapping database.
  - Fix: the store raises `AlarmReadMisuse` (a plain `Exception` since round 2); the strain tick logs it as
    `substrate_strain_news_misconfigured` at ERROR on every retry. The generic retry warning now
    names the exception class and message.
  - Evidence: `test_a_wrong_node_refusal_is_logged_as_a_bug_not_a_db_failure`,
    `test_the_store_refusal_is_the_bug_class`.
- Finding: branch one commit behind origin/main.
  - Fix: fetched and rebased; already up to date.

Round 2 review (review subagent on the round-2 commits):
- Finding (material): the new Postgres CI step ran `pytest | tee` under `bash -e` with no pipefail (a step with no `shell:` key), so a failing test would have gone green.
  - Fix: `set -o pipefail` first, and the step also requires a `N passed` line.
  - Evidence: step simulated locally under `bash -e`; a skipped run exits 1.
- Finding (minor): the test's table definitions were hand-copied, so a migration change would not reach it.
  - Fix: the tables are built from the three shipped migrations; a test pins their columns to the live `\d` shapes; the migrations are in the workflow's paths filter.
  - Evidence: `test_migrated_tables_match_the_live_shapes`.
- Finding (nit): alarm rows were inserted with an explicit scale; the store lets the column default fill it.
  - Fix: alarm rows now take the default, and the test asserts it is `v1`.
- Finding (nit, not changed): the test imports `app.store` by sys.path, which can pick another service's `app` in a mixed local run. CI runs it alone in its own step.

## Restart required

Code only changes the SQL text the readers run. Rebuild these after merge (they import `orion.prediction.signal_history_sql` / `orion.substrate.signal_history`). Not deployed by this PR.

```bash
# after merge, from clean primary main:
scripts/safe_docker_build.sh orion-substrate-runtime up -d --build
scripts/safe_docker_build.sh orion-attention-runtime up -d --build
scripts/safe_docker_build.sh orion-equilibrium-service up -d --build
scripts/safe_docker_build.sh orion-thought up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low
- Concern: a service left on the old image keeps running the two-table SQL. That is harmless: the PE side has 0 alarm rows, so it returns the same rows (live numbers above).
- Mitigation: rebuild the five services above after merge.
- Concern: the substrate-runtime strain seed now has no PE fallback. Live it has 0 alarm PE rows, so nothing is lost.
- Concern (intended failure mode): `HISTORY_WITH_MOVED_SOURCE_SQL` is built at import. If someone adds a moved node that is neither an alarm nor a camera, `history_with_moved_source_sql()` raises at import, and attention-runtime, equilibrium, thought and hub restart-loop on boot. That is on purpose: loud at boot beats a silent read on the wrong scale. The error names the node, so the crash log says what to fix (`test_a_moved_node_of_unknown_kind_fails_loud_and_names_itself`).
- Concern: the PE-absence check needs read on the PE table. The cron runs as `postgres`; under `orion_readonly` it reports CANNOT CHECK, never green.
- Concern: "Static repo gates" was red on the old PR head (ded33ff6d). Cause: #4155, five sentience-instrument unlock narratives unreviewed for 91 days, not this branch. It was red on main the same way (https://github.com/junebug-junie/Orion-Sapienform/actions/runs/46978677964) until #4196 closed #4155 at 21:51Z. This branch now contains that fix through the origin/main merge.
- Issues: Fixes #3831. Fixes #4234. Opened #4235 (verify-live: run the three changed evals with before/after numbers).

## PR link

(filled in on the PR)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
