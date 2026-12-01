## Summary

- The self-monitor now notices when a faculty switches what it bets on. Example: journal runs switch from "did I make the artifact?" to "did anyone use it?". The grade keeps reading the old bets until the new kind has 30 graded bets, then reads only the new ones. The break comes from the data (when the new bet key first appears and the old one stops). There is no new row and no hand-written date.
- Orion's hourly guess "will Juniper write to me in the next hour?" is now a graded faculty on the self-reading: `juniper.reachable` ("guesses that Juniper writes to me within the hour"). Live today: 160 graded hours, stated 15%, happened 18%, Brier skill 0.19, status `reliable`.
- A new test finds every table with a column that looks like a stated chance. It reads the SQL migrations, Python DDL strings and SQLAlchemy models. Each table must have a self-monitor adapter or a written reason in `catalog.NOT_GRADED_STATED_P`.
- Patch C of the shared bet primitives design (#3989).

## Outcome moved

- #3953 Patch 1b (switch families to `output_used`) can ship without the faculty's status flipping on a handful of new bets (spec acceptance 6, #3953 acceptance 3b).
- Reachable gets a reader: its track record shows in the cue and the self-questions when it goes bad.
- A new bet table cannot land ungraded without someone writing down why.

## Current architecture

- `orion/self_monitor/collect.py` reads each bet source. `adapters.py` turns rows into `SettledBetV1`. `record.reduce_bets` reduces them into one `FacultyRecordV1` per faculty.
- The faculty key (`act.<actor>.<verb>[.<name>]`) has no signal in it. So bets on two signals blended in one decay window.
- `prediction_reachable_forecast` had no reader (spec inventory row 10).

## Architecture touched

- `orion/self_monitor` only (pure code), plus one CI path list. No service, bus, schema or env change.

## Files changed

- `orion/self_monitor/record.py`: `SERIES_CUTOVER = 30`, `series_break()`, `reduce_faculty(held_out=...)`, `reduce_bets` wiring and reason lines.
- `orion/self_monitor/adapters.py`: `reachable()` adapter (event bet at the served p; untyped-hour mask kept).
- `orion/self_monitor/collect.py`: `prediction_reachable_forecast` source.
- `orion/self_monitor/names.py`: plain name for `juniper.reachable`.
- `orion/self_monitor/catalog.py`: `NOT_GRADED_STATED_P`, the written reasons.
- `orion/self_monitor/tests/test_self_monitor_series_break.py`, `test_self_monitor_reachable.py`, `test_stated_p_tables_have_adapters.py`: new. `test_self_monitor_host.py`: the new source name.
- `orion/inner_state_registry.py`: the self-monitor inputs list now names every source.
- `.github/workflows/self-monitor-tests.yml`: also runs on SQL and model changes, so the stated-p test sees new tables.
- `docs/superpowers/specs/2026-11-25-shared-bet-primitives-design.md`: records the one guard added (below).

## Schema / bus / API changes

- Added: none. `FacultyRecordV1` is unchanged. The break shows only as a line in `reasons`.
- Removed: none.
- Renamed: none.
- Behavior changed: a faculty whose belief key switched grades one series at a time. A new faculty, `juniper.reachable`, appears.
- Compatibility notes: readers (orion-thought cue, mindloop gate, Prime's act gate, self-starts, durable-runs host) read the same fields. Their tests pass.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
pytest orion/self_monitor/tests orion/temporal_self/tests/test_faculty_arcs.py orion/grammar/tests/test_output_used.py orion/harness/evals/test_promise_ledger_replay_eval.py  -> 205 passed
services/orion-thought  tests/test_self_track_record_cue.py evals/test_self_track_record_truth_eval.py  -> 16 passed
services/orion-mind     tests/test_prime_self_monitor_gate.py  -> 26 passed
services/orion-actions  tests/test_self_monitor_journal_gate.py  -> 12 passed
services/orion-hub      tests/test_self_monitor_questions.py (--noconftest) -> 4 passed; tests/test_retro_leisure_self_start.py -> 32 passed
services/orion-embodiment tests/test_town_self_start.py  -> 19 passed
services/orion-durable-runs tests/test_self_monitor_node.py  -> 14 passed, 1 skipped
services/orion-prediction tests/test_reachable.py tests/test_bill_forecast.py  -> 42 passed
scripts/check_definition_drift.py --gate, check_inner_state_registry.py, check_metric_lineage.py --gate, check_integration_seam.py, tests/test_no_personal_terms.py, git diff --check  -> all pass
```

## Evals run

```text
Live replay, read-only: python -P -m orion.self_monitor.report --json on this branch vs main, same live DB (2026-12-01 11:24Z).
- 62 faculties before, 63 after. The only new one is juniper.reachable (reliable, 160 graded, Brier skill 0.19).
- No faculty changed status or gradeability. Other numbers moved only because the 7-day window moved 2 minutes between the runs.
- No faculty has a real switch today, so no grade is split yet.
- act.hub.retro_commentary.say gets one new reason line: "belief keys open side by side, blended".
```

## Docker/build/smoke checks

```text
None. Pure library code. The live host (orion-durable-runs) picks it up on its next rebuild.
```

## Review findings fixed

- Finding: if the old key fell below 10 graded bets before the new key reached 30, the faculty read "unknown" for days. This happens to any faculty with fewer than 30 bets a week.
  - Fix: in that case both series blend, which is the reading from before this patch, with a reason line.
  - Evidence: `test_thin_old_keys_blend_instead_of_going_unknown_before_the_cutover`.
- Finding: concurrent keys blended with no trace.
  - Fix: reason line "belief keys open side by side, blended: ...".
  - Evidence: `test_keys_that_keep_opening_side_by_side_are_not_a_switch`; live retro_commentary record.
- Finding: the scanner missed `orion/**/*.sql` and `services/*/sql/*.sql`.
  - Fix: added both globs. The test then caught 4 memory tables, which now have written reasons. The CI path list also covers them.
  - Evidence: the test failed before the reasons were added and passes after.
- Finding (nits): the mask docstring now names every case where p equals p_state. The docstring now says streaks count every bet. It also notes the known limit of a paused family.

## Restart required

```text
No restart required for this PR to be correct. The orion-durable-runs self-monitor host uses this code after its next normal rebuild from main.
```

## Risks / concerns

- Severity: medium
- Concern: I added one guard to the spec's rule. It counts as a switch only when the old key stopped opening once the new key started. Live, `act.hub.retro_commentary.say` bets two things at once: lines said to Juniper bet `juniper_replied`, and lines said to a guest bet `artifact_produced`. The rule as written would have cut over to the guest lines after 30 of them and dropped every Juniper line.
- Mitigation: concurrent keys blend exactly as before. Splitting them properly is #4098 (opened in this PR).
- Severity: low
- Concern: one old-key act opened after the switch (a deploy race) makes the whole window read as concurrent, so the bets blend again. The reason line says so.
- Mitigation: visible in the reasons. A producer restart ends the old key.
- UNVERIFIED: spec acceptance 6 (a real family switch does not flip status in its first 30 bets) cannot be checked live until #3953 Patch 1b ships. Unit tests cover it.
- Issues opened: #4098. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4100

🤖 Generated with [Claude Code](https://claude.com/claude-code)
