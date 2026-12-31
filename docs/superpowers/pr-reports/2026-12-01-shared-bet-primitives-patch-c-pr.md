## Summary

- The self-monitor now notices when a faculty switches what it bets on. Example: journal runs switch from "did I make the artifact?" to "did anyone use it?". The grade keeps reading the old bets until the new kind has 30 graded bets, then reads only the new ones. The break comes from the data (when the new bet key first appears and the old one stops). There is no new row and no hand-written date.
- Orion's hourly guess "will Juniper write to me in the next hour?" is now a graded faculty on the self-reading: `juniper.reachable` ("guesses that Juniper writes to me within the hour"). Live today: 160 graded hours, stated 15%, happened 18%, Brier skill 0.19, status `reliable`.
- A new test finds every table with a column that looks like a stated chance. It reads the SQL migrations, Python DDL strings and SQLAlchemy models. Each table must have a self-monitor adapter or a written reason in `catalog.NOT_GRADED_STATED_P`.
- Patch C of the shared bet primitives design (#3989).
- Orion's first review (10 questions) changed four things. The forecast row now says which model's number it holds (`served = reachable_state` when the activity model did not run), and the self-monitor reads that field instead of comparing floats. Left-out hours are counted on the faculty's reasons. The cut-over counts independent answers, not bets. A new read-only replay walks the real stored bets hour by hour through the reducer.

## Outcome moved

- #3953 Patch 1b (switch families to `output_used`) can ship without the faculty's status flipping on a handful of new bets (spec acceptance 6, #3953 acceptance 3b).
- Reachable gets a reader: its track record shows in the cue and the self-questions when it goes bad.
- A new bet table cannot land ungraded without someone writing down why.

## Current architecture

- `orion/self_monitor/collect.py` reads each bet source. `adapters.py` turns rows into `SettledBetV1`. `record.reduce_bets` reduces them into one `FacultyRecordV1` per faculty.
- The faculty key (`act.<actor>.<verb>[.<name>]`) has no signal in it. So bets on two signals blended in one decay window.
- `prediction_reachable_forecast` had no reader (spec inventory row 10).

## Architecture touched

- `orion/self_monitor` (pure code), plus one CI path list.
- One service: `services/orion-prediction/app/reachable.py` (Orion round 1). The forecast row now says which model's number it holds. It only reaches live rows after orion-prediction rebuilds from main once this PR merges (#4167).
- No bus, schema or env change.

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
- Orion review round 1:
  - `services/orion-prediction/app/reachable.py`: `forecast()` sets `activity_ran`; `tick()` stamps `served = reachable_state` when it is false. `tests/test_reachable.py`: regression test.
  - `orion/self_monitor/adapters.py`: `Masked`; `reachable()` masks by `served` (`p == p_state` only for rows written before the stamp) and sets `belief_key = served`.
  - `orion/self_monitor/collect.py`: counts masked rows per faculty ("left out N of M settled rows: ..."); a faculty with every row masked gets an empty `unknown` record with the count.
  - `orion/self_monitor/record.py`: the cut-over counts answers (`answer_key` units); `series_shape()`.
  - `orion/self_monitor/series_replay.py` (new, read-only eval) and `tests/test_self_monitor_series_replay.py`.
  - `test_stated_p_tables_have_adapters.py` and the workflow: scan every `.sql` under `services/` and `scripts/`, plus `services/*/app/storage/`.

## Schema / bus / API changes

- Added: none. `FacultyRecordV1` is unchanged. The break shows only as a line in `reasons`.
- Removed: none.
- Renamed: none.
- Behavior changed: a faculty whose belief key switched grades one series at a time. A new faculty, `juniper.reachable`, appears. `prediction_reachable_forecast.served` now reads `reachable_state` on hours the activity model did not run (same column, one more value; `served_p()` already maps it to `p_state`, which equals `p` on those rows).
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
Round 1 (Orion review): pytest orion/self_monitor/tests -> 173 passed; orion-thought cue + truth eval -> 16 passed; orion-mind prime gate -> 26 passed;
services/orion-prediction tests/test_reachable.py (run in the orion-prediction image, worktree mounted read-only) -> 24 passed;
check_integration_seam.py, check_inner_state_registry.py, git diff --check -> pass. orion/harness/evals/test_promise_ledger_replay_eval.py: 4 fail locally on a missing jsonschema module (dev venv), not this diff.
scripts/check_definition_drift.py --gate, check_inner_state_registry.py, check_metric_lineage.py --gate, check_integration_seam.py, tests/test_no_personal_terms.py, git diff --check  -> all pass
```

## Evals run

```text
Live replay, read-only: python -P -m orion.self_monitor.report --json on this branch vs main, same live DB (2026-12-01 11:24Z).
- 62 faculties before, 63 after. The only new one is juniper.reachable (reliable, 160 graded, Brier skill 0.19).
- No faculty changed status or gradeability. Other numbers moved only because the 7-day window moved 2 minutes between the runs.
- No faculty has a real switch today, so no grade is split yet.
- act.hub.retro_commentary.say gets one new reason line: "belief keys open side by side, blended".

Round 1, live, read-only (2026-12-01 17:37Z):
python -P -m orion.self_monitor.report
  juniper.reachable  reliable  162 graded  works 17%  stated 15%
    "left out 5 of 167 settled rows: hours the activity model did not run (its p was the state model's)"
python -P -m orion.self_monitor.series_replay --days 7 --step-hours 6   (59,534 real bets)
  Faculties with two or more belief keys in a window: 1, act.hub.retro_commentary.say
  11-25 11:00 .. 11-27 23:00  switch_blended (older key thin, both blend)  unknown -> unreliable, graded 8 -> 31
  11-28 05:00 .. 12-01 17:00  side_by_side, held_out 0                      unreliable, graded 59 -> 157, works 36% -> 15%
  No faculty cut over: nothing was dropped from any grade.
```

## Docker/build/smoke checks

```text
No image built. orion-prediction's reachable tests ran inside the existing orion-prediction-prediction image (pandas/scipy), worktree mounted read-only.
```

Round 2 (Orion review, after merging origin/main):
- `orion/self_monitor/tests` -> 173 passed. `services/orion-prediction tests/test_reachable.py` -> 35 passed (main's no-Hub arm merged in; the stamp line survives).
- Guard check for #4128: with `feat/ask-claude-ask-memory`'s migration copied in, `test_stated_p_tables_have_adapters.py` fails and names `ask_claude_ask_log`. File removed after.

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
- Finding (round 1 review): when every reachable hour is masked, the count was a source error, so the host kept the last held status for the whole outage.
  - Fix: the faculty gets an empty `unknown` record that carries the count; the held status drops by the usual hysteresis.
  - Evidence: `test_an_all_masked_week_drops_the_held_status_instead_of_freezing_it`.
- Finding (round 1 review, minor): the replay did not pass `UNGRADEABLE`; the adapter docstring claimed a series break that cannot fire today.
  - Fix: both corrected (d0cb905f4).
- Finding (nits): the mask docstring now names every case where p equals p_state. The docstring now says streaks count every bet. It also notes the known limit of a paused family.

## Restart required

```text
Two rebuilds after merge (the agent that deploys does both):
- orion-prediction: needed for the served stamp. Its container was rebuilt 2026-12-02 05:38Z from main, before this PR merged, so it does not have the stamp. Until it rebuilds, rows keep saying reachable_activity_logit and the p == p_state fallback masks them. Live check after the rebuild: #4167.
- orion-durable-runs (self-monitor host): picks up the series break and the juniper.reachable faculty.
Neither restart is needed for correctness: the self-monitor is right with or without the stamp.
```

## Risks / concerns

- Severity: medium
- Concern: I added one guard to the spec's rule. It counts as a switch only when the old key stopped opening once the new key started. Live, `act.hub.retro_commentary.say` bets two things at once: lines said to Juniper bet `juniper_replied`, and lines said to a guest bet `artifact_produced`. The rule as written would have cut over to the guest lines after 30 of them and dropped every Juniper line.
- Mitigation: concurrent keys blend exactly as before. Splitting them properly is #4098 (opened in this PR).
- Severity: low
- Concern: one old-key act opened after the switch (a deploy race) makes the whole window read as concurrent, so the bets blend again. The reason line says so.
- Mitigation: visible in the reasons. A producer restart ends the old key.
- UNVERIFIED, waits on a deploy: the served stamp on live rows. Needs the orion-prediction rebuild after merge. The deploying agent runs the census in #4167.
- UNVERIFIED, waits on a deploy and then a person: spec acceptance 6, the cut-over half. No family has switched yet, so the hold-then-flip has only the unit test and the replay test. Nothing runs `series_replay` on a schedule (not CI, not cron). The agent that deploys #3953 Patch 1b must run it, then again once the new key has about 30 graded answers. Steps in #4168.
- Severity: low. Concern: while #4098 is open, the cue prints the retro commentary number mixed from two bets ("works 15%"). Mitigation: #4098 commented with the live numbers; it should land next.
- Issues opened: #4098, #4128 (ask_claude_ask_log exists live with no code on main, needs-juniper), #4129 (stated-p tripwire is name-based and repo-only), #4130 (reachable settles on any non-Orion user session), #4132 (verdict() grades hours the activity model did not run). #4167 (verify live: served stamp after the orion-prediction rebuild), #4168 (verify live: series cut-over after #3953 Patch 1b). Issues closed: none (#4128 was closed by Juniper's drop of the empty table).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4100

🤖 Generated with [Claude Code](https://claude.com/claude-code)
