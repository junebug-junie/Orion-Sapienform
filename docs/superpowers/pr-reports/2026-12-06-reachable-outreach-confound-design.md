## Why this exists

If Orion picks a moment to write to Juniper because a forecast says she is around, her reply makes that forecast look right, even when Orion's message is the only reason she wrote. Over time the forecast would learn from Orion's own pokes. Nothing times outreach on this forecast today, so this is fixed before the loop can start. The forecast is `services/orion-prediction/app/reachable.py`.

## The broader arc

This is family B, item 1 of the prediction-error suite rebuild (`docs/superpowers/specs/2026-11-08-prediction-error-suite-rebuild-design.md`): forecasts that are graded against what really happened, so Orion can act on them honestly. This item is "will Juniper write in the next hour?", and choosing when to reach out is its intended use.

## What came before

- PR #3927 added "is Juniper looking at the Hub" to the forecast. Orion's review of it raised this loop. This pull request answers that.
- PR #4099 added a second forecast without the Hub inputs, and a grade on hours no outreach touched. That was a report only. This one changes what a forecast is trained on.
- PR #4061 is the design for sharing daydreams with Juniper. It may become the first thing that times outreach, and it would have to follow the rule here.

## Related tickets

- Outreach replies must not train the forecast that times outreach: this gives outreach its own number, with most of that loop taken out. Fixes #3944.
- The list of outreach messages left out those sent when no browser session was known, so touched hours were undercounted. They count now. Fixes #4582.
- Whether the new number needs a minimum count of quiet-hour examples: Juniper said no minimum for now, and the count is stored on every row. Fixes #4583.
- The dated live reads of the Hub inputs. The 14-day read was missed and is recorded here, late. The final read is about 2026-12-30, so issue #4124 stays open.

## What this changes

Every hour, the service stores one more number: the same forecast, trained without the hours Orion's own messages touched. Anything that times outreach has one number to read, from Python or from `GET /reachable`. When that number could not be made properly it is empty, never a stand-in. A test fails when a new file starts reading this forecast without saying why, so the rule does not depend on anyone remembering it.

## What this does not do

- It does not time any outreach, and it does not change the forecast served today.
- It does not remove the loop completely. About a quarter of Juniper's known replies (25 of 101) come too late for the cut-off and still train the new number.
- The new number is not a better forecast. It is slightly worse than the served one, and clearly so in quiet hours. It still beats the plain average rate.
- It is not live. It needs a merge, a small database change and a restart of orion-prediction.

## Summary

- New column `p_no_outreach`: the served model refit at the same origin without exposed hours. NULL unless `fit.outreach_arm = excluded_train`.
- `orion/prediction/outreach_timing.py: outreach_timing_p` is the one reader for a timer. `GET /reachable` carries `current.outreach_timing_p`.
- `outreach_timing_p` refuses an hour with no fit, no outreach read, or outreach already waiting.
- One exposure predicate (`_exposed`) for the training mask and the grade.
- Outreach stored under `orion_*` sessions now counts.
- `grade.outreach_vs_served`: arm counts, fallback rate, the clean arm against the served one and the base rate, and two signs that the outreach stamp stopped.
- `tests/test_reachable_forecast_readers.py`, a static CI gate on new readers.

## Outcome moved

A timer can now be built on a number that most outreach replies do not train. Replay, 41 days, 984 hours, to 2026-12-22 22:00Z:

| | Value |
|---|---|
| Hours where the clean number is a real fit | 977 of 984 (fallback 0.7%) |
| Those hours touched by outreach | 454 of 977 (46%) |
| Quiet-hour examples kept (last hour's fit) | 31 of 78 |
| Log loss, all hours: clean / served / base rate | 0.386 / 0.381 / 0.547 |
| Log loss, quiet hours: clean / served / base rate | 0.264 / 0.256 / 0.305 |
| Chance the clean one is the better forecast: all / quiet hours | 0.12 / 0.02 |

## Current architecture

`orion-prediction` fits the forecast from scratch each hour and stores one row. Both existing numbers train on every past hour. PR #4099 grades the Hub inputs with and without outreach-touched hours. No outreach code reads the forecast.

## Architecture touched

`orion-prediction` (fit, store, grade, API), one shared module under `orion/prediction/`, one additive migration, one static CI gate, one allow-list entry in the read-only blind check.

## Files changed

- `services/orion-prediction/app/reachable.py`: the third fit, the shared exposure predicate, the grade
- `orion/prediction/outreach_timing.py`: the reader outreach timing must use
- `services/orion-prediction/app/store.py`: the column; outreach SQL without the session filter
- `services/orion-sql-db/manual_migration_prediction_reachable_forecast_v3.sql`: the column
- `services/orion-prediction/evals/run_reachable_replay_eval.py`: marks outreach, so the grade can split
- `services/orion-prediction/tests/test_reachable.py`: tests for the above
- `tests/test_reachable_forecast_readers.py`, `.github/workflows/orion-static-gates.yml`: the reader gate
- `scripts/check_orion_readonly_blind_live.py`: `fit.outreach_arm` names how a number was made, not an experiment arm
- `services/orion-prediction/README.md` and two specs: as built, measured, and the late 14-day Hub read

## Schema / bus / API changes

- Added: `prediction_reachable_forecast.p_no_outreach real`, nullable. `fit` keys `outreach_arm`, `n_outreach_read`, `n_train_outreach_excluded`, `n_train_cold_positives`, `n_train_cold_positives_kept`, `coef_no_outreach`. `GET /reachable`: `current.outreach_timing_p`, `grade.outreach_vs_served`.
- Removed: none
- Renamed: none
- Behavior changed: the exposure counts in `grade.hub_vs_no_hub` rise, because outreach under `orion_*` sessions now counts. Its `all` grade, the one with the bar, does not use them.
- Compatibility notes: additive. The migration must run before the new code starts (see Restart required). No bus change.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
tests/test_reachable_forecast_readers.py, orion/prediction/tests, test_self_monitor_reachable.py: 38 passed
services/orion-prediction/tests: 800 passed, 9 skipped, 27 failed. The 27 are test_heat_balance.py and
  test_events.py: "No module named statsmodels" in the host Python, not this change. CI has the module.
After the second review's fixes: tests/test_reachable_forecast_readers.py: 2 passed
After Orion's review: services/orion-prediction/tests/test_reachable.py 48 passed, tests/test_reachable_forecast_readers.py 4 passed;
  five more deliberate breaks (the open check, the empty read, the 65 min edge, both missing-stamp flags) each failed a test
```

Code broken on purpose, one change at a time; each made at least one test fail: a stand-in stored in each of the three no-fit cases, the missing-stamp flag switched off, the unmarked-row guard removed, the number left out of GET /reachable, the arm check removed from outreach_timing_p. Before the review fixes: the mask removed, the session filter put back, the 65 min reach removed, a fallback labelled as a fit, the fallback rate pinned to 0.

## Evals run

```text
Read-only throwaway container from the service image, this branch mounted:
evals/run_reachable_replay_eval.py --days 41 --until 2026-12-22T22:00:00+00:00
  the table under "Outcome moved"; same numbers before and after the review fixes
Late 14-day Hub read, 336 stored hours, origins 2026-12-02 07:00Z to 2026-12-16 07:00Z:
  all: gap -0.018, SE 0.019, P(Hub better) 0.82
  no_outreach (filter live at the time): 207 h, gap -0.020, SE 0.016, P 0.89
Replies to outreach against the cut-off, last 120 days: 25 of 101 land in an hour called natural
```

## Docker/build/smoke checks

```text
The replay ran this branch's code in the live service image. No new image was built.
Live rows, the live grade and the migration: UNVERIFIED until deploy.
```

## Review findings fixed

- Finding: rows without a real fit stored a stand-in number.
  - Fix: NULL in every such case.
  - Evidence: `test_every_way_the_outreach_arm_is_not_a_fit_is_refused_for_timing`
- Finding: the rule could not be followed from outside orion-prediction.
  - Fix: the shared module and `current.outreach_timing_p`.
  - Evidence: `test_tick_issues_once_per_hour_only_early_and_settles_after_grace` reads it from `live()`
- Finding: the reader test missed several URL forms and env templates, flagged other services' own `/reachable` routes, and skipped orion-prediction. A second review found more missed forms and slow patterns.
  - Fix: new patterns, with bounds; every form is a test case; orion-prediction's own files are listed.
  - Evidence: `test_the_scan_catches_the_ways_outreach_could_reach_for_it`
- Finding: if the Hub stops stamping outreach, the clean number silently becomes the served one.
  - Fix: `fit.n_outreach_read`, `no_outreach_seen` and `last_exposed_origin`.
  - Evidence: `test_grade_flags_an_outreach_stamp_that_went_missing`
- Finding: the grade crashed on a row nobody had marked.
  - Fix: a missing mark reads as not exposed.
  - Evidence: `test_grade_survives_a_row_the_marking_missed`
- Finding: exposure is timed by the send, but a reply can come hours later.
  - Fix: measured and written into Known limits with the cost of a longer cut-off. Not changed: 3 h leaves 11 of 101 but marks 69% of hours, and 6 h keeps only 4 of 78 quiet-hour examples.
  - Evidence: the spec's Known limits table
- Finding: a test claimed to prove something that is true by construction, and two exposure counts looked contradictory.
  - Fix: the wording in the test and the spec; both counts carry their row set.
  - Evidence: the spec

- Finding (Orion): with no outreach stamps at all, the clean number was a copy of the served one and still looked clean.
  - Fix: the row says `no_outreach_read` and the number is NULL. `fit.hours_since_outreach` shows a stamp that stopped within days.
  - Evidence: `test_every_way_the_outreach_arm_is_not_a_fit_is_refused_for_timing`, `test_grade_flags_an_outreach_stamp_that_went_missing`
- Finding (Orion): "no second outreach while one is open" was only a sentence.
  - Fix: `fit.outreach_open`, and `outreach_timing_p` refuses that hour.
  - Evidence: `test_timing_refuses_an_hour_that_opens_with_outreach_already_waiting`
- Finding (Orion): nothing made a future timer measure what is left of the loop.
  - Fix: the static gate fails any file that names the clean number and is not listed as a timer with its hold-out's test. It cannot catch a false reason.
  - Evidence: `test_the_hold_out_check_catches_a_timer_without_one`

- Finding (third review, of the fixes above): the first hold-out check missed a direct SQL read and orion-prediction's own files; `GET /reachable` could give last hour's timing number; `fallback_rate` no longer counted every refusal.
  - Fix: the check covers the column and all files; the timing number is empty until this hour's row exists; new `timing_refused_rate`.
  - Evidence: `test_the_hold_out_check_catches_a_timer_without_one`, `test_tick_issues_once_per_hour_only_early_and_settles_after_grace`, `test_grade_reports_the_outreach_arm_and_its_fallback_rate`

- Finding (Orion, second round): the hold-out check accepted an empty file, an hour with no row left no trace, and nothing reads the missing-stamp signs.
  - Fix: the hold-out's test must say so in a test's name and name the timer, and a file that names both the forecast and the outreach sender counts as a timer; `grade.missing_hours`; the alarm is issue #5765, not built here. The gate still cannot judge whether a hold-out test is good.
  - Evidence: `test_the_hold_out_check_catches_a_timer_without_one`, `test_grade_counts_the_hours_that_have_no_row`

- Finding (review of that commit): the text said a running outage shows as an old `current.origin`, but `current` is empty once the last row is two hours old. And a settings template that names the outreach sender could never pass the timer check.
  - Fix: the wording, in the code and the spec; `.env_example` files are exempt from the sender rule (the timer's own code is still checked).
  - Evidence: `test_the_hold_out_check_catches_a_timer_without_one`

## Restart required

Juniper's yes first. One pull on the primary checkout does it: the deploy applies migration v3, then rebuilds and restarts orion-prediction. Every forecast family pauses for about a minute. The pull also deploys anything else merged since the last one, and any service whose image holds `orion/` if the planner picks it for the new shared file; name those in the ask.

```bash
ORION_DEPLOY_ASK="<services, what stops, how long>" git pull --ff-only
grep prediction_reachable_forecast_v3 ~/.orion/applied_migrations.log
```

## Risks / concerns

- Severity: low
- Concern: without the new column the whole service refuses to start, every forecast family, not only this one.
- Mitigation: the deploy script refuses to restart a service whose migration is unapplied. That the pull applies this file by itself is UNVERIFIED until the migration log shows it.
- Severity: low
- Concern: outreach touches nearly half of all hours. If it grows, the clean number has less to learn from.
- Mitigation: `fallback_rate` and `n_train_cold_positives_kept` show it.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4539
