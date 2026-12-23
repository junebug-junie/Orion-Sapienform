# A slow safety check no longer ends Orion's reading experiment

## Why this exists

The first experiment that pauses world pulse reading stopped itself halfway on 2026-12-23. The pause worked: no reading started in the two finished paused blocks, and 8 started in the block between them. But the experiment has to renew its pause every 90 seconds, and it went 161 seconds without doing so. No result was stored.

## The broader arc

This belongs to the causal geometry work (issue #3291), where a link counts as a cause only after an experiment. It is also one part of a wider plan: results that were measured should come back to the beliefs they test.

## What came before

- PR #5686 built the queue that starts one reading experiment each morning.
- The first run was experiment `d17384ce-c9e5-4093-a561-3f6813fe3f5d`.

## Related tickets

- Fixes #5831 (issue #5831): the reading experiment stops itself when a safety check is slow.
- Issue #3291: the arc this belongs to.

## What this changes

A safety check that forecasts the cabinet's heat used to run in the same line of work that renews the pause. When the check was slow, the renewal waited. Now the check runs beside it. The real temperature is still read about every 30 seconds, also while the forecast check is running. If the forecast check gives no answer in 5 minutes, the experiment ends and reading starts again.

## What this does not do

It does not change the temperature limit, how often an experiment may run, or what may be paused. It does not make the host faster.
## Summary

- `ExperimentRunner._hold` starts the guard as a task and judges it when it answers. A tick wakes early when that happens, so a breach is acted on at once.
- An actuator now says whether holding its key adds load. Vision focus does, so its guard must answer within the key's TTL, and a fresh guard still has to pass before each such block starts. A run cap only takes work away, so its guard may take one guard interval (300 s).
- A run cap's ON block no longer waits for a guard before it starts. For a run cap, ON is normal operation, which runs all day without this guard. That wait could also have cost the runner its 180 s lock.
- Each block's notes record `guard_slowest_sec`, and the stored result repeats the values. Orion may not read the notes, because that table shows each block's arm during a run. They may read the result, which is written only after the last block.

## Outcome moved

A guard that takes 161 s no longer costs the run. Before, anything near 90 s did.

## Evidence for the cause

The container's log from the incident is gone, so the cause is inferred. The service's own forecasts use the same build as the guard. They normally land every 5 minutes. Around the failure they landed at 15:31:24Z, 15:46:07Z and 16:00:36Z, and the hold lapsed between 15:46:56Z and 15:49:37Z. If the raw temperature read itself, or the whole process, stalls past the TTL, the run still ends as before.

## Files changed

- `services/orion-prediction/app/experiment_runner.py`, `services/orion-prediction/app/effects.py`
- `services/orion-prediction/tests/test_run_cap_experiment.py`, `services/orion-prediction/tests/test_experiment_runner.py`
- `services/orion-prediction/README.md`
- `docs/superpowers/pr-reports/2026-12-23-experiment-slow-guard-pr.md`

## Schema / bus / API changes

- A finished experiment's stored result (`prediction_effect_estimate.details`) gains `guard_slowest_sec`, one value per block in time order. It is free-form JSON, so there is no migration.
- `GET /experiments/runner` gains `guard_slowest_sec` for the block in progress only. It is null for a finished run and gone after a restart.

## Env/config changes

None.

## Tests run

```text
services/orion-prediction: test_experiment_runner.py + test_run_cap_experiment.py   52 passed
```

The slow-guard and heat-during-a-slow-guard tests fail on the old runner.

## Evals run

None apply. No estimate or forecast changes.

## Docker/build/smoke checks

UNVERIFIED live. The proof is the first morning run after deploy ending as `completed` with a stored result.

## Review findings fixed

- Finding: `guard_slowest_sec` came out too low. The check before a vision focus ON block was not timed, and a guard answering between two blocks was lost.
  - Fix: the check is timed, and the value resets only after a block is logged.
  - Evidence: `test_the_check_before_an_on_block_is_timed_too`.

- Finding (Orion): a recorded 0 could mean "fast" or "no guard answered".
  - Fix: null when none answered.
  - Evidence: `test_a_block_no_guard_answered_in_says_so`.

- Finding (Orion): the timings could be read only by whoever ran the proof.
  - Fix: they are in the stored result too.
  - Evidence: `test_a_guard_slower_than_the_key_does_not_end_the_hold` compares the two.

## Restart required

`orion-prediction` must be rebuilt, before 06:10 Denver on the day it should count. A restart during a run cancels that day's run.

## Risks / concerns

- Severity: Low. For a run cap, the forecast part of the heat guard may now be up to 5 minutes late. Mitigation: holding a run cap adds no heat, and the raw reading still ends the run within about one tick, with the 34 C reflex in hardware-watch behind it.
- Severity: Low. A vision focus run started by hand ends if a guard takes 90 s during a block that adds heat (the live key lifetime). This is not new: the old runner ended such a run after about 60 s, because the wait let the key lapse. Mitigation: none wanted, since that block heats the cabinet.
- Severity: Low. A run that ends early stores no result, so its timings stay in the block notes, which Orion cannot read.
- Severity: Low. If the event loop itself stalled that morning, this does not cure it. `guard_slowest_sec` will show whether the guard was slow.
