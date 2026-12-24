## Why this exists

If the service that runs Orion's background work died at one exact moment, the run it was on was lost for good and nothing said so. The moment is after a step's results are saved and before the next checkpoint is saved. The resume sweep read that state as "finished".

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the issue list for checkpoint, resume and sweep. It is one bug, found while answering Orion's review of PR #5757.

## What came before

- PR #5757 made the sweep remember which runs are finished. It kept the old, wrong test for "finished", so this corrects what is remembered.
- PR #4855 fixed the same moment for runs that book a GPU first (letters, readings). This does it for runs the sweep drives.

## Related tickets

- A run that stops between a step's saved results and the next checkpoint is never resumed: issue #5801. This fixes it.
- The same gap for runs that book a GPU was fixed earlier: issue #4816. One leftover of it is fixed here.
- Self-sense answers already in hand should still be published after the run's deadline: issue #5491. That rule missed a run stopped in this gap, and now covers it.

## What this changes

A run killed in that gap is found at the next sweep and goes on, without repeating the step that was already done. A failed save no longer sends a run back to a new 10 to 40 minute turn.

## What this does not do

- It probably changes nothing Orion will notice today. Since 2026-09-25, when the run-state records start, every curiosity and self-sense run on record booked a GPU, and the sweep does not drive those. `GET /runs/unfinished` was empty on 2026-12-24.
- It covers only the runs the resume sweep drives: 50 saved threads of 14,887 at the last boot, all of them read as finished. The rest belong to the GPU-booking path or have their own writer.
- Old runs lost this way are not counted exactly. There are at most 50, because those 50 threads are all the sweep can ever call lost. (That 50 is from the boot log: 14,887 saved threads, 14,837 not the sweep's. It has nothing to do with the 14,887 booked runs counted below; the two totals are equal by chance.) After a deploy each lost one gets one `abandoned` row, or a normal end if only its last step was unsaved. The checkpoint tables are closed to Orion's read login, so the exact count needs Juniper's yes.
- It is not live. A clean start after the deploy does not prove it: until a `durable_run_resume` line with `checkpoint_missing=True`, or a row whose detail says `checkpoint_missing`, appears, the fix stays UNVERIFIED live. An ordinary resume writes the same line with `False`.
- If Juniper's count finds 0 old runs in the gap, then none of the saved runs the sweep drives was ever left there. The fix is then preventive, with test evidence only, and this report will say that instead of leaving the point open.
- If it finds N, expect N runs with a `checkpoint_missing` row at the first sweep, which runs at the start of the service. Stopped at the last step (`finish`): `resumed`, then `completed` (`failed` for a self-sense run that got no answers). Stopped at any earlier step and older than 24 h: `abandoned`. Younger than 24 h: `resumed`, and it goes on.
- The gap can still happen. Saving before the next step does not close it: a step's results and the checkpoint after them are two separate saves, and a process or a database connection can die between them.

## Summary

- "Finished" now means no next step and no step whose checkpoint is missing (`pending_node`).
- A run with only its input saved is read as its own kind. A self-sense run there was treated as a curiosity run and ended with nothing done.
- A new attempt is stamped only when the first step really is still to run.
- Checkpoints of these runs are saved before the next step starts, as GPU-booked runs already do.
- The same run cannot be started twice at once.
- A run whose last step is done ends as what it was, however old it is.
- A run's age counts from when it was asked for, so a first step that always fails is retried for at most `DURABLE_RUNS_MAX_AGE_HOURS` (24 h).
- An abandoned run that cannot be marked as ended is reported once per process, and no longer stops the sweep for the runs after it.
- `abandoned` in the boot and sweep lines counts runs marked as ended, not rows. A run whose mark was refused has its row but is not in that number; `durable_run_abandon_unsaved` names it.

## Outcome moved

Failure mode: a run that stops in the gap, at any of the five curiosity steps, went from never resumed to resumed. Shown in tests, not on the live service.

Live count, read only, 2026-12-24 11:20Z, from `durable_admission_runs`: 14,887 runs since 2026-09-14, 4 without an ending (`terminal is null`), the oldest of the 4 created at 09:59Z on 2026-12-24. Read again at 13:34Z: 14,934 runs, 7 without an ending, the oldest created at 12:08Z on 2026-12-24. So no old run is open there. In `substrate_durable_run_state` since 2026-09-25, the only runs not in that table were 78 `situation.update` runs, which the sweep skips. (That second table gets only the last row of a GPU-booked run, so it cannot show one that never ended.)

## Current architecture

`DurableRunner` drives LangGraph graphs over a Postgres checkpointer. Every 120 s a sweep lists the newest checkpoint of each thread and resumes the ones with a next node.

## Architecture touched

`services/orion-durable-runs` only: the runner, and one deadline test in the admission runtime.

## Files changed

- `services/orion-durable-runs/app/runner.py`: the fix
- `services/orion-durable-runs/app/admission_runtime.py`: the self-sense deadline exception sees the gap
- `services/orion-durable-runs/README.md`: the resume rule
- `services/orion-durable-runs/tests/test_run_stopped_between_writes_and_checkpoint.py`: new
- `services/orion-durable-runs/tests/test_admitted_self_sense_graph.py`: the gap past the deadline

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
orion-durable-runs, whole tests folder, throwaway Postgres 16: 2158 passed, 1 skipped
Round 3 change after that (the `checkpoint_missing` mark): the three files that cover it, 44 passed, 5 Postgres cases skipped here; CI runs them
The first version of the new tests on the old code: 9 of 10 failed
12 deliberate breaks of the fix, and 4 of the round 2 changes: each fails at least one test
```

The gap was made at each of the five curiosity steps on real Postgres, after the pruner ran over it, with langgraph 1.2.11 as in the image. Saves were refused there; no process was killed.

Cost of saving before the next step, on that local Postgres with a 20,000-character turn text: 3.1 ms per save (median), 32.5 ms against 29.3 ms for a whole run of fake steps. Not measured on the live database.

## Evals run

None. Nothing Orion says or chooses changes.

## Docker/build/smoke checks

None. No dependency or Docker file changed.

## Review findings fixed

- Finding: a self-sense run killed with only its input saved was driven through the curiosity graph and lost.
  - Fix: the first checkpoint's input is read.
  - Evidence: `test_a_run_killed_with_only_its_input_saved_starts_in_its_own_graph`
- Finding: if the save failed and the read after it failed too, the whole run started over.
  - Fix: no new attempt is stamped on a run that could not be read.
  - Evidence: `test_a_failure_with_an_unreadable_thread_does_not_send_it_back_either`
- Finding: a request arriving while the sweep picked the same run up drove it twice.
  - Fix: the start itself checks.
  - Evidence: `test_a_request_that_arrives_while_the_sweep_picks_the_run_up_does_not_drive_it_twice`
- Finding: steps after a refused save still ran, and ran again on the resume.
  - Fix: each checkpoint is saved before the next step.
  - Evidence: `test_a_save_that_fails_while_the_process_lives_does_not_redo_the_step`
- Finding: an old run whose last step was done was reported as abandoned.
  - Fix: it ends normally.
  - Evidence: `test_a_run_whose_last_step_is_done_ends_completed_however_old_it_is`
- Finding: a GPU-booked self-sense run in the gap after publishing failed at its deadline.
  - Fix: the exception looks at the saved step too.
  - Evidence: `test_driver_resumes_self_sense_publish_past_deadline`
- Finding (Orion): the gap was never shown on the real saver, nor that the pruner leaves it alone.
  - Fix: a Postgres test at every step, with the pruner run first.
  - Evidence: `test_on_postgres_the_gap_has_the_same_shape_survives_the_prune_and_is_resumed`
- Finding (Orion): an end that can never be saved would be retried forever.
  - Fix: one try per process, then abandoned.
  - Evidence: `test_an_old_end_that_cannot_be_saved_is_tried_once_then_abandoned`
- Finding (Orion): a run with only its input saved wrote rows with no correlation id.
  - Fix: the id comes from the saved input.
  - Evidence: `test_a_run_killed_with_only_its_input_saved_starts_in_its_own_graph`
- Finding (Orion, round 2): an abandoned run whose end cannot be saved got a new `abandoned` row at every sweep. The same error also ended that sweep, so runs after it were not reached.
  - Fix: one row per process, a `durable_run_abandon_unsaved` log line per sweep, and the sweep goes on.
  - Evidence: `test_an_abandoned_run_that_cannot_be_marked_is_reported_once_and_the_rest_are_still_reached`
- Finding (Orion, round 2): a first step that always fails was retried with no end.
  - Fix: the run's age counts from its request.
  - Evidence: `test_a_first_step_that_always_fails_is_abandoned_by_the_age_of_its_request`
- Finding (Orion, round 3): nothing in the log told a run from the gap from an ordinary resume, so no line could prove the fix.
  - Fix: `checkpoint_missing` in the log line and in the row's detail.
  - Evidence: `test_a_run_from_the_gap_says_so_and_an_ordinary_one_does_not`
- Finding: four deliberate breaks went unnoticed by the tests.
  - Fix: tests added for three. The fourth guarded a flag that is gone.

## Restart required

Needs Juniper's yes. After the merge, on the primary checkout, `orion-durable-runs` is rebuilt and restarted. Long jobs pause while it restarts.

## Risks / concerns

- Severity: low
- Concern: each step now waits for its checkpoint to be saved, so a slow database slows these runs.
- Mitigation: GPU-booked runs, which are all the recorded curiosity and self-sense runs, already work this way.

- Severity: low
- Concern: an abandoned run whose mark was refused is still open in the checkpoint store while its row says `abandoned`. Two things can still move it: a restart, if only its last step was unsaved (it gets one more try and can end `completed`), or a new request with the same run id. The later row is then the true one.
- Mitigation: none needed for the readers; the latest row wins.

- Severity: low
- Concern: no live signal shows what one save costs. The sweep line has only the connection pool's totals, for all work together.
- Mitigation: none here. No run on record would pay it today.

- Severity: low
- Concern: a run saved before this change has no request time, so a first step that always fails there still has no end. No recorded run takes this path today.
- Mitigation: none here.

- Severity: low, existed before
- Concern: a process killed after the last checkpoint is saved and before the end is published leaves a finished run with no end row.
- Mitigation: none here.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5879

🤖 Generated with [Claude Code](https://claude.com/claude-code)
