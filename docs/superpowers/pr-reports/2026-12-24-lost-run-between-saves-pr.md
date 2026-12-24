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
- It does not bring back runs lost before 2026-09-25, and I could not count them. The checkpoint tables are closed to Orion's read login. If any exist, the first sweep after a deploy abandons each one, once, with one event each, unless only its last step was unsaved, which then ends normally.
- It is not live.

## Summary

- "Finished" now means no next step and no step whose checkpoint is missing (`pending_node`).
- A run with only its input saved is read as its own kind. A self-sense run there was treated as a curiosity run and ended with nothing done.
- A new attempt is stamped only when the first step really is still to run.
- Checkpoints of these runs are saved before the next step starts, as GPU-booked runs already do.
- The same run cannot be started twice at once.
- A run whose last step is done ends as what it was, however old it is.

## Outcome moved

Failure mode: a run that stops in the gap, at any of the five curiosity steps, went from never resumed to resumed. Shown in tests, not on the live service.

Live count, read only, 2026-12-24 10:17Z, from `substrate_durable_run_state`: 14,761 runs since 2026-09-25, none whose last row leaves it without an ending. The only runs not in `durable_admission_runs` were 78 `situation.update` runs, which the sweep skips.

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
orion-durable-runs, whole tests folder: 1785 passed, 365 skipped (the Postgres half needs a test database)
The first version of the new tests on the old code: 9 of 10 failed
12 deliberate breaks of the fix: each fails at least one test
```

The gap itself was tested with LangGraph's in-memory saver, version 1.2.11 as in the image. It was not reproduced on Postgres.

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
- Finding: four deliberate breaks went unnoticed by the tests.
  - Fix: tests added for three. The fourth guarded a flag that is gone.

## Restart required

Needs Juniper's yes. After the merge, on the primary checkout, `orion-durable-runs` is rebuilt and restarted. Long jobs pause while it restarts.

## Risks / concerns

- Severity: low
- Concern: each step now waits for its checkpoint to be saved, so a slow database slows these runs.
- Mitigation: GPU-booked runs, which are all the recorded curiosity and self-sense runs, already work this way.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5879

🤖 Generated with [Claude Code](https://claude.com/claude-code)
