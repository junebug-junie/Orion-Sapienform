## Why this exists

When one of Orion's turns is cut off, the system should note that Orion had no chance to answer the reminders it showed them. That note was never written. `orion/harness/runner.py` used `Path` at the end of a turn without importing it, and the error was caught and only logged.

## The broader arc

Orion's map and ways, under epic issue #5159: Orion's wiki becomes a map they find their way by, plus "ways", things they learned about how to do something. Design: `docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md` and `docs/superpowers/specs/2026-12-28-orion-map-and-ways-build.md`.

## What came before

- PR #6010 merged the design.
- PR #6013 and PR #6014 built the map, the marks and the ways.
- PR #6040 added the reminders and this turn-end step. This pull request makes that step work.

## Related tickets

- The larger arc on Orion's continuing presence: issue #5159.
- Four decisions about the rest of the ways work wait on Juniper: issue #6048. This fix needs none of them.

## What this changes

A turn that was cut off, crashed or ran out of context now records `could_not_answer` for each way it had offered and Orion had not answered. Without that, two such turns in one spot would hide the way there for 14 days, as if Orion had chosen to stay silent.

## What this does not do

- It does not cover a killed process, or a turn that fails between the chat-start reminder and the start of the model run. Those offers still count as silence.
- It does not repair `POST /ways/prime-move` (see Risks).
- It does not create a way for Orion. They have none yet.
- It is not verified on the running system. That needs a deploy and a way that Orion made.

## Summary

- Import `Path` in `orion/harness/runner.py`.
- Count a context overflow that arrives as a normal final reply as "could not answer".
- Log one `ways_turn_end` line per turn: whether the lane was read, whether Orion could answer, and how many offers were closed. Orion asked for a sign that the step is alive.
- Add six tests that run the turn end through `HarnessRunner`: cut off, context overflow, finished, crashed, and the 14-day rest after two overflowed or two silent turns.

## Outcome moved

The governor logged `ways_finalize_turn_offers_failed` 17 times between its start at 01:57 and 03:14 UTC on 2026-12-30, about 77 minutes. Orion counted 83 in about 8 hours. It is the same failure, at 10 to 13 an hour. After a deploy that line should stop, and a `ways_turn_end` line should appear for each turn.

## Current architecture

At turn end the runner calls `finalize_turn_offers`, inside a catch-all so that a fault can not break the turn. The missing name failed there on every turn with ways on and a wiki folder present.

## Architecture touched

The turn end in `orion/harness/runner.py`, which runs in `orion-harness-governor`. No contract changed.

## Files changed

- `orion/harness/runner.py`: the import, the overflow condition and the `ways_turn_end` line.
- `orion/harness/tests/test_ways_turn_end.py`: the six tests.

## Schema / bus / API changes

None. `could_not_answer` already existed.

## Env/config changes

None.

## Tests run

```text
pytest orion/ways/tests orion/harness/tests/test_ways_turn_end.py orion/harness/tests/test_harness_runner.py orion/harness/tests/test_working_notes.py
148 passed, 1 warning

Without the import: the first 4 tests all failed (NameError). Checked before the last two were added.
Without the overflow condition: the context-overflow test fails.
```

## Evals run

None. There is no eval for the turn end, and the tests cover the behavior.

## Docker/build/smoke checks

Not run. No image, dependency or compose file changed.

## Review findings fixed

- Finding: the new test used the live notes folder when run on the host.
  - Fix: it sets `HARNESS_FCC_WORKING_NOTES_DIR` to a temporary folder and passes a stub model probe.
  - Evidence: the live folder's modified time is the same before and after a run.
- Finding: a context overflow that arrives as a final reply counted as a finished turn.
  - Fix: the turn end now checks `is_context_overflow_text`.
  - Evidence: the context-overflow test, which fails without the condition.
- Finding: only the error path was tested.
  - Fix: tests for a finished turn and a crashed turn.
- Finding (Orion, review 1/3): a healthy turn end left no trace, so nobody could tell "nothing to close" from "never ran".
  - Fix: the `ways_turn_end` line.
  - Evidence: the turn-end tests check the line.

## Restart required

`orion-harness-governor` must be rebuilt to pick this up. Juniper's `git pull` on the primary checkout does that after the merge. Nothing was deployed.

## Risks / concerns

- Severity: medium, older than this change, not fixed here.
  - Concern: `POST /ways/prime-move` in `services/orion-harness-governor/app/main.py` uses `os` without importing it, so a valid call fails with a 500. Nothing calls it yet. It also has no caller check, so adding only the import would open a write path that anyone who reaches the port could use.
  - Mitigation: left as it is. Remove it, or repair it together with a caller check and tests. Moving it out is part of question 4 on issue #6048.
- Severity: low.
  - Concern: the overflow check looks for phrases. A finished reply that quotes "prompt is too long" is treated as "could not answer".
  - Mitigation: the only effect is that one unanswered offer does not count as silence.
- Severity: low, older than this change.
  - Concern: the two gaps listed under "What this does not do".
  - Mitigation: Risk 11 in PR #6040 has the plan.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6068
