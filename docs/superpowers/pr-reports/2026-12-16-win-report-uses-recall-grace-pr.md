## Why this exists

The grading script for the attention winner test waited 2 h 41 min for a GPU seat and gave it up almost at once. The GPU pool asked for the seat back after 15 seconds and allowed about 10 minutes to finish. The script stopped at its next check. If the real grading goes the same way, it could take many waits of hours each.

## The broader arc

`docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md` asks: if Orion is offered what just won their attention, do they act on it? This helps the grading at the end of that test finish.

## What came before

- PR #5241 added the report, the grading script and its rehearsal.

## Related tickets

- The grader has not passed a live rehearsal yet: issue #5250. This PR does not close it.
- The GPU pool answers too slowly under load: issue #3916. It made 4 of the rehearsal's 5 calls fail. This PR does not fix that.

## What this changes

When the pool asks for the seat back, grading goes on for at most 9 more minutes, or less if the pool's own deadline is sooner. Then the seat is handed over. Running the same command again does the rest.

## What this does not do

- It does not ask the pool for more time, and it changes no pool setting.
- It does not change the running test, its rules, or what Orion sees.
- It does not change any other eval. They still stop at once.

## Summary

- `OperatorLane.check` takes an optional `min_grace_sec`: keep a recalled seat while that much of the pool's grace is left. Without it, nothing changes.
- The grading script uses it, with its own cap of 10 minutes. No new question starts in the last of those minutes.
- The last calls get a shorter time limit, so a stuck call should not outlive the seat.
- A recall is no longer counted as a failed call.

## Outcome moved

Grading time after a recall: from almost none to at most 9 minutes. UNVERIFIED live.

## Current architecture

The pool marks a hold `recalling` and gives it a deadline. Until then it still grants calls under that hold. The shared helper raised `LaneRecalled` at its first check after the recall.

## Architecture touched

`orion/evals/leased_llm.py` (shared by evals) and the grading script in orion-durable-runs.

## Files changed

- `orion/evals/leased_llm.py`: `grace_left_sec`, and the optional argument of `check`
- `services/orion-durable-runs/evals/attention_win_report.py`: uses the grace, caps it, and counts correctly
- `services/orion-durable-runs/README.md`: says so
- the two test files

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none on the bus
- Compatibility notes: `check()` with no argument works as before

## Env/config changes

None.

## Choices to check

- **The cost.** Work that waits for that seat can now wait up to about 9 minutes longer, only while this script runs. A run of the pool's own durable jobs gets the same 10 minutes. When only background image work waits, the pool would allow an hour. The script does not use it.

## Tests run

```text
orion/evals/tests/test_leased_llm.py: 28 passed
services/orion-durable-runs/tests/test_attention_win_report.py: 12 passed, 8 skipped (they need a database; CI runs them)
9 deliberate breaks: each one fails a test
```

## Evals run

```text
None with this code. The rehearsal of issue #5250 is queued with the code of PR #5241.
```

## Docker/build/smoke checks

No image was built. The script runs from a checkout, not in a container.

## Review findings fixed

- Finding: with only background image work waiting, the pool's grace is 60 minutes, not 10.
  - Fix: the script's own cap of 10 minutes.
  - Evidence: `test_an_hour_of_grace_is_not_used_up`
- Finding: the shorter time limit was not passed to the gateway, so a stuck last call could outlive the seat.
  - Fix: it is passed on.
  - Evidence: the test checks it on every call

Left as they are, both low:

- When the GPU's host goes to rest, the script tries for about 2 minutes and then stops with a general error. Answers are kept.
- After a failed last call the script can hold the seat for up to 15 more seconds. The pool ends the hold at its deadline anyway.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: live behaviour after a recall is UNVERIFIED.
- Mitigation: the rehearsal of issue #5250, before the test ends.

Issues opened: none. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5303

🤖 Generated with [Claude Code](https://claude.com/claude-code)
