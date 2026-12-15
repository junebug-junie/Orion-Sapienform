## Why this exists

After Hub restarts, its GPU marquee can show turns as "unknown lane · unknown running" for hours after they have ended. On 2026-12-15 two dead turns stayed there for 5.7 hours. Hub only marked a turn finished when the same Hub process had started it.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` for "marquee" and "activity", and the issue list for "marquee". This is a bug fix to Hub's "running right now" display.

## What came before

- PR #2172 added the marquee. This fixes how it ends a turn it did not start.
- PR #4721 made the marquee show which GPU a turn holds. This leaves that alone.

## Related tickets

- Restarting Hub hands back the GPU of a background turn that is still running, so the turn dies with a 503. Found while tracing this bug; not fixed here: issue #5146.
- The wait that keeps a rebuild from killing a chat turn cannot see a chat turn Hub lost track of. Found in Orion's round 2 review; not fixed here: issue #5148.
- The marquee should say plainly when it does not know which GPU a turn is on. Close to this, not fixed here: issue #4749.

## What this changes

A turn that was running when Hub restarted leaves the "unknown lane" row when it ends. If it failed, it reads as failed. If Hub misses the ending, the turn is dropped after 30 minutes of silence. Its time now reads "seen for", because Hub did not see it start.

## What this does not do

- It does not stop those turns from dying. That is issue #5146.
- It does not rename the "unknown lane" label.
- It is not verified on the running system. Hub has not been restarted with this code.

## Summary

- A turn Hub did not start is marked as an orphan.
- An orphan ends on its own `result` step, with success or failure read from that step.
- Only model or tool steps after that (`assistant`, `user`, `tool_progress`) reopen it. Hooks, task notes, `context_pressure` and cockpit markers do not.
- An orphan with no step for 30 minutes is dropped. A later step brings it back.
- Hub logs each orphan when first seen and when dropped. The drop line names the GPU seat (if known) and whether a result was ever seen.
- A failed orphan with no error text reads `no_result`, the same as turns Hub did start.
- The snapshot has a new `seen_only` flag, and the page shows "seen for".
- Turns Hub did start behave as before.

## Outcome moved

Failure mode removed, in tests: finished turns no longer stay "running" after a Hub restart.

## Current architecture

`RuntimeActivity` keeps turns in Hub's memory. `turn_requested` opens a turn and `turn_finished` closes it. After a restart the new process only sees `harness_step` messages, so it opened a record that nothing ever closed.

## Architecture touched

Hub's in-memory activity tracker and the marquee page script.

## Files changed

- `orion/hub/runtime_activity.py`: ends or drops orphan turns
- `orion/hub/tests/test_runtime_activity.py`: regression tests
- `services/orion-hub/static/js/runtime-activity.js` and its test: "seen for" wording
- `services/orion-hub/README.md`: describes the new rule
- `docs/superpowers/pr-reports/2026-12-15-marquee-ghost-turns-pr.md`: this report

## Schema / bus / API changes

- Added: `seen_only` (true or false) on each turn in `GET /api/runtime-activity`
- Removed: none
- Renamed: none
- Behavior changed: `GET /api/runtime-activity` now moves orphan turns from `running` to `recent`.
- Compatibility notes: none

## Env/config changes

None. No `.env_example` change, so no env sync was needed.

## Tests run

```text
pytest -p no:langsmith_plugin orion/hub/tests/test_runtime_activity.py + the Hub test files that mention runtime activity
58 passed

node --test services/orion-hub/static/js/runtime-activity.test.js
16 passed
```

The two tests for the bug failed without the fix.

## Evals run

No eval harness exists for this display. As a one-off check I replayed 7 days of real steps from `orion_turn_step` (79,060 steps, 1,882 turns) through the new rule, treating every turn as an orphan and adding the working-notes marker last. 1,601 ended as finished. 281 stayed open: 277 have no `result` step, and 4 did more work after their last result. No turn was dropped while still working.

## Docker/build/smoke checks

Not run. Live effect is UNVERIFIED.

Live evidence for the bug, read-only, on 2026-12-15: Hub restarted at 14:52:07Z. Turn `50674926` ended with a 503 result step at 14:56:25Z, and `/api/runtime-activity` still listed it as running after that step.

## Review findings fixed

- Finding: a `context_pressure` note after the result reopened the turn.
  - Fix: that note no longer changes an orphan's state.
  - Evidence: `test_context_pressure_after_the_result_does_not_reopen_an_orphan`
- Finding (Orion, round 1): the working-notes marker and other trailing notes reopened a finished turn.
  - Fix: only model or tool steps reopen it.
  - Evidence: `test_a_trailing_note_after_the_result_does_not_reopen_an_orphan` and the replay above
- Finding (Orion, round 1): dropped turns left no trace, and the time shown was not the real running time.
  - Fix: two log lines, and "seen for" wording.
  - Evidence: `test_silent_orphan_turn_ages_out_but_a_requested_one_stays` and the page script test
- Finding (Orion, round 1): the provider-error text check had no live case.
  - Fix: removed. The CLI's own `is_error` flag decides.
  - Evidence: a local 503 test against the CLI gave `is_error: true`; the step store has no result that opens with that text

- Finding (Orion, round 2): the drop line could not tell a turn that never ended from one that was reopened.
  - Fix: added `seat` and `had_result` to it.
  - Evidence: `test_silent_orphan_turn_ages_out_but_a_requested_one_stays`
- Finding (Orion, round 2): an empty failed result read `error`, but Hub's normal path reads `no_result`.
  - Fix: both read `no_result`.
  - Evidence: `test_orphan_turn_is_finished_by_its_result_step`

## Restart required

Hub must be rebuilt after merge, from the primary `main` checkout, with Juniper's yes first.

```bash
ORION_DEPLOY_ASK="rebuild orion-hub for the marquee fix; Hub is down while it restarts" scripts/safe_docker_build.sh orion-hub up -d --build
```

Before the rebuild, check that no background run is going (latest row in `substrate_durable_run_state` is `running` or `resumed`) and that `GET /api/runtime-activity` shows no running turn.

After the rebuild, check that a turn Hub did not see start shows `seen_only: true` and leaves `running` on its result step, and that Hub's log has `runtime_activity_orphan_turn_seen`. If no turn crosses the restart, this stays UNVERIFIED. Do not kill a turn to test it.

## Risks / concerns

- Severity: low
- Concern: an orphan that is silent for over 30 minutes but still working disappears from the marquee until its next step.
- Mitigation: its next step brings it back.
- Concern: restarting Hub can kill background turns in progress (issue #5146).
- Mitigation: run the two checks above before the rebuild. A turn can still start between the check and the restart.
- Issues opened: issue #5146, issue #5148. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5147
