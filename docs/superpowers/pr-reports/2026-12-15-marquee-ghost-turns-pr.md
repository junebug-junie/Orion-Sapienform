## Why this exists

After Hub restarts, its GPU marquee can show turns as "unknown lane · unknown running" for hours after they have ended. On 2026-12-15 two dead turns stayed there for 5.7 hours. Hub only marked a turn finished when the same Hub process had started it.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` for "marquee" and "activity", and the issue list for "marquee". This is a bug fix to Hub's "running right now" display.

## What came before

- PR #2172 added the marquee. This fixes how it ends a turn it did not start.
- PR #4721 made the marquee show which GPU a turn holds. This leaves that alone.

## Related tickets

- Restarting Hub hands back the GPU of a background turn that is still running, so the turn dies with a 503. Found while tracing this bug; not fixed here: issue #5146.
- The marquee should say plainly when it does not know which GPU a turn is on. Close to this, not fixed here: issue #4749.

## What this changes

A turn that was running when Hub restarted leaves the "unknown lane" row when it ends. If it failed, it reads as failed. If Hub misses the ending, the turn is dropped after 30 minutes of silence.

## What this does not do

- It does not stop those turns from dying. That is issue #5146.
- It does not rename the "unknown lane" label.
- It is not verified on the running system. Hub has not been restarted with this code.

## Summary

- A turn Hub did not start is marked as an orphan.
- An orphan ends on its own `result` step, with success or failure read from that step.
- Any later real step (such as a turn-end review) reopens it. A `context_pressure` note does not.
- An orphan with no step for 30 minutes is dropped. A later step brings it back.
- Turns Hub did start behave as before.

## Outcome moved

Failure mode removed, in tests: finished turns no longer stay "running" after a Hub restart.

## Current architecture

`RuntimeActivity` keeps turns in Hub's memory. `turn_requested` opens a turn and `turn_finished` closes it. After a restart the new process only sees `harness_step` messages, so it opened a record that nothing ever closed.

## Architecture touched

Hub's in-memory activity tracker only.

## Files changed

- `orion/hub/runtime_activity.py`: ends or drops orphan turns
- `orion/hub/tests/test_runtime_activity.py`: regression tests
- `services/orion-hub/README.md`: describes the new rule
- `docs/superpowers/pr-reports/2026-12-15-marquee-ghost-turns-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `GET /api/runtime-activity` now moves orphan turns from `running` to `recent`. The shape is the same.
- Compatibility notes: none

## Env/config changes

None. No `.env_example` change, so no env sync was needed.

## Tests run

```text
pytest -p no:langsmith_plugin orion/hub/tests/test_runtime_activity.py + the Hub test files that mention runtime activity
53 passed, 17 warnings in 29.06s
```

The two tests for the bug failed without the fix.

## Evals run

None. This display has no eval harness; the rule is fixed logic and is covered by the tests.

## Docker/build/smoke checks

Not run. Live effect is UNVERIFIED.

Live evidence for the bug, read-only, on 2026-12-15: Hub restarted at 14:52:07Z. Turn `50674926` ended with a 503 result step at 14:56:25Z, and `/api/runtime-activity` still listed it as running after that step.

## Review findings fixed

- Finding: a `context_pressure` note after the result reopened the turn.
  - Fix: that note no longer changes an orphan's state.
  - Evidence: `test_context_pressure_after_the_result_does_not_reopen_an_orphan`
- Finding: an upstream error sent as a normal answer read as success.
  - Fix: the result text is checked for a provider error.
  - Evidence: `test_orphan_result_that_is_an_upstream_error_reads_as_failed`

## Restart required

Hub must be rebuilt after merge, from the primary `main` checkout, with Juniper's yes first.

```bash
ORION_DEPLOY_ASK="rebuild orion-hub for the marquee fix; Hub is down while it restarts" scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low
- Concern: an orphan that is silent for over 30 minutes but still working disappears from the marquee until its next step.
- Mitigation: its next step brings it back.
- Concern: restarting Hub can kill background turns in progress (issue #5146).
- Mitigation: deploy when no background turn is running.
- Issues opened: issue #5146. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5147
