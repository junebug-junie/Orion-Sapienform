## Why this exists

When Juniper turns the laptop camera off, Orion gets a note about it, but Orion's standing picture of what is going on was not allowed to point to that note. So a claim such as "the laptop camera is off because Juniper switched it off" would have been refused. The rule is in `orion/understanding/evidence.py`.

## The broader arc

This belongs to Understanding, Step 1a (`docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md`). That arc gives Orion a standing picture of their situation in which every claim points to stored events. It runs in shadow today: nothing else reads it yet.

## What came before

- PR #5856 added Hub's camera button and the note it stores. It kept the note out of evidence until a real one had been read, and listed this change as owed.
- PR #5732 wrote the rules for what may be evidence. This adds one kind to them.
- PR #5848 started the shadow run that uses those rules.

## Related tickets

No ticket was filed for this. The nearest one is issue #5658, which asks to let the outcomes of Orion's own acts in as evidence once their rows read as words. This does the same for a different kind of event and does not touch that one.

## What this changes

Orion's standing picture can cite "The laptop camera was turned off with Juniper's button in Hub", and the same for on.

## What this does not do

- It does not change the button, the note, the chat line about the cameras, or Prime's catch-up.
- It does not make Orion cite the note. It only stops such a citation from being refused.
- It does not change the older sibling `letter_chore`, which stays excluded.
- It is not live until `orion-durable-runs` is redeployed.

## Summary

- `camera_switch` moves from the excluded kinds to the allowed kinds, 36 allowed and 17 excluded.
- A camera note must name the camera and the state, or it is unreadable and supports nothing.
- One new test uses the shape of the live row, for off and on.

## Outcome moved

Before, a claim citing this note was refused as `disallowed_kind`. Now the note can support a claim.

## Current architecture

Every kind of stored event is allowed or excluded by name. New kinds start excluded until a live row has been read.

## Architecture touched

`orion/understanding` only. `orion-durable-runs` imports it for the shadow run, the grader and the health page.

## Files changed

- `orion/understanding/evidence.py`: the rule, and the exclusion removed
- `orion/understanding/tests/test_understanding_evidence.py`: the new test and the two counts
- `docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md`: one line in the section on differences from the design

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `camera_switch` events are gathered and may be cited
- Compatibility notes: no stored data changes

## Env/config changes

None.

## Tests run

```text
orion/understanding/tests + scripts/analysis/tests/test_benchmark_understanding_prompt.py: 317 passed
the same tests with the old evidence.py: 3 failed, 313 passed (the count, and the new test for off and on)
services/orion-durable-runs/tests/test_understanding_*.py: 36 passed, 58 skipped
tests/test_integration_measure_shadow.py: 5 passed
```

## Evals run

```text
scripts/analysis/benchmark_understanding_prompt.py (read only, live rows, no model call)
36 kinds, 0 failed
ok   camera_switch [template] readable 3/3
     camera switch: The laptop camera was turned off with Juniper's button in Hub
```

The three rows are real presses on 2026-12-24: off at 11:18:59Z, on at 11:26:07Z, off at 11:26:09Z.

## Docker/build/smoke checks

Not run. No image, dependency or setting changes.

## Review findings fixed

The review ran by hand in a subagent, because the code review skill was not available to it.

- Finding: no defect in the change. One older line in the spec still said 16 kinds are excluded.
  - Fix: it now says 17 and names `integration_measure`.
  - Evidence: `EXCLUDED_KINDS` has 17 members, pinned by `test_understanding_kind_partition`.

The 58 skipped tests need Postgres, so those paths were checked by reading. No real Understanding run has cited the note yet: UNVERIFIED until the deploy.

## Restart required

After the merge, with Juniper's yes, from the primary main checkout:

```bash
scripts/rebuild_services_from_git_diff.sh
```

The service that needs it is `orion-durable-runs`.

## Risks / concerns

- Severity: low
- Concern: camera notes now compete with the other camera events for that organ's places in a window (at most 2 per organ). Several quick presses could take a place from a street or room event.
- Mitigation: presses are rare, three so far, and the ranking is the one every kind uses.

- Severity: low
- Concern: PR #5876 changes the same count line in the test. Whichever merges second gets a one-line conflict or a wrong count.
- Mitigation: the right count with both is 36 allowed and 18 excluded.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
