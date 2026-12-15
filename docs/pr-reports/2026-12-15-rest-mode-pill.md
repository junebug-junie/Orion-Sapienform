# Rest mode button shows "1 at rest"

## Why this exists

When a machine is put to rest, nothing on the Hub's main page says so. You have to open the Rest mode window to find out that circe or hecate is resting, and it is easy to forget one.

## The broader arc

Rest mode: Juniper can shut circe or hecate down without Orion's alarms treating it as a failure. The design is `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`. Later parts of that design (going to rest through cortex, a small model on athena, power control) are proposals and are not approved.

## What came before

- PR #5116 built rest mode: the saved record of which machine rests, the alarm holds, and the Rest mode button and window. This change adds a label to that button.

## Related tickets

- The proof on a real machine that rest mode holds the alarms and that a machine wakes by itself is issue #5118. It stays open; this change does not affect it.

## What this changes

Juniper can see on the main Hub page that a machine is resting or waking, without opening the window.

## What this does not do

- It does not turn any machine on or off, and it does not change what resting means.
- It does not tell Orion anything new.
- It is not verified on the running Hub. It needs a Hub deploy after the merge.

## Summary

- The Rest mode button on the Hub now has a pill, like the "1 lent" pill on GPU leases. It says "1 at rest" when one machine is resting.
- While a machine is starting again it says "1 waking". When every machine is awake there is no pill.
- It updates once a minute, and at once when you mark a machine or open the window. Hover shows which machine.
- If the rest record cannot be read, the pill hides. The last known count is not kept, because an unreadable record means "awake" everywhere else too.

## Files changed

- `services/orion-hub/static/js/rest-mode.js`: the pill, a one-minute read, and a guard so a slow read cannot undo a fresh mark
- `services/orion-hub/templates/index.html`: the pill on the button
- `services/orion-hub/static/js/rest-mode.test.js`, `services/orion-hub/tests/test_rest_mode_routes.py`: tests

## Schema / bus / API / env changes

None.

## Tests run

- `node --test rest-mode.test.js` with jsdom: 4 passed
- `pytest services/orion-hub/tests/test_rest_mode_routes.py`: 4 passed
- Headless Chromium with the real button, window and script: "Rest mode 1 at rest" when hecate rests, no pill when all are awake, no page errors

## Review findings fixed

- Finding: when the record was slow to read, almost every reply was thrown away, so an old "1 at rest" stayed up with no error.
  - Fix: a reply is dropped only when something newer is already drawn.
  - Evidence: the overlapping-reads part of `click, confirm, post, render`

## Evals run

None. This is a display change.

## Restart required

orion-hub, from the clean primary `main` checkout. Ask Juniper first.

## Risks / concerns

- Severity: low. A change made in another browser can take a minute to show.
- Issues opened: none. Issues closed: none.
