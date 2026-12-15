# Rest mode button shows "1 at rest"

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
