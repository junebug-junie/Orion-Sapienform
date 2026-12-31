# Rest mode button shows "1 at rest"

## Why this exists

When a machine is put to rest, nothing on the Hub's main page says so. You have to open the Rest mode window to find out that circe or hecate is resting, and it is easy to forget one.

## The broader arc

Rest mode: Juniper can shut circe or hecate down without Orion's alarms treating it as a failure. The design is `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`. Later parts of that design (going to rest through cortex, a small model on athena, power control) are proposals and are not approved.

## What came before

- PR #5116 built rest mode: the saved record of which machine rests, the alarm holds, and the Rest mode button and window. This change adds a label to that button.

## Related tickets

- The proof on a real machine that rest mode holds the alarms and that a machine wakes by itself is issue #5118, closed on 2026-12-15 with that proof.

## What this changes

Juniper can see on the main Hub page that a machine is resting or waking, without opening the window.

## What this does not do

- It does not turn any machine on or off, and it does not change what resting means.
- It does not tell Orion anything new.
- It is not verified on the running Hub. It goes live when the primary checkout pulls the merge; see "Restart required".

## Summary

- The Rest mode button on the Hub now has a pill, like the "1 lent" pill on GPU leases. It says "1 at rest" when one machine is resting.
- While a machine is starting again it says "1 waking", then "1 starting" for the 10 minutes its services get to come up.
- The pill counts machines whose alarms are held right now. When no alarms are held there is no pill.
- It updates once a minute, and at once when you mark a machine, open the window, or come back to the browser tab. Hover shows which machine, and says "still running" while a machine is marked as resting but has not shut down yet.
- If the rest record cannot be read, the pill says "rest ?" and hover shows the error. The last known count is not kept.

## Files changed

- `services/orion-hub/static/js/rest-mode.js`: the pill, a one-minute read, and a guard so a slow read cannot undo a fresh mark
- `services/orion-hub/templates/index.html`: the pill on the button
- `services/orion-hub/static/js/rest-mode.test.js`, `services/orion-hub/tests/test_rest_mode_routes.py`: tests

- `services/orion-hub/tests/test_endogenous_outreach.py`: one unrelated test that sometimes hung in CI. It assumed a send takes its lock after one pause. It now waits for the lock.

## Schema / bus / API / env changes

None.

## Tests run

- `node --test rest-mode.test.js` with jsdom: 4 passed
- `pytest services/orion-hub/tests/test_rest_mode_routes.py`: 4 passed
- Headless Chromium on the final code, with the real button, window and script and a stand-in for the Hub's answers: "1 at rest", "1 waking", "1 starting" and "rest ?" each show when they should, the pill keeps reading after the window was opened and closed, a hidden tab stops reading and reads at once when it comes back, no page errors

## Review findings fixed

- Finding: when the record was slow to read, almost every reply was thrown away, so an old "1 at rest" stayed up with no error.
  - Fix: a reply is dropped only when something newer is already drawn.
  - Evidence: the overlapping-reads part of `click, confirm, post, render`

- Finding (Orion): the pill counted the record's status, not the alarm hold. The alarms stay held for 10 minutes after a machine comes back, and the pill was already gone. An overdue wake still said "1 waking" with the alarms back on.
  - Fix: the pill counts `alarms_held`, the same rule every alarm reads.
  - Evidence: `the pill counts hosts at rest and says nothing while all are awake`
- Finding (Orion): an unreadable record looked the same as "all awake".
  - Fix: the pill says "rest ?".
  - Evidence: the `bus_unavailable` part of `click, confirm, post, render`
- Finding (Orion): no test proved the one-minute read goes on after the window was opened and closed.
  - Fix: a test. The code was already right.
  - Evidence: `the pill polls again after the window was opened and closed`

- Finding (Orion): a tab in the background stops reading and stayed out of date for up to a minute after you came back to it.
  - Fix: it reads at once when the tab comes back.
  - Evidence: `a tab that comes back reads at once`, and the Chromium run

- Finding (Orion): "1 at rest" also shows for a machine that is marked but still on.
  - Fix: hover says "resting, still running" until its heartbeats have stopped.
  - Evidence: `the pill updates with the modal closed, and says the host has not shut down yet`, and the Chromium run

## Evals run

None. This is a display change.

## Restart required

None. The Hub serves `static` and `templates` straight from the primary checkout, `/mnt/scripts/Orion-Sapienform`, and reads the page template on every load, so pulling `main` there puts this live. Reload the page to see it. Ask Juniper before the pull. Proof after it: `curl -s http://localhost:8080/static/js/rest-mode.js | grep -c restModePill` is 0 today and must be above 0. Then hecate shows in the pill the next time Juniper puts it to rest.

## Risks / concerns

- Severity: low. A change made in another browser can take a minute to show.
- Issues opened: issue #5193 (the body atlas does not know about rest). Issues closed: none.
