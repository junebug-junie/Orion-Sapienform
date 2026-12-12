# PR report: fold a live consult into one line

Superseded for the click rule by PR #5036. A tap on the open text folds at once. A drag copies the words. A double-click folds on the first click and does not select a word. The lines below are the rule this pull request shipped. PR #5036 replaced that rule.

## Summary

- A live consult no longer paints every reply in full. Turns of one consult fold into a single line: who spoke last, how many turns, and the first sentence.
- A click on that line opens the chain. Another click on it folds it.
- A click in the open text, a double- or triple-click, or a drag selects text and never folds it, so the words can be copied. The browser's own click count (`event.detail`) marks the 2nd and 3rd click, so the OS double-click time decides, not a fixed timer.
- Each new turn moves the line to the bottom of the thread, where chat scrolls. It also replaces that consult's page-load summary line, so one consult never shows two lines.
- A turn frame with no consult id is dropped.
- A brief that is waiting for Yes or No stays open. The one-line summaries already shown after a reload stay as they were.
- The folded text still has no turn id and no message body, so it stays out of Orion's chat context.

## Outcome moved

The Hub thread stays readable while a consult is running. Opening a consult is a click. Copying its text still works.

## Current architecture

`consult_turn` frames arrive on the Hub chat socket and `renderTurn` in `services/orion-hub/static/js/consult.js` appended one full block per reply. After a reload, `GET /api/consults` already showed other consults as one collapsed line. The live path did not.

## Architecture touched

- Hub chat rendering in `static/js/consult.js` only.

No bus channel, schema, or API change.

## Files changed

- `services/orion-hub/static/js/consult.js`: group live turns of one consult into a collapsed chain, and ignore a click that is selecting text
- `services/orion-hub/tests/test_consult_js.py`: the chain, the click, the double-click, a slow double-click, a drag that ends inside, the summary replacement, the move to the bottom, and a frame with no id
- `services/orion-hub/README.md`: the chat sentence matches the live fold

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: live consult turns render as one collapsed chain per consult
- Compatibility notes: a page already open keeps the old script until it reloads

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not run, no env change
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-hub/tests/test_consult_js.py -q
21 passed in 5.70s   (PATH must hold node; without it these tests skip)
```

Real browser (headless Chromium 1255 over the DevTools protocol, real mouse events, real Selection API), script kept at /tmp/consult-browser-check/check.mjs:

```text
header click opens                         -> open
slow double-click on open text (600 ms gap) -> stays open, word "Reply" selected
mouse drag inside open text                 -> stays open, "ly sentence. Lots m" selected
selection from outside text into the line   -> anchor and focus are text nodes; click does not fold
plain header click, no selection            -> folds
```

## Evals run

```text
No eval. The node tests drive the click, the double-click, and the drag-selection.
```

## Docker/build/smoke checks

```text
Not run. Static JavaScript only. Hub serves it from the main checkout's static mount.
```

## Review findings fixed

- Finding (Orion review 1): a live turn left the consult's page-load summary line in place, so one consult showed two lines.
  - Fix: `renderTurn` removes the matching `consult-summary` and marks it shown.
  - Evidence: test_a_live_turn_replaces_the_consults_summary_line_and_a_reload_pass_does_not_repaint_it
- Finding (Orion review 2): later turns updated a line higher up while chat scrolled to the bottom.
  - Fix: each turn re-appends the chain at the bottom.
  - Evidence: test_a_new_turn_moves_its_chain_to_the_bottom_of_the_thread
- Finding (Orion review 3, confirmed in headless Chromium): with the 400 ms timer, a double-click slower than 400 ms on open text folded it.
  - Fix: timer removed. Only the top line toggles; clicks in the open text never fold; clicks with `event.detail > 1` never fold.
  - Evidence: browser check above, test_a_slow_double_click_never_folds_the_open_chain
- Finding (Orion review 4): the selection check read only the anchor end.
  - Fix: anchor, focus, or `Selection.containsNode(chain, true)`.
  - Evidence: test_a_drag_that_ends_inside_the_chain_does_not_fold_it, browser check above
- Finding (code review subagent): replacing the summary line hid the consult's earlier turns, because a chain that starts mid-consult held only the turns that arrived live.
  - Fix: a new chain that starts past turn 1 fetches `/api/consults/<id>` and places the earlier turns in turn order, skipping any already shown.
  - Evidence: test_a_chain_that_starts_mid_consult_backfills_the_earlier_turns_in_order, test_a_chain_from_turn_one_does_not_fetch
- Finding (Orion review 6): a frame with no consult id painted an unlabeled fold.
  - Fix: dropped.
  - Evidence: test_a_turn_without_a_consult_id_is_dropped

## Restart required

```text
No restart required. Hub reads static files from the main checkout and rebuilds the script address from the file time on each page load. After this is on main, reload the Hub page.
```

## Risks / concerns

- Severity: low
- Concern: no switch turns the fold off; revert is the undo. Live behavior in Juniper's browser is UNVERIFIED until this is on main and the Hub page is reloaded.
- Mitigation: headless Chromium check above. A brief that needs an answer is not folded.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4691
