# PR report: fold a consult from the text, not only the top line

## Why this exists

A long consult is hard to close. The only close control is a thin line at the top of the text, so she has to scroll back up and find it. She asked to close it from the text she is already reading, and still be able to copy.

## The broader arc

This sits in the consult lane from `docs/superpowers/specs/2026-11-11-consult-claude-before-juniper-design.md`. Orion takes a plumbing question to Claude, and their turns show in Hub chat, before one brief reaches her. The arc is that conversation. This change is only how a long one folds so the thread stays readable.

## What came before

PR #4691 folded each live consult into one line and opened or closed it from that line. Orion's review on that same pull request kept clicks in the text from folding, so a double-click could select a word. That is the rule this change loosens: a plain click in the text now folds, after a short wait, and a double-click or a drag still does not.

## Related tickets

Issue #4722 asks someone to watch one real consult fold in Hub after PR #4691. This does not close it. The check on that ticket still wants a person's eyes on a live consult. Its steps were updated in a comment on issue #4722 for this change: a click in the text folds too, and the top line stays pinned while she scrolls.

## What this changes

In Hub chat, a click in the open consult text folds the whole consult. The top line also stays pinned to the top of the thread while she reads, and a click on that line still folds at once. A double-click or a drag still selects the words.

## What this does not do

It does not change briefs that are waiting for a Yes or No. It is not verified on the running Hub until this is on main and the page is reloaded.

## Summary

- A click in the open consult text folds the chain. She no longer has to scroll back to the top line.
- That fold waits a short moment, so a double-click can still select a word.
- A drag that is selecting text does not fold the chain.
- The top line stays pinned to the top of the thread while the consult is open.

## Outcome moved

Closing a long consult happens where she is reading. Copying the text still works.

## Current architecture

Live consult turns already fold into one line. Only a click on that top line opened or folded the chain. A click in the text did nothing, so a long consult meant scrolling back up to find the line.

## Architecture touched

- Hub chat rendering in `static/js/consult.js` only.

No bus channel, schema, or API change.

## Files changed

- `services/orion-hub/static/js/consult.js`: a click in the open text folds the chain after the double-click window; a mouse press or a new turn cancels that waiting fold; the top line carries the `consult-chain-pin` class
- `services/orion-hub/static/css/style.css`: `.consult-chain-pin` pins the top line inside its own chain, at the scroll edge, in the thread's own colour
- `services/orion-hub/tests/test_consult_js.py`: a body click folds; a double-click that has a selection does not; a double-click whose selection lands after click 2, a double-click with no selection, a drag started inside the wait, and a new turn inside the wait all keep it open
- `services/orion-hub/README.md`: the chat sentence matches the new click
- `services/orion-hub/evals/consult_fold_browser.py` + `tests/test_consult_fold_browser_smoke.py`: browser smoke on the real index.html + app.js + consult.js, mocked `/api/consults?recent_hours=48` and chat socket; runs on every pull request in `.github/workflows/schedule-browser-smoke.yml` (replaces the hand-run `evals/consult_fold_browser.mjs`)

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a click in the open consult text folds it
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
37 passed in 23.90s
python services/orion-hub/evals/consult_fold_browser.py  (wrapped by tests/test_consult_fold_browser_smoke.py)
26 PASS, ok
```

Mutation check: with the mouse-press cancel replaced by a handler that does nothing,
the press test and the drag test fail (`2 failed, 24 passed`).

## Evals run

```text
No eval. The node tests drive the body click, the double-click, and the drag.
```

## Docker/build/smoke checks

```text
No Docker. Static JavaScript and CSS only. Hub serves it from the main checkout's static mount.

Headless Chromium 1255 over the DevTools protocol, real mouse events, a test page that copies
the thread box (index.html: p-3 padding, gray-950/60 over the gray-900 chat card, overflow-y auto),
the real style.css and consult.js. Script at /tmp/keepup4917/check.mjs.

pin computed style                        -> sticky, top -12px, rgb(9, 14, 26), z-index 1
pin top vs thread box, two open chains    -> scroll 0: [13, 693]; 500: [1, 193]; 800: [-131, 1]
                                             (each line pins only inside its own chain; never stacked)
single click in text                      -> folds after the wait
click, then press-and-drag 150 ms later   -> stays open, 65 characters selected
real double-click on text                 -> stays open
click, then a new turn 150 ms later       -> stays open
```

With `top: 0` the same check put the pinned line 12 px down (pin top 13) and a screenshot showed
text in the strip above it. `top: -12px` fixed that.

## Review findings fixed

- Finding (Orion review 1, Q1): the waiting fold was re-checked only when it fired, so a drag started inside the wait, or a new turn landing in it, could fold the text.
  - Fix: a mouse press in the chain and a new turn both cancel the waiting fold.
  - Evidence: test_a_drag_started_inside_the_fold_window_cancels_the_fold, test_a_new_turn_inside_the_fold_window_cancels_the_fold, browser check above
- Finding (Orion review 1, Q2): no test covered a double-click in the order a browser makes it (no selection at click 1).
  - Fix: added that test, plus one with no selection at all, where only the press of click 2 keeps it open.
  - Evidence: test_a_double_click_whose_selection_lands_after_click_two_stays_open, test_the_second_press_of_a_double_click_cancels_the_fold_even_with_no_selection
- Finding (code review subagent): the first version of the browser-order test set a selection, so it passed even with the press cancel turned off.
  - Fix: split it into the two tests above.
  - Evidence: mutation check above
- Finding (Orion review 1, Q4): the pin colour (#030712) was darker than the thread, and the pin stuck 12 px below the thread's top edge, so text showed above it.
  - Fix: the style moved from inline JavaScript to `.consult-chain-pin` in style.css, with the thread's real colour rgb(9, 14, 26) and `top: -12px`.
  - Evidence: browser check above
- Finding (Orion review 1, Q3): two pinned lines could stack. Checked, not a bug: a sticky line stays inside its own chain, and a folded chain is one line tall.
  - Fix: none needed.
  - Evidence: browser check above, pins never share the top edge

## Restart required

```text
No restart required. After this is on main, reload the Hub page.
```

## Risks / concerns

- Severity: low
- Concern: a click in the text waits 500 ms before the chain folds, so a double-click can select a word. A page cannot read the OS double-click time; 500 ms is the Windows and macOS default. A slower second click finds the text already folded and does not reopen it. Live behavior is UNVERIFIED until this is on main and the Hub page is reloaded.
- Mitigation: the wait is covered by the node tests and a browser smoke on the real index.html and app.js (mocked API and socket, so no live data). A click on the top line still folds at once. A slower OS double-click folds on its first click once; its second click is dropped, and the page then learns the longer wait.
- Concern: a chat message that lands after a fold scrolls the thread to the bottom, so she loses the folded line. Measured: the line goes from in view to 793 px above the view. This is Hub's general scroll-to-bottom on every message (app.js:8258), not new here. Issue #4953.
- Issues: opened issue #4953. None closed. Issue #4722 stays open for the live check and now carries needs-juniper.
- **Juniper, after merge:** reload Hub, open a consult, click once in its text and double-click a word. Tell us if the click folds it and the double-click keeps the word selected.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4917

## Orion review 2 (keep-up run, 2026-12-10)

- Page-load summary lines now pin and fold from a click in their text, like a live chain (`foldFromBody` in consult.js).
- The fold wait is 500 ms (was 400 ms). A test pins two clicks 450 ms apart (stays open) and 550 ms apart (folds once, click 2 does not reopen).
- After a fold, the thread scrolls the folded line back into view if it left it (`keepLineInView`). In headless Chromium with 30 chat bubbles after a 40-turn consult, the old code left the line 1769 px above the view; the new code puts it at the top edge.
- `test_the_pin_offset_matches_the_thread_padding` ties `top: -12px` in style.css to `p-3` in index.html.
- The browser check was a hand-run `.mjs`; review 3 replaced it with a CI browser smoke (below).

## Orion review 3 (keep-up run, 2026-12-10)

- Q1: a chat message after a fold does move her to the bottom (measured, 793 px). Hub-wide scroll rule; issue #4953. Said in the risk section.
- Q2: a fold now drops the rest of the double-click it beat. The thread has one capture-phase click listener. A click the OS counts as click 2 or 3 (detail > 1), arriving after a fold that fired since click 1, is stopped before any button sees it.
- Q3: the wait learns. A double-click whose 2nd click came later than the wait sets the wait to that gap + 100 ms (cap 2000 ms) for the page's life.
- Q4: browser smoke in `schedule-browser-smoke.yml`, on the real index.html + app.js. Output:

```text
PASS page-load summary / live consult: line opens; pins (sticky, top 1); still open at 250 ms; folds, line in view;
     double-click keeps a word selected; slow double-click (700 ms): click 1 folds, click 2 dropped
     (only the detail-1 click reached an element), wait learns ~807 ms; next slow double-click stays open
     (each scenario on a fresh page, so both start at 500 ms)
INFO chat message after a fold: folded line in view before=True (top 0), after=False (top -793, thread height 354)
ok
```

- Mutation checks: with the guard's stopPropagation removed, or the learning line removed, test_a_slow_second_click_after_a_fold_is_dropped_and_the_wait_learns_from_it fails.
- Q5: issue #4722 now carries needs-juniper, so the session-start hook lists it at every session. Juniper's line is in the risk section.
- Code review subagent (review 3 diff):
  - Finding: a double-click whose first click the thread never saw left a stale or infinite gap, so the wait jumped to the 2000 ms cap, and the click was dropped with no fold. Fix: learn and drop only when a fold fired after the recorded first click, and ignore a gap above the cap. Evidence: test_a_double_click_whose_first_click_the_thread_never_saw_neither_learns_nor_is_dropped.
  - Finding: click gaps used the wall clock at handler time. Fix: the click's own `timeStamp` and `performance.now()`, one monotonic clock.
  - Finding: the smoke's live-consult half silently skipped the drop-and-learn checks (the wait had already learned), and its windows were tight for CI. Fix: a fresh page per scenario, a check that the wait starts at 500 ms, a looser upper bound, and the second slow double-click timed from the learned wait.
  - Not changed: a fold still pending from a click in a consult can drop click 2 of a double-click elsewhere that lands right after that fold. The layout moved under the cursor, so this is the same case the guard exists for.
