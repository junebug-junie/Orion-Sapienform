# PR report: fold a consult the moment the text is clicked

## Why this exists

A tap on the open consult text does not fold it. The page waits, then throws the click away if the browser has selected the words under the pointer, so the text stays open. She still has to scroll back to the thin line at the top.

## The broader arc

This sits in the consult lane from `docs/superpowers/specs/2026-11-11-consult-claude-before-juniper-design.md`. Orion takes a plumbing question to Claude, and their turns show in Hub chat, before one brief reaches her. The arc is that conversation. This change is only how a long one folds so the thread stays readable.

## What came before

PR #4691 folded each live consult into one line and opened or closed it from that line. Orion's review on that pull request kept clicks in the text from folding. PR #4917 added a click in the text, but it waited half a second and then cancelled itself when the browser had selected those words. That is the page she is using, and the tap still does nothing.

## Related tickets

Issue #4722 asks someone to watch one real consult fold in her browser after PR #4691. This does not close it. Nobody has watched a fold there yet. Step 3 on that issue, a double-click selects a word and does not fold, is no longer the rule: the first click folds.

## What this changes

In Hub chat, a tap on the open consult text folds the whole consult at once. A drag across the words still leaves it open, so the text can be copied. The top line still folds at once and stays pinned while she reads.

## What this does not do

It does not change a brief that is waiting for Yes or No. A double-click no longer selects a word, because the first click has already folded the text. It is not on the running Hub until this is on main and the page is reloaded.

## Summary

- A stationary click in the open consult text folds the chain immediately.
- The page no longer waits, and it no longer treats a selected word as a reason to ignore the tap.
- A pointer move of more than 4 pixels is a drag and does not fold.
- The second press of a double-click is dropped, including when the fold and the first click share one clock tick, so it cannot press whatever slid under the cursor.
- A drag on a page-load summary line does not open or fold that line.

## Outcome moved

Closing a long consult happens where she is reading. Copying still works by dragging across the words.

## Current architecture

Live consult turns already fold into one chain. PR #4917 made a click in the open text schedule a fold after a wait, then cancelled that fold when `getSelection()` was not collapsed. A normal click often leaves a selection, so the fold never ran. The top line still folded at once.

## Architecture touched

Hub's consult renderer only. No bus channel, schema, or service API.

## Files changed

- `services/orion-hub/static/js/consult.js`: fold on a stationary click; ignore a drag; drop a same-tick second press; a summary line uses the same drag check.
- `services/orion-hub/tests/test_consult_js.py`: the click contract matches that rule, including the clock-tick tie, the 4 pixel edge, and a drag on a summary line.
- `services/orion-hub/README.md`: one sentence, the text folds at once and a drag does not.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a click in open consult text folds immediately. A drag does not.
- Compatibility notes: consult frames are unchanged. Consult rows still have no turn id and no message body marker, so they stay out of Orion's chat context.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-hub/tests/test_consult_js.py -q
42 passed in 11.93s
```

## Evals run

```text
CI job hub-schedule-browser-smoke, workflow .github/workflows/schedule-browser-smoke.yml.
Green at f3203d00a6. That job installs Playwright and fails if the test is skipped.
This push adds a selection check to that same job. A local run of the eval selected "mary turn 6" and "turn 4 sente" and stayed open.
```

## Docker/build/smoke checks

```text
No image change. Hub serves this file from the checkout. Not verified on the running page.
```

## Review findings fixed

- Finding: a fold and its click can share one clock tick, so the guard (it required a later fold) let the second press through onto whatever had moved.
  - Fix: the fold time is never earlier than that click, and the guard drops the next press when the fold is at that tick or later.
  - Evidence: `test_a_second_click_is_dropped_when_the_fold_shares_the_first_clicks_clock_tick` passed.
- Finding: a drag on a page-load summary's top line still opened it. That line has its own click handler, and the text's drag check ran too late to undo the toggle.
  - Fix: the line uses the same pointer-moved check before it opens or folds.
  - Evidence: `test_a_drag_on_a_summary_line_does_not_open_it` passed.
- Finding: nothing pinned the 4 pixel edge.
  - Fix: a 4 pixel shift still folds, and 5 does not.
  - Evidence: `test_a_four_pixel_shift_still_folds_and_five_does_not` passed.
- Finding: Orion round 1. The browser eval still required the old wait, and the learned wait had no consumer. A keyboard click could be dropped as a drag. A late fold handler could stamp the fold in the future.
  - Fix: the eval matches an immediate fold. The learned wait and `cancelFold` are gone. The fold is stamped with the click's own time. The pointer is cleared when the click is handled.
  - Evidence: 42 node tests passed. The browser eval exited 0 on both scenarios.
- Finding: Orion round 3. Each consult added its own mouseup listener and never removed it, and the node fake document had no listener list, so only one test ran that path. A 4px tap box is the Windows default and has not been measured on her trackpad.
  - Fix: one page-level mouseup listener, dropped when the consult node is gone. The fake document records document listeners, so every node test runs that path. The browser eval presses Enter on the summary line after a drag is released outside it.
  - Evidence: 45 node tests passed, including `test_every_consult_on_the_page_shares_one_mouseup_listener` and `test_a_removed_consult_is_dropped_from_the_shared_mouseup_guard`. The browser eval exited 0, including Enter after a drag released outside the summary line.

## Restart required

```text
No container restart. The running Hub reads /mnt/scripts/Orion-Sapienform/services/orion-hub/static, and nothing in this pull request moves that checkout.

The page is http://127.0.0.1:8080/ . Docker shows no published port because the container uses the host network. The process listens on the host at that address.

Before the pull (measured 2026-12-12, still the old file):
  curl -sS http://127.0.0.1:8080/ | grep -o 'consult.js?v=[^" ]*'
    -> consult.js?v=0.4.0-1797007959
  curl -sS http://127.0.0.1:8080/static/js/consult.js | grep -c pointerMoved
    -> 0

After the pull, run the same two commands again:

After merge:
1. git -C /mnt/scripts/Orion-Sapienform pull --ff-only
2. Reload http://127.0.0.1:8080/
3. The first curl's ?v= token changes. The second curl's count goes from 0 to more than 0.
```

## Risks / concerns

- Severity: low
- Concern: a double-click no longer selects a word inside an open consult, because the first click folds it. Copy is a drag. Live behavior is UNVERIFIED until this is on main and the page is reloaded. Issue #4722 stays open.
- Concern: 4 pixels is the Windows default drag box. Her trackpad was never measured. A tap that drifts past 4 pixels on either axis does not fold, which is the old complaint at a lower rate. The watch on issue #4722 can paste the snippet below into the browser console, tap the open consult text ten times, and read max |dx| and max |dy|. Those are the same distances the fold uses. If either max is over 4, a follow-up raises the constant. No flag, and no new telemetry channel.

```javascript
(() => {
  let down = null, maxDx = 0, maxDy = 0, n = 0;
  const onDown = (e) => { down = {x: e.clientX, y: e.clientY}; };
  const onUp = (e) => {
    if (!down) return;
    const dx = Math.abs(e.clientX - down.x), dy = Math.abs(e.clientY - down.y);
    maxDx = Math.max(maxDx, dx); maxDy = Math.max(maxDy, dy); n += 1;
    console.log("tap", n, "dx", dx, "dy", dy);
    down = null;
  };
  document.addEventListener("pointerdown", onDown, true);
  document.addEventListener("pointerup", onUp, true);
  setTimeout(() => {
    document.removeEventListener("pointerdown", onDown, true);
    document.removeEventListener("pointerup", onUp, true);
    console.log("max |dx|", maxDx, "max |dy|", maxDy, "taps", n);
  }, 20000);
})();
```
- Mitigation: the node tests cover a stationary click, a drag, the 4 pixel edge, a second press that shares the fold's clock tick, and one shared mouseup listener. The browser eval selects words on a drag and folds on Enter after a drag released outside the summary.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5036
