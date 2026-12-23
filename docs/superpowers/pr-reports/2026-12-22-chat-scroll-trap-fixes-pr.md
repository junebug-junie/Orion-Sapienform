## Why this exists

The browser test that guards "chat holds your place" proved less than its report said. One check passed on the very bug it was written for, and the trap that watches for stray chat jumps missed three ways to make one.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the issue list for chat scroll work: this is upkeep on Hub chat, the same as PR #5693.

## What came before

- PR #5693 made Hub chat stay where Juniper is reading when new rows land, and added the browser checks this pull request repairs. It was merged at commit 11974e1548, 15 minutes before these test fixes were pushed, so they missed it.

## Related tickets

- The test fixes sat on a branch because PR #5693 merged before they were pushed: issue #5726. This closes it.
- Hub chat jumped to the bottom on every new message: issue #4953. PR #5693 closed it; this only repairs its tests.
- PR #5693 was proven on the running Hub on 2026-12-23: issue #5727, closed. The numbers are on issue #4953.
- Firefox and WebKit are not in CI, and the trap cannot see `focus()` in WebKit: issue #5773. This does not close that.

Fixes #5726

## What this changes

Nothing Juniper or Orion can see in Hub. It only affects coding tools: the browser check now fails when the harness card miscounts its steps, and when page code moves the chat by `focus()`, `scrollIntoViewIfNeeded()` or a hash that names a row. A text test also stops page code from using `reportValidity()` or changing the page's address to a row.

## What this does not do

It changes no page code and needs no deploy. The trap still cannot see a scroll setter borrowed from another frame, `reportValidity()`, a second click on a link to the same row, or a page that loads with a row's hash. Safari itself is still not tested.

## Summary

- The step-count check now takes the chat thread off the page for two harness steps and puts it back for one. The card must read "1 step" over row #0.
- The scroll trap also reports a `focus()` that moves the chat, `scrollIntoViewIfNeeded()`, and a hash change that names a chat row.
- The trap's allow-list matches `keepLineInView` only in `consult.js` and `replyToOrionMessage` only in `app.js`, by whole name.
- A second step-count check presses the real Clear button mid-turn. The next step must start a card that reads "1 step".
- The text test bans `reportValidity()` and address writes (`location.hash`, `location.href`, `assign`, `replace`) in every page file. The one allowed is `'chat'`, which names no row.
- Each page now proves its trap works. A page script makes one stray jump of each of ten kinds, and the trap must report each one once.
- The trap also reports a scroll that the browser calls itself, with no page file on the stack.
- The page-load check can fail on its own bug again: the thread list now lands last.
- The files that build chat rows may call `focus()` only on a brief's two answer boxes.
- The trap is on all three pages the check opens, including the one that loads without `chat-scroll.js`.
- A new check presses "No, because…" on a brief: the cursor goes to the reason box and chat stays put.
- The merged report for PR #5693 is corrected where it said more than the tests proved, and gains Firefox and WebKit results.

## Outcome moved

On main, the old (wrong) step count passes all 103 checks. Here it fails two. Four kinds of stray jump that main's trap lets through fail here with the file and line named.

## Current architecture

`services/orion-hub/evals/consult_fold_browser.py` loads the real Hub page in a headless browser with a mocked API and socket. An init script (the trap) wraps the scroll setter and scroll methods and logs any write to the chat thread that does not come from `chat-scroll.js`, a fold's line or Reply.

## Architecture touched

Two test files. No service code, contract or config.

## Files changed

- `services/orion-hub/evals/consult_fold_browser.py`: the trap, two step-count checks, the reason-box check.
- `services/orion-hub/tests/test_session_threads_js.py`: the ban on `reportValidity()` and address writes.
- `docs/superpowers/pr-reports/2026-12-22-chat-holds-reading-place-pr.md`: corrected claims and browser results for PR #5693.
- `docs/superpowers/pr-reports/2026-12-22-chat-scroll-trap-fixes-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: none

## Env/config changes

None. No `.env_example` changed.

## Tests run

```text
node --test static/js/chat-scroll.test.js   (services/orion-hub)
15 passed
pytest tests/test_consult_js.py tests/test_session_threads_js.py tests/test_agent_claude_trace_js.py
       tests/test_hub_ui_layout_pass.py tests/test_draft_first_display.py tests/test_paint_notice.py
146 passed
```

## Evals run

```text
python services/orion-hub/evals/consult_fold_browser.py   (mocked API and socket, nothing live)
Chromium 161: 111 passed, 0 failed
Firefox 162:  110 passed, 1 failed
WebKit 27.2 (Playwright 1.66 image, Linux build, not Safari itself): 107 passed, 4 failed
One failure is the same in both. It needs a scrollbar that takes width; theirs does not.
The other three in WebKit are the trap's self-test: WebKit scrolls after focus() returns, so the trap cannot
see a focus() jump there. CI runs Chromium only.
All three were run on the final code.
Main, for comparison (c68a81c63): Chromium 103 of 103, Firefox 102, WebKit 102, the scrollbar miss in both.
One earlier Firefox run stopped at a page-load timeout while three browsers ran at once. Alone it finished.

Faults planted in scratch copies, one per run (Chromium):
the old step count put back                      2 failed: "3 STEPS", row "#2" (thread gone; Clear pressed)
row.focus() after a harness step                 3 failed, names agent-claude-trace.js:202
row.scrollIntoViewIfNeeded()                     3 failed, names agent-claude-trace.js        (run again on the final trap)
location.hash = a row's id                       3 failed, names the hash               (run again on the final trap)
location.hash = '#50%'                           0 failed, no page error: the trap does not throw
replyToOrionMessage in a new retro-app.js        3 failed, names retro-app.js
replyToOrionMessageSoon in app.js scrolls chat   3 failed, names app.js
any focus() in chat counts (the first rule)      2 failed, names consult.js:584

The same, for the self-test and the page-load check:
the trap throws halfway                          4 failed, lists the nine kinds it missed
no trap on the third page                        1 failed, names that page
the no-page-file rule removed                    3 failed, "called by the browser"
setTimeout(row.scrollIntoView.bind(row))         3 failed
page-load threads not followed                   1 failed (0 before this)
row.focus() after a harness step                 3 failed, and the text test fails

Faults planted for the text test (pytest), one per run, in consult.js:
reasonBox.reportValidity() / location.hash = row.id / location.href = "#" + row.id    each fails it
```

## Docker/build/smoke checks

```text
None. No service code changed.
```

## Review findings fixed

- Finding (review of PR #5693's last commit): the step-count check passed on the old count.
  - Fix: the check removes the thread for two steps.
  - Evidence: the old count fails it.
- Finding (same review): the trap missed `focus()`, `scrollIntoViewIfNeeded()` and a hash; its allow-list matched by prefix; the third page had no trap.
  - Fix: all covered.
  - Evidence: the planted faults above.
- Finding (review of this branch): the trap counted any `focus()` in chat as a jump, so pressing "No, because…" on a brief would fail a future check for no reason.
  - Fix: a `focus()` counts only when the chat moved across it; SVG elements are covered too.
  - Evidence: new check; the first rule put back fails it.
- Finding (review of this branch): a hash such as `#50%` made the trap throw. The allow-list also let through `retro-app.js`.
  - Fix: the hash is read inside a try; the file names must follow a slash.
  - Evidence: both planted on the final trap (above).
- Finding (review of this branch): the report graded "a current Safari" low without testing Safari.
  - Fix: Safari is medium until it is seen there.
  - Evidence: the corrected report.
- Finding (Orion's review): nothing stopped new code from using `reportValidity()` or a row's hash; two faults were not run on the final trap; no check pressed Clear.
  - Fix: the text test bans both; the faults were run again; a Clear check is added.
  - Evidence: the planted faults above.
- Finding (review of those fixes): the ban missed `+=`, `["hash"]` and `?.assign`, and would have failed a harmless variable named `location`.
  - Fix: a tighter pattern.
  - Evidence: nine forms it must catch and six it must leave alone, all as expected.
- Finding (Orion's second round): nothing proved the trap was installed; it never saw a scroll with no page file on the stack; the page-load check could not fail on its own rule; `focus()` had no text rule.
  - Fix: all four, as listed in the summary.
  - Evidence: the planted faults above.
- Finding (Orion's third round): the reports gave main two counts; the self-test told its own jumps by name and left its box in the chat; the trap would throw where an engine has no SVG `focus()`.
  - Fix: main was run again in all three browsers; the self-test counts by kind and cleans up; the missing method is skipped.
  - Evidence: the runs above.
- Finding (review of the second-round fixes): the self-test had 20 ms of slack on one page and could fail on a slow machine.
  - Fix: it waits up to 2 s for each report.
  - Evidence: 111 of 111 after the change.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the trap sees only code the check runs, and four ways to scroll are outside it (listed above). In WebKit it also cannot see `focus()`.
- Mitigation: the text test from PR #5693 still bans direct scroll writes in the page files that name the thread, and now `reportValidity()` and address writes in every page file.
- Issues opened: issue #5726 (closed by this), issue #5727 (live proof for PR #5693, closed 2026-12-23), issue #5773 (Firefox and WebKit in CI).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5734
