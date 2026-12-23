## Why this exists

The browser test that guards "chat holds your place" ran in CI in Chromium only. A scroll bug that shows only in Firefox or in Safari's engine would have reached Juniper before any test saw it.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the issue list for chat scroll work: this is upkeep on Hub chat, the same as PR #5693 and PR #5734.

## What came before

- PR #5693 made Hub chat stay where Juniper is reading when new rows land, and added this browser check.
- PR #5734 made the check fail on the bugs it was written for. In its third review Orion asked for Firefox and WebKit in CI; this does that.

## Related tickets

- The chat scroll check ran in one browser only, and its trap could not see a cursor jump in WebKit: issue #5773. This closes it.
- Hub chat jumped to the bottom on every new message: issue #4953, closed by PR #5693. This guards that fix.

Fixes #5773

## What this changes

Nothing Juniper or Orion can see in Hub. It only affects coding tools: each pull request now also runs the chat scroll check in Firefox and WebKit, and fails if chat moves her there.

## What this does not do

It changes no page code and needs no deploy. WebKit here is Playwright's Linux build, not Safari itself, so Safari is still not tested. The trap still cannot see these: in WebKit, a `focus()` with an allowed scroll in the same moment, before WebKit has moved, or one that moves chat later than two frames; a scroll setter borrowed from another frame; `reportValidity()`; a second click on a link to the same row; a page that loads with a row's hash.

## Summary

- `CHAT_SCROLL_BROWSER` picks chromium (default), firefox or webkit at the command line. Any other name stops the check with an error. The pytest wrapper always runs Chromium.
- A new CI job, `chat-scroll-other-browsers`, runs the check in Firefox and in WebKit.
- The trap now sees a `focus()` jump in WebKit, which scrolls a moment after `focus()` returns.
- Fixed waits in the check also wait until the browser has drawn two frames. One wait inside a double-click stays as it was.
- The check has a real scrollbar with a width in all three browsers. Firefox needs a window for that, so CI runs it under `xvfb-run`.
- Two more self-test jumps guard the code that sees a late `focus()`. Each report must name the file that scrolled.
- Firefox with no screen fails the check instead of skipping the scrollbar part. The page with real scrollbars must be 1440 x 1000.
- Playwright is pinned to 1.66.0 in both jobs. The check prints the browser and its version.
- No list of known failures is needed: there are none.

## Outcome moved

A `focus()` on a chat row in WebKit was invisible to the trap. It is now caught and named with its file and line. The number of browsers that guard chat's place in CI goes from one to three.

## Current architecture

`services/orion-hub/evals/consult_fold_browser.py` loads the real Hub page in a headless browser with a mocked API and socket. An init script (the trap) logs any scroll of the chat thread that does not come from `chat-scroll.js`, a fold's line or Reply.

## Architecture touched

One test file and one CI workflow. No service code or contract.

## Files changed

- `services/orion-hub/evals/consult_fold_browser.py`: the browser switch, the late `focus()` check, waits that follow drawn frames.
- `.github/workflows/schedule-browser-smoke.yml`: the new job.
- `docs/superpowers/pr-reports/2026-12-23-chat-scroll-other-browsers-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: none

## Env/config changes

None for any service. `CHAT_SCROLL_BROWSER` is read by the check only, so no `.env_example` changed.

## Tests run

```text
pytest tests/test_consult_js.py tests/test_session_threads_js.py tests/test_agent_claude_trace_js.py
       tests/test_hub_ui_layout_pass.py tests/test_draft_first_display.py tests/test_paint_notice.py
146 passed
node --test static/js/chat-scroll.test.js
15 passed
(run before the last edits to the check; none of these files uses it)
```

## Evals run

```text
python services/orion-hub/evals/consult_fold_browser.py   (mocked API and socket, nothing live)
On the final code (e4dfec0eca), GitHub runner, run 51455387025 (throwaway commit 8a3e140893: only the workflow differs):
                                    Chromium      Firefox       WebKit
clean, 112 of 112 checks            10 of 10      10 of 10      10 of 10
row.focus() after a harness step    5 of 5 fail   5 of 5 fail   5 of 5 fail, each names agent-claude-trace.js
WebKit is Playwright's Linux build, not Safari itself.
Before Orion's second review, with 111 checks: 30 of 30 clean on GitHub (run 51407485383, code 85ec6e4430), and
10 of 10 on athena at a load of 200 to 306.
The page with real scrollbars is the only one Firefox opens in a window, on a virtual screen. It measured 1440 x 1000.
All widths here come from these test browsers, not from Juniper's.
WebKit is Playwright's Linux build, not Safari itself.

Planted faults:
the resize pin removed from chat-scroll.js, on GitHub       all three jobs red, the same 4 checks in each
row.focus() after a harness step, WebKit, athena            3 of 3 runs failed and named agent-claude-trace.js
two focus() calls a frame apart, WebKit                     failed, names both (run before Orion's review)
the trap's look before the next scroll removed, WebKit      2 failed: "a focus, then a scroll back: 1 of 2"
the trap reports without a file name, WebKit                3 failed: each page's self-test
Firefox with no screen                                      1 failed: the scrollbar check
no frame is ever drawn, WebKit                              stops: "the browser draws a frame within 20 s"
the trap's hidden-chat guard removed, WebKit                3 failed: "a focus, then chat is hidden: 2 of 1"

Before the waits followed drawn frames, at a load of about 200: two clean WebKit runs each failed 1 of 111,
and the trap missed the planted focus() in 2 of 3 runs.

Time on GitHub: the check takes about 2 minutes, a job about 3. Of 6 WebKit jobs, 2 spent 8 and 14 minutes
downloading system packages from Ubuntu's mirror.
```

## Docker/build/smoke checks

```text
None. No service code changed.
```

## Review findings fixed

- Finding (first review): a late WebKit jump with no page file on the stack was dropped without a word.
  - Fix: it is reported as "called by the browser".
  - Evidence: 111 of 111 after the change; this case was not planted on its own.
- Finding (first review): the late check could blame a focus when another tab hides chat.
  - Fix: a hidden chat is skipped.
  - Evidence: the tab checks pass in all three browsers.
- Finding (first review): in Firefox and WebKit the output claimed a scrollbar with a width.
  - Fix: the labels depend on the browser.
  - Evidence: the diff.
- Finding (rerun of the planted fault): on an overloaded machine the trap missed the jump, and a clean run failed.
  - Fix: waits follow drawn frames; the trap checks a waiting `focus()` before the next scroll.
  - Evidence: the runs above, at the same load.
- Finding (Orion's review): the tab-switch risk could be planted.
  - Fix: planted; it is real in all three browsers. Filed as issue #5832, not fixed here.
  - Evidence: 5 of 5 in each browser, the whole new message below the view until the next one.
- Finding (Orion's review): two branches of the late `focus()` code had no guard in CI; the scrollbar check ran in Chromium only; `bottom_gap()` could hide a slow return to the bottom; the env key could change the pytest run; Playwright was not pinned; the job was never seen red.
  - Fix: all six.
  - Evidence: the runs above.
- Finding (Orion's third review): a frame that never comes would hang the job; the repeat runs were not on the final code.
  - Fix: the check stops after 20 s without a frame; the check step may take 10 minutes and the job 30; the runs were repeated.
  - Evidence: the runs above.
- Finding (Orion's second review): Firefox could lose its scrollbar and stay green; nothing showed the window's real size; nothing in CI checked that a report names its file.
  - Fix: all three.
  - Evidence: the runs above.
- Finding (review of those fixes): the Chromium job was still not pinned; the docstring did not mention `xvfb-run`.
  - Fix: both.
  - Evidence: the diff.
- Finding (CI, "Static repo gates"): the new job did not save the pip cache.
  - Fix: the save step is added.
  - Evidence: `tests/test_ci_pip_cache_composite.py`, 7 passed.
- Finding (second review): a second `focus()` could hide the first one's jump or report it twice.
  - Fix: an earlier `focus()` is settled before the next one runs.
  - Evidence: the two-focus fault above.
- Finding (second review): a frame wait between the two clicks of a double-click could pass the page's 1 s limit.
  - Fix: that wait is a plain 40 ms again.
  - Evidence: the double-click checks pass in all three browsers.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: if she switches Hub tabs and back before the browser has drawn once, a message that landed meanwhile sits below the view until the next one. It needs a stalled page. Forced in all three browsers; not seen on the live Hub.
- Mitigation: issue #5832.
- Severity: low
- Concern: two more browser jobs, about 3 minutes each and beside the others, on every pull request and push to main. A slow Ubuntu mirror can stretch the WebKit one to about 17.
- Mitigation: none here.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5827
