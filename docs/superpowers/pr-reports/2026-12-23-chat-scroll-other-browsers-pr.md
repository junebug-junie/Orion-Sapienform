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

It changes no page code and needs no deploy. WebKit here is Playwright's Linux build, not Safari itself, so Safari is still not tested. The trap still cannot see these: in WebKit, a `focus()` with an allowed scroll in the same moment, before WebKit has moved; a scroll setter borrowed from another frame; `reportValidity()`; a second click on a link to the same row; a page that loads with a row's hash.

## Summary

- `CHAT_SCROLL_BROWSER` picks chromium (default), firefox or webkit. Any other name stops the check with an error.
- A new CI job, `chat-scroll-other-browsers`, runs the check in Firefox and in WebKit.
- The trap now sees a `focus()` jump in WebKit, which scrolls a moment after `focus()` returns.
- Fixed waits in the check also wait until the browser has drawn two frames. One wait inside a double-click stays as it was.
- The scrollbar-width condition applies in Chromium only. The other two draw scrollbars over the text, and the output says so.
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
Final code, athena at a load of 130 to 220 on 96 cores:
Chromium: 111 passed, 0 failed
Firefox:  111 passed, 0 failed
WebKit (Playwright 1.66 image, Linux build, not Safari itself): 111 passed, 0 failed

Faults planted in scratch copies, one per run:
row.focus() after a harness step, WebKit         3 failed, names agent-claude-trace.js (twice, just before the last review fixes)
two focus() calls a frame apart, WebKit          3 failed, names both (final code)
the resize pin removed from chat-scroll.js       4 failed in WebKit and 4 in Firefox (before the frame waits)
A failed check exits 1, which fails the CI job. No fault was pushed to GitHub to show that there.

Before the waits followed drawn frames, at the same load: clean WebKit runs failed 1 of 111 twice, and the trap
missed the planted focus() in 2 of 3 runs.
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
- Concern: if she switches Hub tabs and back before the browser has drawn once, a message that landed meanwhile can sit below the view until the next one. This comes from reading the code after a failed run on an overloaded machine; it was not reproduced by hand.
- Mitigation: none here. The next message brings chat to the bottom again.
- Severity: low
- Concern: two more browser jobs on every pull request.
- Mitigation: they run beside the others.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5827
