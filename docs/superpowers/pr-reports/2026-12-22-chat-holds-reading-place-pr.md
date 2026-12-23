## Why this exists

Hub chat jumped to the bottom every time anything landed in it, even when Juniper had scrolled up to read. She lost her place on every new message.

## The broader arc

No epic covers this. It is upkeep on Hub chat, next to two designs whose rows land there: consults (`docs/superpowers/specs/2026-11-11-consult-claude-before-juniper-design.md`), where Orion takes a question to Claude before Juniper, and session threads (`docs/superpowers/specs/2026-11-15-session-threads-design.md`), where coding sessions send Orion their work to review.

## What came before

- PR #4917 let a click in a consult's text fold it and kept the folded line in view. That held only until the next message, which is how this problem was measured.
- PR #5665 gave session threads and briefs the same fold. The same jump then moved those lines too.

## Related tickets

- Hub chat jumps to the bottom on every new message, even when she has scrolled up to read: issue #4953. This closes it.
- Nobody has yet watched a consult fold in Juniper's own browser: issue #4722. This does not close that.

Fixes #4953

## What this changes

If Juniper is at the bottom of Hub chat, it follows new messages as before. If she has scrolled up, nothing that lands moves the text she is reading. Her own message always takes her to the bottom.

A consult, summary or session thread she has on screen while scrolled up stays where it is, instead of moving to the end when it gets a new turn.

## What this does not do

It does not tell her that something new landed below while she reads. That is the other half of issue #4953, now issue #5701, and Juniper has not decided on it. This was tested in Chromium, Firefox and WebKit (the engine under Safari, in its Linux test build), not in her own browser and not in Safari itself. It is not on the running Hub.

## Summary

- New `chat-scroll.js`: chat follows only if the thread was within 40 px of its bottom before the new row landed.
- All four scripts that write to the chat thread use it: `app.js`, `consult.js`, `session-threads.js` and `agent-claude-trace.js`. A test refuses any other scroll of the chat thread in the page files that name it.
- If `chat-scroll.js` does not load, chat cannot show messages, and a typed message to Orion is not sent. A line above the chat now says to reload first.
- News that lands while another Hub tab hides chat, pictures that load late, a taller composer and a narrower window all keep the bottom in view, only if she was there.
- Text she opens at the bottom counts as reading, so nothing carries her past it.
- A review she asked for in chat is followed when its turns load.
- If she is reading a page-load summary when that consult goes live, the summary stays and the live row lands at the end. The next live turn removes the summary once she has left it.

## Outcome moved

A message landing after a fold used to push the folded line 792 px out of view (measured in issue #4953). It now moves 0 px.

## Current architecture

Each script set the thread's scroll to its end after adding a row, with no check of where she was. The live harness steps did this on every step, which the ticket had not listed.

## Architecture touched

Hub's chat page scripts only. `index.html` loads `chat-scroll.js` before the four scripts that use it, and a test checks that order.

## Files changed

- `services/orion-hub/static/js/chat-scroll.js`: the rule.
- `services/orion-hub/static/js/chat-scroll.test.js`: its unit tests.
- `services/orion-hub/static/js/app.js`: messages, draft previews, the reply that replaces a draft, and the notice when `chat-scroll.js` did not load.
- `services/orion-hub/static/js/consult.js`: consult turns, briefs, summaries.
- `services/orion-hub/static/js/session-threads.js`: session threads and reviews she asked for.
- `services/orion-hub/static/js/agent-claude-trace.js`: live harness steps. It also kept every step's full text until a reload and never read it back; the step count now comes from the rows on the card.
- `services/orion-hub/templates/index.html`: loads the new script.
- `services/orion-hub/tests/test_consult_js.py`, `test_session_threads_js.py`: load the new script; check the order and the ban on direct jumps.
- `services/orion-hub/evals/consult_fold_browser.py`: the real-browser checks.
- `services/orion-hub/README.md`: the rule in words.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: page scrolling only.
- Compatibility notes: none.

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
python services/orion-hub/evals/consult_fold_browser.py   (headless Chromium, mocked API and socket)
What merged, run again on 2026-12-23 at main commit c68a81c63, which holds this check as merged:
ok: all 103 checks passed (Chromium 161, the version CI installs)
Firefox 162, same checks, launched from a scratch wrapper: 102 passed, 1 failed.
WebKit 27.2 (Playwright 1.66 image, Linux build, not Safari itself): 102 passed, 1 failed.
The trap as merged has no self-test. PR #5734 adds one, and it shows the trap cannot see focus() in WebKit.
The failed one is the same in both. It needs a scrollbar that takes width; theirs does not, so the case
never arose. She stayed at the top there too.

The same check with one rule broken on purpose, in a scratch copy each time. These ran on the final
chat code, before the last 13 checks were added:
always follow (the old rule)                         17 failed
never follow                                         14 failed
summary removed while she reads it                    2 failed
no re-measure after opened turns load                 2 failed
no re-measure after a late backfill                   1 failed
no re-pin when the thread changes size                4 failed
asked-for review not followed                         1 failed
any click counts as leaving the bottom                1 failed
the second commit's chat-scroll.js                    3 failed
the third commit's chat-scroll.js                     3 failed
page-load threads not followed                        0 failed: the next row to land brings her to the end
                                                     (PR #5734 makes the list land last: 1 failed)
```

## Docker/build/smoke checks

None run. No image, compose or dependency change.

## Review findings fixed

- Finding: an open page-load summary was removed while she read it, when a live turn or brief for that consult arrived.
  - Fix: it stays while it is on her screen.
  - Evidence: two new browser checks; the text moves 0 px.
- Finding: after she opened a thread at the bottom, a late picture or a switch between Hub tabs carried her to the end.
  - Fix: her place is measured again after each click and after opened turns load.
  - Evidence: two new browser checks; the thread stays at 3209 px.
- Finding: a narrower window left the bottom, and chat stopped following.
  - Fix: a size change keeps the bottom in view if she was there.
  - Evidence: new browser check, gap 0 px after the resize and after the next message.
- Finding: a review she asked for opened by itself and its turns loaded late, which stopped chat following.
  - Fix: the thread follows those turns.
  - Evidence: new browser check, gap 0 px.
- Finding (second pass, caused by the fixes above): opening a consult in a short chat brought in a scrollbar, and the resize threw her to its end.
  - Fix: a resize during her own click does not move her.
  - Evidence: new browser check with real scrollbars, top 0 px. The code before this fix fails it.
- Finding (second pass, caused by the fixes above): a message or a click while a picture was still downloading stopped chat following.
  - Fix: only a scroll up, or text she opens, counts as leaving the bottom.
  - Evidence: two new browser checks with a slow picture, gap 0 px. The code before this fix fails both.
- Finding (third pass, caused by the second pass's fixes): opening and folding a consult at the bottom stopped chat following.
  - Fix: every click, scroll, loaded picture and new row now takes the same reading of where she is.
  - Evidence: two new browser checks, gap 0 px. The third commit fails both (370 and 435 px).
- Finding (third pass, same cause): a live step handled in the same moment as her click threw her to the end of what she opened.
  - Fix: the same reading.
  - Evidence: new browser check, she stays at 3209 px. The third commit moves her to 7485 px.
- Finding (third pass): a consult opened before its earlier turns had loaded threw her to its end at the next message.
  - Fix: her place is measured again when those turns arrive.
  - Evidence: new browser check, top 0 px. Without the fix, 4350 px.
- Finding (CI): newer Chromium refused to load the test's slow picture from 127.0.0.1, so the browser check timed out.
  - Fix: the check allows it. Product code was not the cause.
  - Evidence: reproduced on Playwright 1.66.1; the check passes there now.
- Finding (Orion's review): the ban on direct jumps read four files by name.
  - Fix: it reads every page script and template.
  - Evidence: a jump added to draft-revision.js in a scratch copy fails the test.
- Finding (Orion's second review): the ban on direct jumps missed `scrollIntoView`, `+=` and a height kept in a variable.
  - Fix: in the five page files that name the chat thread, the test allows only four scroll lines, each after Juniper's own click. A new file that names the thread fails it.
  - Evidence: in a scratch copy, each of the three forms fails the test, and so does a fifth writer. Two gaps in this test: a file that is handed the thread without naming it, and rare spellings such as `c["scrollTop"]`. The next review's browser trap covers both.
- Finding (Orion's second review): what happens when `chat-scroll.js` is missing. Her message was not sent, stayed in the box, and nothing said why.
  - Fix: a line above the chat says to reload before sending anything. It stays when she presses Clear.
  - Evidence: new browser check with that file blocked.
- Finding (review of that fix): the first notice sat inside the chat, so Clear removed it. It also said nothing can be sent, but a message to Claude does go out unseen, and by the code so does voice.
  - Fix: moved it above the chat and changed the words. Those two paths are not blocked.
  - Evidence: the same browser check now presses Clear before it looks.
- Finding (Orion's third review): the harness card's step count could be higher than the rows on it.
  - Fix: the count is the rows on the card.
  - Evidence: with the thread missing for two steps, the card said "3 steps" over one row. It now says "1 step". A browser check runs exactly that; with the old count put back in a scratch copy it fails ("3 STEPS", row "#2").
  - Side effect: if she presses Clear in the middle of a turn, the new card starts again at #0 and counts only the steps after Clear.
- Finding (Orion's third review): the text test cannot see a file that is handed the thread, or a rare spelling.
  - Fix: the browser check now traps scrolls of the chat thread and fails on any that `chat-scroll.js`, a fold or Reply did not make. It sees only code the check runs, so the text test stays.
  - Evidence: `container["scrollTop"] = h` and `Object.assign` in `draft-revision.js`, in scratch copies: both fail, and the message names the file and line.
- Finding (code review of that trap): it missed `focus()` on a row, `scrollIntoViewIfNeeded()` and a hash that names a row. It let through any function whose name began with `replyToOrionMessage`. The page that loads without `chat-scroll.js` had no trap. The new step-count check also passed on the old code.
  - Fix: the trap covers those three, matches the two allowed functions by whole name and file, and is on all three pages. The step-count check now takes the thread off the page for two steps.
  - Evidence: `focus()`, `scrollIntoViewIfNeeded()` and the hash, planted in `agent-claude-trace.js` in a scratch copy, each fail with the file and line, or the hash, named. A function named `replyToOrionMessageSoon`, planted in `app.js`, fails too.
- Finding (second review of that trap): it counted any `focus()` in the chat as a jump. Pressing "No, because…" on a brief puts the cursor in a box and does not move chat, so a check that pressed it would have failed for no reason.
  - Fix: a `focus()` counts only when the chat moved across it. A new check presses that button.
  - Evidence: with the old rule put back in a scratch copy, the new check fails and names `consult.js:584`.
  - Not covered by the trap: a scroll setter borrowed from another frame, `reportValidity()`, a second click on a link to the same row, and a page that loads with a row's hash.
- Finding: page-load threads and the composer's height had no browser check.
  - Fix: one check each.
  - Evidence: the composer check fails with the rule removed. The page-load check did not at first, because a later row hid the fault (see the table above). PR #5734 makes the list land last, and it fails again.

## Restart required

```text
These files need no restart: the running Hub mounts static/ and templates/ from the primary checkout.
But they arrive with a pull there, and the pull rebuilds and restarts orion-hub by itself, because this PR touches
that service. That is a deploy and needs Juniper's yes. It cuts off any reply in flight. Then reload the page.
```

## Risks / concerns

- Severity: low in Chromium and Firefox; medium in Safari until it is seen there. WebKit 27.2's test build behaves like the other two, but it is not Safari. She has been asked which browser she uses.
- Concern: when a row above her is removed or moves, her text stays still only because the browser holds it (scroll anchoring). This was seen in Chromium 161, Firefox 162 and WebKit 27.2. Safari itself, on a Mac or a phone, was not tested, and older Safari versions do not do this.
- Mitigation: rows on her screen are never moved or removed. In a browser without anchoring, a row above her could still shift her text by its own height.
- Severity: low
- Concern: if she is reading a page-load summary when that consult's brief arrives, the summary stays beside the brief with its old status until she reloads.
- Mitigation: the brief itself is current.
- Severity: low
- Concern: a reply can land below while she reads, with nothing on screen to say so.
- Mitigation: none here. Issue #5701 asks for a small "new messages below" button.
- Severity: low
- Concern: if she drags a brief's "Why not?" box taller at the bottom of chat, that does not count as leaving the bottom, so new rows still move it.
- Mitigation: none. The third review found it and it is rare.

## PR link

PR #5693: https://github.com/junebug-junie/Orion-Sapienform/pull/5693
