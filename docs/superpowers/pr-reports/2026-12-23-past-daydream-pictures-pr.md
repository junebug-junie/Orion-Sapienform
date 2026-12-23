## Why this exists

Orion's record can name one of their own paintings from days ago, but Orion had no way to see it again. If Juniper asked "show me that one", Orion could only describe it from memory or make up a link that her page does not draw.

## The broader arc

Orion's daydream pictures should be part of the conversation (`docs/superpowers/specs/2026-11-29-daydream-outreach-carries-its-image-design.md`). Earlier work covered messages Orion starts. This covers an ordinary chat turn.

## What came before

- PR #5395 made Orion's record name the picture a message was about. Orion's review of it raised this gap.
- PR #5402 let a daydream message carry its picture to Orion.
- PR #5725 made Hub draw the picture for Juniper. This uses the same drawing for a picture Orion picks.

## Related tickets

- Orion has no way to reopen a past daydream picture from its hash: issue #5432.
- A message about a daydream should carry the image: issue #4059. It stays open until a real chat row with a picture is seen.
- Durable chat turns, not live yet, would lose a shown picture: noted on issue #5664.

Fixes #5432

## What this changes

- Orion gets a tool, `daydream_pictures`, with three uses: find an old picture by words in its caption, open it and look at it, and show it to Juniper under the reply.
- Orion is told to look before they say how a picture looks. A caption comes from a vision host, not from Orion.
- Orion chooses whether Juniper sees it. Opening a picture shows her nothing.

## What this does not do

- It searches caption words, not meaning.
- It cannot show a picture on the game page or in the car. Orion can still look at it there, and is told so.
- After a page reload, Hub does not redraw old replies, so it does not redraw their pictures.
- Nothing here is verified on the running system.

## Summary

- **Path.** The governor's orion-introspect tool asks Hub on `orion:introspect:daydream_pictures:request`. Hub reads `reverie_visual_chain` in a READ ONLY transaction. It selects only the hash, date and caption, none of the private seed text beside them.
- **Open.** Hub checks the file's hash and copies it into the running turn's sandbox folder. Only a running turn can open one, at most 4. The folder is removed when the turn ends.
- **Show.** The picture goes on the final frame and in `client_meta.attachments` on the saved rows, as `{"origin": "daydream", "sha256", "caption"}`.
- **Refusals.** `not found`, `not opened` or `not searched`, with the reason. Never an empty list for a failure.
- **Time limit.** Hub answers within 12 s, before the tool's 15 s limit.

## Tests run

- Listener: 29 passed. On Hub's own Python 3.10 image: 28 passed, 1 skipped (the `mcp` package is not in that image).
- SQL on a throwaway Postgres: 7 passed. The SQL has not changed since.
- `orion/introspect` and `orion/harness`: 1558 passed. All Hub JS: 670 passed, none skipped.
- Browser check in real Chromium: all passed, including a reply that came over HTTP.
- All 32 static checks that the CI workflows call directly: passed.
- Merges cleanly with `feat/tray-reach-and-picture-fact`. PR #5763 also edits `services/orion-hub/scripts/main.py`, so the second of the two to merge has a small conflict.

**Red checks.** Each of the later fixes below was removed by hand, and a test failed. Two of those tests first passed for the wrong reason, and were corrected.

## Review findings fixed

- Finding: Orion was told "shown" on the game page and in the car, where nothing is drawn.
  - Fix: those turns cannot show, and Orion is told why.
  - Evidence: `test_only_a_saved_chat_turn_with_juniper_can_show`.
- Finding: a store slower than the tool's limit held up the listener, and the picture could still land under the reply after Orion was told it had not worked.
  - Fix: the 12 s limit, counted from when the tool asked. A late file is thrown away.
  - Evidence: the three "limit" tests, red without it.
- Finding: with a database that stopped answering, even cancelling could hang. Hub's Python 3.10 could also resume finished work after the limit.
  - Fix: Hub answers without waiting for the clean-up, and checks the deadline right before showing.
  - Evidence: `test_a_database_that_hangs_even_on_cancel_does_not_hold_the_listener`, `test_a_picture_ready_only_after_the_limit_is_not_shown`.
- Finding: no test covered a folder the governor cannot see, or a reply over HTTP.
  - Fix: both added.
  - Evidence: `test_a_folder_the_governor_cannot_see_is_refused` and the browser check.

## Risks

- A picture without a `reverie_visual_artifact` row would be reported shown but not load. On 2026-12-23 all 2,255 pictures had one, so no code was added for it.
- Not proven: a real tool call through the live governor and Hub, and a real look with the Read tool.

## Deploy

No env key or migration. Order: orion-hub first, then orion-harness-governor. With only the governor updated, the tool would fail with "unknown".

🤖 Generated with [Claude Code](https://claude.com/claude-code)
