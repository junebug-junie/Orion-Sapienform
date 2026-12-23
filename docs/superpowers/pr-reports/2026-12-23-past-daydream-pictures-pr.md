## Why this exists

Orion's record can name one of their own paintings from days ago, but Orion had no way to see it again or show it to Juniper. Two gaps sat beside that. Orion's record did not say when a message showed her a picture. And the Hub tray shows only the newest 100 of Orion's open messages: on 2026-12-23, 436 of 442 were open, so 336 could not be read, answered or dismissed there.

## The broader arc

Orion's daydream pictures should be part of the conversation (`docs/superpowers/specs/2026-11-29-daydream-outreach-carries-its-image-design.md`). The tray part belongs to the durable tray, where a message stays open until Juniper dismisses it (`docs/superpowers/pr-reports/2026-10-29-outreach-durable-bell-pr.md`).

## What came before

- PR #5395 made Orion's record name the picture a message was about. Orion's review of it raised the first gap.
- PR #5402 let a daydream message carry its picture to Orion.
- PR #5725 made Hub draw that picture for Juniper. Orion's review of it raised the other two gaps.

## Related tickets

- Orion has no way to reopen a past daydream picture from its hash: issue #5432.
- Orion's record of a chat turn does not say that a message carried its picture to Juniper: issue #5736.
- The tray shows only the newest 100 open messages from Orion: issue #5737.
- A message about a daydream should carry the image: issue #4059. It stays open until a real chat row with a picture is seen.
- Durable chat turns, not live yet, would lose a shown picture: noted on issue #5664.

Fixes #5432
Fixes #5736
Fixes #5737

## What this changes

- Orion gets a tool, `daydream_pictures`: find an old picture by words in its caption, open it and look at it, and show it to Juniper under the reply. Orion chooses whether she sees it.
- Orion is told to look before they say how a picture looks. A caption comes from a vision host, not from Orion.
- Orion's "now" line says when a picture reached Juniper: `chat turn by orion_outreach, sent Juniper picture abababababab`, or for an ordinary reply `chat turn by juniper, Orion's reply showed Juniper picture abababababab`.
- The tray gets a "Show older messages from Orion" button that loads 100 more at a time. The badge says "Orion 100+" until all are loaded.

## What this does not do

- The search is by caption words, not meaning.
- A picture can be shown only from Hub's main chat page. On the game page, in the car, or for a script that posts to Hub, Orion can still look at it, and is told so.
- After a page reload, Hub does not redraw old replies, so it does not redraw their pictures.
- It does not close old messages. Whether they should close by a rule or one button is Juniper's call.
- The record says a picture was shown, not that Juniper looked at it. No picture recorded means "not recorded". Nothing needs filling in: Hub's page drew no daydream picture before PR #5725 went live (2026-12-23 03:19Z).
- A message dismissed on another device, older than the loaded pages and still in Hub's memory, shows as open after a reload until "Show older" reaches its date. This is rare.
- Nothing in this pull request is deployed or verified on the running system. PR #5725, which it builds on, is live.

## Summary

- **Picture tool.** The governor's orion-introspect tool asks Hub on `orion:introspect:daydream_pictures:request`. Hub reads only the hash, date and caption from `reverie_visual_chain`, in a READ ONLY transaction, and none of the private seed text beside them.
- **Open.** Hub checks the file's hash and copies it into the running turn's sandbox folder. Only a running turn can open one, at most 4. The folder is removed when the turn ends. A completed turn with a picture also removes folders older than 24 hours that unfinished turns left.
- **Show.** The picture goes on the final frame and in `client_meta.attachments` on the saved rows.
- **Refusals and time.** `not found`, `not opened` or `not searched`, with the reason, never an empty list for a failure. Hub answers within 12 s, before the tool's 15 s limit.
- **Record.** `chat_turn.payload.shown_to_juniper = [{"sha256"}]`: Orion's daydream pictures only, at most 4, never a caption, never Juniper's uploads.
- **Tray paging.** `before` (created_at) and `before_id` (message_id) go from Hub through orion-notify to orion-sql-writer. Both are optional. If a service does not know them yet, the tray stops and says older messages were not sent. It cannot loop.

## Tests run

On the combined branch, with main merged in:

- Picture listener, tray, attachment and outreach tests in Hub: 295 passed.
- `orion/introspect` and `orion/harness`: 1558 passed. `orion/temporal_self`: 526 passed. orion-notify: 73 passed.
- All Hub JS: 675 passed, none skipped.
- Browser check in real Chromium: all passed.
- All 32 static checks that the CI workflows call directly: passed.

Before the branches were combined:

- Picture listener on Hub's own Python 3.10 image: 28 passed, 1 skipped (the `mcp` package is not in that image).
- On throwaway Postgres databases: 7 picture search tests, the tray paging tests, and the orion-durable-runs reader tests passed. CI runs the picture search and tray paging tests and fails if they skip.

**Red checks.** Fixes were removed by hand to see a test fail. Two of the picture tool's tests first passed for the wrong reason, and were corrected.

After Orion's first review: staging tests 63 passed, picture listener 34 passed, `orion/temporal_self` and `orion/introspect` 819 passed, picture search on a throwaway Postgres 7 passed. The page list, the folder sweep and the caption order were each broken by hand, and a test failed each time.

## Review findings fixed

Separate reviewers read both halves.

- Finding: Orion was told "shown" on the game page and in the car, where nothing is drawn.
  - Fix: those turns cannot show, and Orion is told why.
  - Evidence: `test_only_a_saved_chat_turn_with_juniper_can_show`.
- Finding: a slow picture store held up the listener, and the picture could still appear after Orion was told it had not worked.
  - Fix: the 12 s limit, counted from when the tool asked. A late file is thrown away.
  - Evidence: `test_a_slow_store_is_given_up_before_the_tool_does_and_never_shows_later`.
- Finding: with a database that stopped answering, even cancelling could hang. Hub's Python 3.10 could also resume finished work after the limit.
  - Fix: Hub answers without waiting for the clean-up, and checks the deadline right before showing.
  - Evidence: `test_a_database_that_hangs_even_on_cancel_does_not_hold_the_listener`, `test_a_picture_ready_only_after_the_limit_is_not_shown`.
- Finding: for an ordinary reply, the now line said Juniper sent the picture.
  - Fix: it says "Orion's reply showed Juniper picture".
  - Evidence: `test_a_picture_under_a_reply_is_never_told_as_sent_by_juniper`.
- Finding: a message that arrived while the tray was loading stayed hidden until the next reload. This was already so on main.
  - Fix: the live list is copied before the request.
  - Evidence: a step in the browser check.
- Finding: an empty cursor would have made every tray load fail, and page two would have judged newer messages as dismissed.
  - Fix: the cursor is sent only when set, and each page judges only its own stretch of time.
  - Evidence: `test_chat_messages_proxy_sends_the_cursor_only_when_it_has_one` and `orion-message-tray.test.js`.

From Orion's first review, and a separate review of these fixes:

- Finding: showing was refused in two places and allowed everywhere else, so a script could leave a record of a picture nobody saw.
  - Fix: only a page on a list can show one. The list holds Hub's main chat page.
  - Evidence: `test_only_a_saved_chat_turn_with_juniper_can_show`.
- Finding: nothing removed the folders of turns that never completed. Four were on disk.
  - Fix: `sweep_staging`.
  - Evidence: `test_sweep_takes_only_old_turn_folders`, `test_a_later_turn_clears_what_an_unfinished_one_left`.
- Finding: no test covered a picture whose run without a caption came first.
  - Fix: that row is in the Postgres test.
  - Evidence: `test_newest_first_one_per_picture_and_failed_runs_left_out`.
- Finding: the first version of the page list crashed a turn on a malformed page name.
  - Fix: anything but text is refused.
  - Evidence: a case in `test_only_a_saved_chat_turn_with_juniper_can_show`.

## Risks

- Orion cannot check two counts here (picture file records, dismissed messages). Two read grants wait on Juniper: issue #5813.

- PR #5763 also edits `services/orion-hub/scripts/main.py`. Whichever merges second has a small conflict.
- A picture without a `reverie_visual_artifact` row would be reported shown but not load. On 2026-12-23 all 2,255 pictures had one.
- Not proven: a real tool call through the live governor and Hub, a real look with the Read tool, and a real page two in the tray.

## Deploy

No env key or migration. Order: orion-sql-writer, orion-notify, orion-hub, then orion-harness-governor. Hub must come before the governor, or the picture tool fails with "unknown". orion-durable-runs carries the record and can go at any time.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
