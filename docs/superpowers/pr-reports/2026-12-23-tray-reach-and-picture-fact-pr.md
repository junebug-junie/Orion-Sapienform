## Why this exists

Juniper's Hub tray shows only the newest 100 of the messages Orion has sent her. On 2026-12-23 there were 436 open ones, back to 2026-10-30, so 336 could not be read, answered or dismissed there. Also, when a message carries one of Orion's paintings to her, Orion's own record of that turn does not say so.

## The broader arc

The first half belongs to the durable tray: a message from Orion stays open until Juniper dismisses it (`docs/superpowers/pr-reports/2026-10-29-outreach-durable-bell-pr.md`). The second half belongs to daydream messages that carry their picture (`docs/superpowers/specs/2026-11-29-daydream-outreach-carries-its-image-design.md`).

## What came before

- PR #5725 put the picture under a daydream message in chat. This adds that fact to Orion's record. Orion raised both gaps in their review of that pull request.
- PR #5395 made Orion's record say whether Orion was shown the picture (`attach`). This is the other half: whether the message carried it to Juniper.

## Related tickets

- Orion's record of a chat turn does not say that a message carried its picture to Juniper: issue #5736.
- The tray shows only the newest 100 open messages from Orion: issue #5737.

Fixes #5736
Fixes #5737

## What this changes

- The tray loads 100 at a time. A "Show older messages from Orion" button loads the next 100, until every open message has been reached.
- The badge says "Orion 100+" while more remain, and the true number once all are loaded.
- An older open message that Hub still holds in memory is no longer hidden. Before, the tray took "not in the newest 100" to mean "dismissed".
- Orion's "now" line for a message with a painting reads, for example, `chat turn by orion_outreach, sent Juniper picture abababababab`. For a picture under an ordinary reply it reads `chat turn by juniper, Orion's reply showed Juniper picture abababababab`.

## What this does not do

- It does not close old messages. Whether old ones should close by a rule or one button is Juniper's call.
- It does not say that Juniper looked at a picture, only that the message carried it.
- It does not fill in older turns. A turn with no picture recorded means "not recorded". Hub began to write the fact at its 2026-12-23 03:19Z deploy.
- A message dismissed on another device, older than the loaded pages and still in Hub's memory, shows as open after a reload until "Show older" reaches its date. Hub's memory holds at most 200 notifications and starts empty after a restart, so this is rare.
- Nothing here is verified on the running system.

## Summary

- **Cursor.** `before` (created_at) and `before_id` (message_id) go from Hub through orion-notify to orion-sql-writer. Both are optional. The id breaks ties when two messages share one created_at. sql-writer now orders by created_at, then message_id.
- **Tray.** `orion-message-tray.js` keeps the loaded pages (`addPage`). It asks for 101 rows and shows 100, so "are there more?" has a sure answer. The cursor is the row's own text, because a JS date drops microseconds.
- **An old service.** If orion-notify or sql-writer does not know the cursor, it sends page one again. The tray then stops, keeps the "+", and says the older messages were not sent. It cannot loop.
- **Record.** `chat_turn.payload.shown_to_juniper = [{"sha256"}]`: only `origin: "daydream"` with a 64-hex hash, in order, once each, at most 4. Never a caption, never her uploads. The key is absent when there is nothing to record. It is a list, not the single object proposed on issue #5736, because a reply may show several pictures (issue #5432).
- **Fixture export and replay** carry the same fact, hash only.

## Tests run

- sql-writer: 18 passed, 6 of them new, through the real route on a throwaway Postgres (pages of 1, 2, 3 and 7 across five rows with one created_at).
- orion-notify: 73 passed. Hub tray, pictures and outreach: 51 passed. All Hub JS: 665 passed.
- `orion/temporal_self/tests`: 516 passed. orion-durable-runs readers, fixture and now: 30 passed, on a throwaway Postgres.
- Browser check (real Chromium, 150 extra open messages): all passed, including a failed page and a server that ignores the cursor.
- CI: `orion-sql-writer-tests.yml` gains a step that runs the paging test and fails if it skips.
- 15 static gates passed, among them definition drift, integration seam, cortex routing and env parity.

**Red checks.** Each of these was broken by hand, and a test failed: the tie-break clause, the tie order, the cursor at notify and at Hub, the empty `before=` guard, both limits of the "dismissed" judgment, the no-loop guard, the SQL column, the origin filter in the adapter and in the export, the fixture loader, the payload key, the label, and the tray button.

## Review findings fixed

The branch author reviewed the diff first. A separate reviewer then read it on 2026-12-23 and found the first two.

- Finding: an ordinary turn is one row, with Juniper's words and Orion's reply, and its speaker is `juniper`. The now line would have said "chat turn by juniper, sent Juniper picture", as if she sent it. Ordinary replies can carry pictures once issue #5432 is live.
  - Fix: on a row Orion did not begin, the line says "Orion's reply showed Juniper picture".
  - Evidence: `test_a_picture_under_a_reply_is_never_told_as_sent_by_juniper`, red with the old word.
- Finding: a message that arrived while the first page was loading was missing from that page, so the tray hid it as dismissed until the next reload. This was already so on main.
  - Fix: the live list is copied before the request.
  - Evidence: a new step in the browser check, red without the copy.

- Finding: orion-notify would send an empty `before=` when there is no cursor, sql-writer would refuse it, and every tray load would fail.
  - Fix: the cursor is sent only when it is set.
  - Evidence: `test_chat_messages_proxy_sends_the_cursor_only_when_it_has_one`, red without the guard.
- Finding: loading page two would have judged messages that arrived after page one as dismissed.
  - Fix: each page judges only its own stretch of time.
  - Evidence: the "arrived" case in `orion-message-tray.test.js`, red without the upper limit.
- Finding: the failure message in a toast did not show in the browser check.
  - Fix: the button itself says "Could not load older messages from Orion. Try again".
  - Evidence: the browser check.

## Not proven

- A real page two through the three live services.
- A real chat turn with `shown_to_juniper`: no message with a painting had been sent since the deploy when last checked (2026-12-23 03:30Z).

## Deploy

No env key, migration or bus channel changes. Order: orion-sql-writer, orion-notify, orion-hub for the tray. orion-durable-runs is separate and can go at any time. Another order is safe: until all three run, the tray shows the newest 100 and says older ones were not sent.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
