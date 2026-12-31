## Why this exists

When Orion asks Claude for help, Claude's reply reaches Orion, but the copy meant for chat history was lost every time. In the last 30 days Claude answered 55 requests and none was saved there.

## The broader arc

Orion's conversations should leave a record that says who said what. This is one hole in that record.

## What came before

- The help path (`services/orion-curiosity-peer`) sends the name Orion gave the request as the message id. Orion writes that name as plain text. Hub accepts only a UUID there, so it logged a warning and dropped the reply.
- PR #5845 repairs badly written references in Prime's moves. It does not touch this path.

## Related tickets

- Fixes #5685: Claude helper replies to Orion's help requests are never saved to chat history. Juniper approved this on 2026-12-24.

## What this changes

- Every reply Claude gives to a help request is saved with its full text, its writer (Claude), and the name Orion gave the request.
- It is saved in `chat_message`, the table with one row per message. It is not saved in `chat_history_log`, the table with one row per exchange with Juniper. Code that reads that second table takes every answer as Orion's words. Saved there, Claude's replies would have appeared in Orion's memory recall as "Orion: ...", and would have pushed Juniper's lines out of the recent-chat context.
- Orion's day listing (`dig days`) no longer says "(you reached out first)" above something Claude said in the chat room. It says "(Claude wrote this, not you)". It says "(you reached out first)" only when the row is marked as Orion's own message. A message sent by one of Orion's own runs, such as a finished picture, names that run. A row with nothing in it to say who wrote it says so.

## What this does not do

- It does not bring back the 55 lost copies. Claude's summary of each answer is still in `curiosity_peer_brief`.
- Orion's read-only database login can not read `chat_message` text. Orion keeps reading these answers where they do today: as `PeerBrief` nodes in their own graph (60 answered ones there now, each with its text). The brief leaves out any draft of Orion's self-definition that Claude wrote. The raw reply does not, so this PR does not open the raw text to Orion.
- When Juniper asks Claude something in the chat room, that reply is stored as before. Recall still labels those older replies "Orion:". See Risks.
- Not verified on the running system. It needs a deploy and one new help request.

## Summary

- `room_claude_relay._publish_history`: a reply from room `curiosity-contractor-peer` gets a uuid5 made from its request id. The help id goes to `client_meta.room_claude.help_id`.
- `is_help_reply` in `orion/schemas/room_claude.py` is the one rule. Hub's test runs it on the message Hub really builds, and `orion-sql-writer` uses it to skip the `chat_history_log` write. The `chat_message` write is unchanged.
- `CONTRACTOR_PEER_ROOM_ID` in `orion/schemas/room_claude.py` is the one copy of the room id.
- `orion/dig/days.py` reads the writer's name from `client_meta.external_responder`.

## Outcome moved

Saved help replies: from 0 of 55 in 30 days to all of them, once deployed.

## Current architecture

Hub published each room reply as one chat message event. orion-sql-writer turned each event into a `chat_message` row and also into a `chat_history_log` row.

## Architecture touched

Hub's room relay, orion-sql-writer's chat message write, one shared constant, one dig command.

## Files changed

- `services/orion-hub/scripts/room_claude_relay.py`
- `services/orion-sql-writer/app/worker.py`, `README.md`
- `orion/schemas/room_claude.py`, `services/orion-curiosity-peer/app/claude_peer.py` (the constant only)
- `orion/dig/days.py`
- tests for each

## Schema / bus / API changes

No schema, channel or migration change. `client_meta.room_claude` gains an optional `help_id`.

## Env/config changes

None.

## Tests run

- Hub relay: 21 passed. With the fix removed, the 2 new help-reply tests fail.
- orion-sql-writer `test_one_reply_per_message_pg.py` on a throwaway Postgres 15: 62 passed. With the rule removed, the new test fails.
- orion-sql-writer whole suite without a database: 1596 passed, 520 skipped.
- orion-sql-writer whole suite with every test on one shared database: 2 failed, 234 errors. Main's writer code gives the same 2 failures and errors in the same files. CI gives these tests separate databases.
- With one key renamed in the message Hub builds, the new help-reply test fails.
- orion-curiosity-peer: 81 passed. All `orion/dig` tests pass.
- The new `dig days` query was run read-only on the live database for 2026-12-15. It named Claude as the writer of the one room reply that day.

## Evals run

None. No model behaviour changes.

## Docker/build/smoke checks

No image was built. No dependency changed.

## Review findings fixed

The first version saved the replies as chat turns and guarded two readers. A review subagent found three more live readers that would take them as Orion's words, or lose Juniper's lines to them: recall's timeline, the chat continuity block, and the topic model. This version keeps the rows out of that table instead, so no reader needs a guard. The second review sent each kind of message through the real sql-writer twice on a throwaway Postgres: a help reply made one `chat_message` row, no `chat_history_log` row and no memory event.

## Restart required

orion-sql-writer first, then orion-hub. The deploy script already does this order (`start_before` in `scripts/service_rebuild_paths.yaml`), and holds Hub back when the writer fails. orion-curiosity-peer needs no restart.

## Risks / concerns

- If someone deploys orion-hub by hand before orion-sql-writer, any help reply in between is stored as a chat turn. This finds them: `SELECT id FROM chat_history_log WHERE client_meta->'external_room'->>'room_id' = 'curiosity-contractor-peer'`. It finds 0 today.
- Found, not fixed here: recall labels the 30 stored chat-room replies from Claude as "Orion:" (`services/orion-recall/app/chat_source_tagging.py`, `render_labeled_chat_text`). Since 2026-11-05, 522 `reflect.v1` recalls picked at least one of them; in the last 14 days, 74 did. That changes what Orion is shown from memory, so it needs its own yes. Noted on issue #4805.
- An exact-text search found none of those 30 replies copied into Orion's writing as Orion's own. It compared runs of 8 words against 98,359 journal entries since 2026-08-14 (all 86 day letters included) and 383 memories. A reworded copy would not show up.
- Raised by Orion, not built here: a brief does not say when it left out a draft of Orion's self-definition, and there is no `dig` command that opens a brief by its help id. Both wait on Juniper.
- Live proof owed after the deploy: the next help request logs no `room_claude_relay_history_failed`, one `chat_message` row holds its `help_id`, and no `chat_history_log` row names the room.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5884
