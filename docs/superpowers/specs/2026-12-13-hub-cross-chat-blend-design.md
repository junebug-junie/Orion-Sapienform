# One conversation across the laptop and the phone

Status: DESIGN. Nothing here is built.
Date: 2026-12-13.

Saturday evening Juniper said hia on the laptop. Orion went back to a punctuation thread from that same laptop, about 18 hours earlier. He did not come back to the hospital conversation she had on the phone that morning. The phone lines were stored. The laptop turn never loaded them. This design says the turn she just sent reads both screens.

## Arsonist summary

The model does not read the chat table. It reads the open tab's list in memory. That list is one browser. The phone and the laptop do not share a session id.

A cron that copies the other screen into a side file does not help. An open tab never reloads that file. The lookup belongs on the turn she sends.

When she sends a message, that turn reads recent Hub lines from her browsers together, ordered by time, newest kept. Same age window. Same caps. A line from a different browser session is marked other chat. Each screen stays its own screen. Nothing is written back as a second transcript. If the read fails, the tab keeps its own lines.

A flag defaults off. Off means today's one-browser window.

This does not make Orion ask how she and Amanda are. The stance rules can still refuse to bring a subject up. That is a separate failure. This design only puts the other screen's words where the stance can see them.

## Current architecture

The session id lives in the browser (`orion_sid` in `services/orion-hub/static/js/app.js`). Tabs on one browser share it. The phone and the laptop do not.

The tab's conversation is a list in memory on the websocket. `services/orion-hub/scripts/chat_history_rehydrate.py` fills that list only when it is empty, and only for that session id. `fetch_recent_rows` reads `chat_history_log` where `session_id` matches, `created_at` is inside `HUB_HISTORY_REHYDRATE_MAX_AGE_HOURS` (48), and the row is not unsolicited and not a room_claude row. An open tab does not run this again.

The turn copies that list through `build_continuity_messages` (`services/orion-hub/scripts/cortex_request_builder.py`). The copy keeps role, content, and time. It drops any other key.

The stance does not see the whole Hub window. Hub keeps `HUB_CONTEXT_TURNS` pairs (12 in `services/orion-hub/app/settings.py` and `.env_example`). A call site falls back to 10 only when that setting is missing. The harness then keeps the last 8 messages (`HARNESS_RECENT_TURNS_MAX` in `orion/schemas/harness_finalize.py`) inside `build_turn_window`. `format_recent_turns` (`orion/harness/prefix.py`) titles the block "this session so far" and writes a gap line when more than an hour has passed.

The HTTP path uses the same one-session read, and only when the client sent at most one real turn (`_augment_thin_history_from_persisted` in `services/orion-hub/scripts/api_routes.py`). A client that already sent the laptop thread is left alone.

Saturday, laptop session `9c91d646-cbd0-4977-8cdd-d2c82045c7f9`, the hello at `2026-12-13 01:24:50 UTC` saw the comma thread from Friday night. Phone session `79d91d83-935f-4c50-a2d4-28c0cf5e3ce6` held the hospital lines from `2026-12-12 10:10` through `10:28 UTC`. The word hospital was not in that hello's harness stages. Both sessions store rows with source `hub_orion`. Older rows on the laptop session have a null source. `orion_outreach` and `consult-` sessions are not her side of the chat.

Recall did not search. The hello was a short greeting, and that gate writes no search. The chronicle's chat-turn row stores who spoke and the session id, not the words. Prime's catch-up (PR #5045) is a design, not a running reader, and a catch-up line would still not carry the message text.

## Missing questions

1. The row has no device name. The mark can say other chat. It cannot honestly say phone or laptop. Storing a device name is a later change.

2. The last 8 messages are what the stance sees. A long phone thread pushes the older laptop thread out of those 8. Saturday's hospital lines are newer than the comma, so the stance block should show the hospital and can drop the comma. Raising 8 is not this design.

3. With the hospital words in the block, the stance can still choose not to ask. A short message is treated as costly to answer, and the instruction says not to add work she did not ask for. This design does not change that. If a later test still gets silence about the hospital, that failure needs its own design.

4. This Hub is one person's. The blend does not filter by a user id. A second person on the same table would be mixed in. That is not true today.

5. A system session we have not named could enter the blend. The denylist is the sessions we know are not her chat.

## Proposed schema / API changes

No new table. No new bus channel. No second stored transcript. No cron.

The turn-time read uses the same table, the same 48 hour window, and the same row exclusions (not unsolicited, not room_claude). It does not keep `session_id` equal to this tab only. It drops sessions that are not her Hub chat. Today those are `orion_outreach` and ids that start with `consult-`.

It does not drop `orion_journal`. That id was her chat in the HTTP-gap incident recorded in `api_routes.py`. It does not require `source = hub_orion`. Older lines on the laptop session have a null source, and requiring the source would hide them.

The tab's live list stays. Stored lines from other session ids are added. A stored line whose time and text are already on the list is kept once. The message she just sent stays last. The harness still treats that last message as the one being answered.

A line from a session id other than this tab's gets `other_chat: true`. `TurnWindowMessageV1` (`orion/schemas/pre_turn_appraisal.py`) forbids unknown fields, so the field has to be declared. It is optional and omitted when false, the same way a missing time is omitted. `build_continuity_messages` and `build_turn_window` have to copy it. If they do not, the mark dies before the model sees it.

`format_recent_turns` keeps today's header when every line is this session. When any line is other chat, the header stops saying "this session so far". The proposed header is:

`RECENT CONVERSATION (across chats, N prior message(s), including another chat -- you are mid-conversation, not opening a new one)`

A marked line adds the words other chat after the time. The gap line between a laptop night and a phone morning stays the gap line that already exists.

The Hub cap stays `HUB_CONTEXT_TURNS` pairs, applied to the blended list. The harness cap stays 8 messages. Neither moves.

The flag is `HUB_HISTORY_ALL_CHATS_ENABLED`, default off. Off skips the other-session read. The tab behaves as it does today. The flag is named here. This pull request does not add it to `.env_example`.

A failed read is logged, and the tab keeps its own lines. The turn still answers.

Connect-time restore stays one session. An open tab does not re-run it. Connect time cannot fix a laptop tab that was already open while she used the phone.

The HTTP path blends too, including when the client already sent a full thread. Putting the blend only inside `_augment_thin_history_from_persisted` would miss that case. The thin-history restore stays for its own job: a socket that died and sent only the current line.

## Files likely to touch

The build patch, not this pull request:

- `services/orion-hub/scripts/chat_history_rehydrate.py` — the other-session read and the denylist
- `services/orion-hub/scripts/websocket_handler.py` — call it on the turn, after her message is on the list, before `build_continuity_messages`
- `services/orion-hub/scripts/api_routes.py` — the same blend on HTTP, not only the thin-history branch
- `services/orion-hub/scripts/cortex_request_builder.py` — keep `other_chat` on the copied messages
- `orion/substrate/appraisal/turn_window.py` — copy `other_chat` into the window
- `orion/schemas/pre_turn_appraisal.py` — the optional field
- `orion/harness/prefix.py` — the header and the line mark
- `services/orion-hub/.env_example` and `services/orion-hub/app/settings.py` — the flag, default off
- `services/orion-hub/tests/test_chat_history_rehydrate.py` — the fixture, with no live database and no model

## Non-goals

- No cron. No summary. No merged screen. No write-back of a blended transcript.
- No change to the stance prompts, the short-greeting recall skip, the chronicle, or Prime catch-up (PR #5045).
- No keyword filter and no stakes filter for what to bring up.
- No raise of the 8-message cap or the 12-pair Hub cap.
- No device-name column.
- No claim that the live path already does this. It does not.

## Acceptance checks

A fixture of made-up rows. No model. No live database.

1. Flag off. Laptop lines include a comma thread. Phone lines include a later hospital thread. The rendered block is today's one-browser window: the comma is present, the hospital is absent, and the header still says "this session so far".

2. Flag on. Both threads fit in 8 messages. Order is time order. The hospital comes after the comma. The gap line is present. Phone lines say other chat. Laptop lines do not. The header does not say "this session so far". Outreach rows and consult rows in the same hours are absent. A duplicate row appears once. The current message is still the message being answered, not a prior line.

3. Flag on. The other chat is long enough to fill 8 messages. The older laptop thread is absent from the stance block. That is the existing cap. The test locks it so a later patch does not pretend both threads always survive.

4. The tab list is already full. That is the open-tab case. Phone lines still appear. This check fails if the blend is wired only into empty-list restore, or only into thin HTTP history.

5. The read raises. The block is the tab's own lines. The turn helper does not raise.

6. A null `source` on the laptop session is kept. A row marked unsolicited or room_claude is dropped. An `orion_journal` row inside the age window is kept.

Live proof stays UNVERIFIED until the flag is on and a real laptop turn's recent-conversation block contains a newer phone line. This design does not turn the flag on.

## Recommended next patch

Add the read and the mark behind `HUB_HISTORY_ALL_CHATS_ENABLED`, default off. Prove the fixture. Leave the flag off until Juniper turns it on. Do not change the stance in that patch.
