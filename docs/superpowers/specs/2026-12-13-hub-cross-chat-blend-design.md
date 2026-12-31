# One conversation across the laptop and the phone

Status: DESIGN. Nothing here is built.
Date: 2026-12-13.

Saturday evening Juniper said hia on the laptop. Orion went back to a punctuation thread from that same laptop, about 18 hours earlier. Orion did not come back to the longer conversation she had on the phone that morning. The phone lines were stored. The laptop turn never loaded them. This design says the turn she just sent reads both screens.

## Arsonist summary

The model does not read the chat table. It reads the open tab's list in memory. That list is one browser. The phone and the laptop do not share a session id.

A cron that copies the other screen into a side file does not help. An open tab never reloads that file. The lookup belongs on the turn she sends.

When she sends a message, that turn reads recent Hub lines from her browsers together, ordered by time, newest kept. Same age window. Same caps. A line from a different browser session is marked other chat. The blend is a copy for that turn. It is not written onto the tab's list, and it is not written back as rows. If the read fails, the tab keeps its own lines.

A flag defaults off. Off means today's one-browser window.

This does not make Orion ask how she is holding up. The stance rules can still refuse to bring a subject up. That is a separate failure. This design only puts the other screen's words where the stance can see them.

## Current architecture

The session id lives in the browser (`orion_sid` in `services/orion-hub/static/js/app.js`). Tabs on one browser share it. The phone and the laptop do not.

The tab's conversation is a list in memory on the websocket. `services/orion-hub/scripts/chat_history_rehydrate.py` fills that list only when it is empty, and only for that session id. `fetch_recent_rows` reads `chat_history_log` where `session_id` matches, `created_at` is inside `HUB_HISTORY_REHYDRATE_MAX_AGE_HOURS` (48), and the row is not unsolicited and not a room_claude row. An open tab does not run this again.

The turn copies that list through `build_continuity_messages` (`services/orion-hub/scripts/cortex_request_builder.py`). The copy keeps role, content, and time. It drops any other key.

The stance does not see the whole Hub window. Hub keeps `HUB_CONTEXT_TURNS` pairs (12 in `services/orion-hub/app/settings.py` and `.env_example`). A call site falls back to 10 only when that setting is missing. The harness then keeps the last 8 messages (`HARNESS_RECENT_TURNS_MAX` in `orion/schemas/harness_finalize.py`) inside `build_turn_window`. `format_recent_turns` (`orion/harness/prefix.py`) titles the block "this session so far" and writes a gap line when more than an hour has passed.

The HTTP path uses the same one-session read, and only when the client sent at most one real turn (`_augment_thin_history_from_persisted` in `services/orion-hub/scripts/api_routes.py`). A client that already sent the laptop thread is left alone.

Saturday, laptop session `9c91d646-cbd0-4977-8cdd-d2c82045c7f9`, the hello at `2026-12-13 01:24:50 UTC` saw the comma thread from Friday night. Phone session `79d91d83-935f-4c50-a2d4-28c0cf5e3ce6` held the morning lines from `2026-12-12 10:10` through `10:28 UTC`. The main word of the morning thread was not in that hello's harness stages. Both sessions store rows with source `hub_orion`. Older rows on the laptop session have a null source. `orion_outreach` and `consult-` sessions are not her side of the chat.

Recall did not search. The hello was a short greeting, and that gate writes no search. The chronicle's chat-turn row stores who spoke and the session id, not the words. Prime's catch-up (PR #5045) is a design, not a running reader, and a catch-up line would still not carry the message text.

## Missing questions

1. The row has no device name. The mark can say other chat. It cannot honestly say phone or laptop. Storing a device name is a later change.

2. The last 8 messages are what the stance sees. A long phone thread pushes the older laptop thread out of those 8. Saturday's phone lines are newer than the comma, so the stance block should show the phone thread and can drop the comma. Raising 8 is not this design.

3. With the phone words in the block, the stance can still choose not to ask. A short message is treated as costly to answer, and the instruction says not to add work she did not ask for. This design does not change that. If a later test still gets silence about the phone topic, that failure needs its own design.

4. The allowlist is a shape, not a person. `user_id` is null on all 539 browser-uuid rows in the 30 days ending 2026-12-13, so the row cannot say who typed. A second browser profile gets a new uuid and is inside the blend. Anyone who sets `orion_sid` in localStorage (`app.js`) to her uuid writes into her session, which the one-session read already shows. The blend's new hole is every other uuid on this table inside 48 hours. In that window on 2026-12-13 there are two: the laptop session, 26 rows of which 9 are unsolicited and excluded, and the phone session, 9 rows. Plus `orion_outreach`. A third uuid would enter the turn.

5. Named sessions that are not a browser. A denylist of `orion_outreach` and `consult-` misses `retro-guest-page-*`, and the next named session would miss too. The rule below is an allowlist of browser ids, checked against the live table on 2026-12-13.

## Proposed schema / API changes

No new table. No new bus channel. No second stored transcript. No cron.

The turn-time read uses the same table, the same 48 hour window, and the same row exclusions (not unsolicited, not room_claude). It reads other browser-uuid sessions. It does not read this tab's session id again. The tab's own lines are already the live list, or the thin restore. Everything that is not another browser uuid stays out.

That is an allowlist of shape, not a list of names to refuse, and not a person boundary. See missing question 4. Live `chat_history_log` for the 30 days ending 2026-12-13: 539 rows on browser uuids, 69 on `orion_outreach`, 9 on `consult-`, and 14 on eight `retro-guest-page-*` sessions (newest 2026-11-30). No `orion_journal`, `orion_curiosity`, or `orion_world_pulse` row in that window. `orion_journal` was her chat in the HTTP-gap incident recorded in `api_routes.py`. Those lines are already on the list when that is the tab she is typing in. They are not pulled in from another screen. The read does not require `source = hub_orion`. In that same window, 394 rows have a null source, and requiring the source would hide them.

One query, not one query per session. It returns the newest `2 * HUB_CONTEXT_TURNS` rows across those other uuids. That is 24 rows in today's setting, newest across the other sessions, not 24 per session. If another uuid has 24 rows newer than the phone line this design exists to show, that phone line is not in the read. The stance cap never sees it. The read stays capped. Fetching every row in the 48 hours and cutting afterward would be the same newest-kept result only for lines inside that 24, and it would drop the bound. A row can unpack into two messages, so after the unpack the merged list keeps the newest `2 * HUB_CONTEXT_TURNS` messages, and the harness still cuts that to 8. A statement timeout bounds the query. On timeout the read counts as failed, and the tab keeps its own lines. Today's `fetch_recent_rows` opens an engine for one session. The build must not call that once per uuid.

The same sentence on the tab and in the table does not share a clock. `created_at` is the row's insert time, one naive UTC time for both halves (`_row_ts`). The tab stamps her line at receive time and Orion's reply at delivery time. A key of time plus text therefore does not match her own lines, and this read does not try. Excluding this session id is what keeps them from appearing twice. A repeated "yes" on the phone is a different line and stays.

Rows unpack the way `rows_to_history_messages` already does. A row with both halves becomes her line and Orion's line. A row with only a reply becomes Orion's line. Both are marked other chat when the session is not this tab. Orion's replies are not dropped. Her lines get no reserved slots inside the 8. The stance already trims each line to 400 characters (`STANCE_RECENT_TURN_MAX_CHARS`), so a long reply takes one slot, not the whole block. Of the 301 reply-only uuid rows in those 30 days, 292 are unsolicited and the existing exclusion drops them. 9 are not. 238 rows have both halves. None are prompt-only. The cap in check 3 is what drops an older line when Orion's replies and her lines do not both fit.

The blend is a new list. It is the `history` argument to `build_continuity_messages` for this turn only. It is not appended onto the connection's `history`. That list is what `trim_history_window` shortens, what `append_live_assistant_reply` extends, and what the next turn starts from. `publish_chat_turn` writes this turn's prompt and response under this session id (`build_chat_turn_envelope` in `websocket_handler.py`). It does not walk `history`. Leaving the phone lines off that list means a later walk cannot store them as laptop rows, and a reconnect still restores only this browser.

Order is by parsed instant, not by the text of the timestamp. Naive means UTC, the same rule `_row_ts` and `_parse_ts` already use. `Z` and `+00:00` are the same instant. A line with no timestamp stays after every timed line, in the order it arrived. The message she just sent stays last either way. A timed phone line does not sit between untimed client lines. The harness still strips that last message when its text matches the message being answered. The open tab's lines already carry `ts` (Hub receive time, set where the websocket appends her message). Stored rows carry `created_at`. The Hub page's HTTP fallback sends one line and no timestamp (`app.js` posts `messages: [{role, content}]`). Thin restore prepends this session's stored rows, which have times. The untimed current line stays last. That case is defined.

A line from a session id other than this tab's gets `other_chat: true` on the harness copy only. `build_continuity_messages` copies it only when `keep_timestamps` is true. That is the unified harness path. The legacy chat path calls it with `keep_timestamps` false and feeds `CortexChatRequest.messages`, which is `list[LLMMessage]`. `LLMMessage` (`orion/core/bus/bus_schemas.py`) is `extra=forbid` and has only `role` and `content`. An `other_chat` key there rejects the request. The field is not added to `LLMMessage`.

`build_turn_window` today builds `TurnWindowMessageV1(role, content, at)` and drops every other key. The build patch copies `other_chat` there. `TurnWindowMessageV1` forbids unknown fields, so the field is declared. The serializer omits it when false, the same way it omits `at` when None (`pre_turn_appraisal.py`). Appraisal may ignore it. `format_recent_turns` is what prints it. The stance reads that rendered text, not the dict.

`format_recent_turns` is the only renderer. The stance calls it at `turn_orchestrator.py` with `max_content_chars` 400 and stores the lines on `stance_inputs["recent_conversation"]`. The motor calls it again from `compile_harness_prefix` on the same `recent_turns` list, with no per-message trim. Both see the mark and the header when the field is on `TurnWindowMessageV1` before either call. There is no third copy that keeps the old header.

The header is chosen from the messages that render. It stops saying "this session so far" only when at least one of those messages has `other_chat`. If the copy patch is missing and every message lacks the mark, the header stays "this session so far". A header that claims another chat with no marked line under it is a failed check. The proposed header, when a marked line is present, is:

`RECENT CONVERSATION (across chats, N prior message(s), including another chat -- you are mid-conversation, not opening a new one)`

A marked line adds the words other chat after the time. The gap line between a laptop night and a phone morning stays the gap line that already exists.

The Hub cap stays `HUB_CONTEXT_TURNS` pairs, applied to the blended list. The harness cap stays 8 messages. Neither moves.

The flag is `HUB_HISTORY_ALL_CHATS_ENABLED`, default off. Off skips the other-session read. The tab behaves as it does today. The flag is named here. This pull request does not add it to `.env_example`.

A failed read is logged, and the tab keeps its own lines. The turn still answers. A successful blend logs one line with the correlation id, this session id, and how many other-chat messages were added. That log is Hub stdout. It is not the proof of the words.

The words are in `orion_scope.cockpit_turn_sighting`. For the stance, `stage = 'stance_inputs'` and `raw->'recent_conversation'` is the list of rendered lines. For the motor, `stage = 'motor_boot'` and `raw->>'prompt'` is the harness prompt, which contains the same header. Filter both by `correlation_id`. Nothing is written to `chat_history_log` to prove it. Until the flag is on, that proof is UNVERIFIED.

Connect-time restore stays one session. An open tab does not re-run it. Connect time cannot fix a laptop tab that was already open while she used the phone.

The Hub page does not send a full thread over HTTP. The socket-down fallback posts one message and no time (`app.js`, `messages: [{role, content}]`). The browser holds no message list. `_augment_thin_history_from_persisted` says so, and it prepends this session's stored rows, which have times. The blend then adds the other uuid sessions. The real HTTP case is that one untimed current line, plus the timed restored lines, plus the timed phone lines. The current line stays last. The phone lines sort with the restored lines by time. A caller that is not the Hub page could still post several untimed lines. The sort rule covers that caller. It is not the page. Putting the blend only inside the thin-history function would still miss a page turn whose list was already restored. The blend runs after that restore.

## Files likely to touch

The build patch, not this pull request:

- `services/orion-hub/scripts/chat_history_rehydrate.py` — the other-session read, the uuid allowlist, and the success and failure log lines
- `services/orion-hub/scripts/websocket_handler.py` — call it on the turn, after her message is on the list, before `build_continuity_messages`
- `services/orion-hub/scripts/api_routes.py` — the same blend on HTTP, not only the thin-history branch
- `services/orion-hub/scripts/cortex_request_builder.py` — copy `other_chat` only when `keep_timestamps` is true. Do not add it to `LLMMessage`.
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

1. Flag off. Laptop lines include a comma thread. Phone lines include a later, different thread. The rendered block is today's one-browser window: the comma is present, the phone thread is absent, and the header still says "this session so far".

2. Flag on. Both threads fit in 8 messages. Order is time order. The phone thread comes after the comma. The gap line is present. Phone lines say other chat, including Orion's reply on that row, not only her line. Laptop lines do not. The header does not say "this session so far". Outreach rows, consult rows, and unsolicited rows in the same hours are absent. The current message is still the message being answered, not a prior line.

3. Flag on. The other chat is long enough to fill 8 messages. The older laptop thread is absent from the stance block. That is the existing cap. The test locks it so a later patch does not pretend both threads always survive.

4. The tab list is already full. That is the open-tab case. Phone lines still appear. This check fails if the blend is wired only into empty-list restore, or only into thin HTTP history.

5. The read raises. The block is the tab's own lines. The turn helper does not raise.

6. A null `source` on a browser uuid is kept. A row marked unsolicited or room_claude is dropped. `orion_outreach`, `consult-`, and `retro-guest-page-*` are dropped. `orion_journal` is kept only when it is the tab she is typing in.

7. After the blend helper runs, the connection `history` object is unchanged. The phone lines exist only on the list passed into `build_continuity_messages`.

8. A stored row for this session id, with the same text and a different `created_at` from the live line, is not added. The live line appears once. The clocks differ on purpose, and the read excludes this session rather than matching time plus text.

9. The legacy chat path's message dicts have no `other_chat` key. Building `LLMMessage` from them succeeds.

10. A line with no timestamp stays after the timed lines. A timed phone line does not sit between two untimed client lines. The current message stays last. A `Z` timestamp and a `+00:00` timestamp of the same instant sort together, not as strings.

11. The header says "across chats" only when at least one rendered line says other chat. A render where every message lacks the mark keeps "this session so far".

12. The stance call and the motor call of `format_recent_turns` on the same list both show the mark and the same header. The stance line is trimmed to 400 characters. The motor line is not.

13. The query is one statement, with a row limit and a timeout. It does not open one read per session. A timeout leaves the tab's lines.

14. The Hub HTTP case is one untimed current line, timed rows restored for this session, and timed rows from the phone. The phone lines sort with the restored lines by time. The current line stays last.

15. Another uuid has more than 24 rows newer than the phone line. The phone line is absent from the blend. That is the read cap, not the stance cap of 8.

Live proof stays UNVERIFIED until the flag is on and a real laptop turn's recent-conversation block contains a newer phone line. This design does not turn the flag on.

## Recommended next patch

Add the read and the mark behind `HUB_HISTORY_ALL_CHATS_ENABLED`, default off. Prove the fixture. Leave the flag off until Juniper turns it on. Do not change the stance in that patch.
