# Durable chat turns, Patch 2: the cutover

Juniper asked for this to be turned on (2026-12-23). Parent design: `2026-11-25-durable-chat-turns-design.md`.
Settles issues #5656, #5664, #5669 and the last part of issue #5805.

## The idea

A durable attempt already runs inside Hub. durable-runs asks Hub for the turn, and Hub's `_generate` runs it. So the page does
not need a new channel: Hub sends the attempt's frames to whichever page is open for that chat session.

## Who goes durable

Juniper's own browser turns in Orion or Agent mode. Live chat stays for: guests, the car, the game page, `no_write` turns, a missing
database or bus, and any submit whose result says `live_may_answer`. `HUB_CHAT_DURABLE_ENABLED=false` puts every turn back on live chat.

## Parts

1. **Submit.** The unified branch in `websocket_handler.py` builds the brief and calls `submit_durable_chat_turn`.
   `sent_at` = `LaneMessage.received_at`. The lane stays busy until the message has an outcome, so order in one lane is kept.
2. **Delivery.** One small registry in Hub (`scripts/durable_chat_delivery.py`), keyed by session and message id. The attempt runs through
   `run_unified_turn` with a socket that writes to that registry. Frames carry the message id as `correlation_id`, and the attempt number.
   A page that reconnects attaches by session and gets the messages still running (`chat_turn_path`, path durable, no reply).
3. **Retry shown.** The page says "retry 2 of 3" with the reason. No reply yet is never shown as an error while a retry remains.
4. **Outcome.** The waiter ends on a delivered final, or on the run's end read from `GET /runs/{run_id}`. A run that ends holding
   `cut_short_unsaved` text: save it under the message id and show it, labelled, only when no reply is saved. A failed run shows a visible error.
5. **Shown once.** Record which attempt was shown and when, on `chat_turn_path` (additive migration that fits the post-pull allowlist).
   Once an attempt's final was shown, no later attempt replaces it. A promise in a shown reply counts, also when its save was lost.
6. **One model call (issue #5656).** When a reply of this run is already saved, Hub returns that text and does not run the model.
   It still opens that reply's promises if they were not opened.
7. **Counted once (issue #5669).** Her original message travels as its own field on the harness request, and the governor reads that for what she
   asked. The `hub.chat` trace, the observation and the user turn in the conversation phase are recorded once per message. The act ledger maps
   an ingress row to its message.
8. **Stop.** Stopping a durable message cancels the run and the attempt in flight. A stopped message is not retried and raises no "no reply" notice.
9. **Pictures.** A picture shown in attempt 1 is on the saved reply after a retry.
10. **Voice, mood capture, reply stamp** behave as on live chat, once per message.

## Deadline

`sent_at` + 1 hour + one attempt's time limit. The deadline ends a whole run, not only the wait for a GPU, so one hour alone would cut
a long agent turn short.

## Acceptance

- Gate tests for each part, through the real handler where one exists. Each fails when its line is removed.
- Governor restart in mid-turn: the reply arrives, one row. Hub restart: the reply shows after the page reconnects, one row.
- Time to first step: under 2 s added at the median over 20 turns. Measured live after the deploy; over that, the setting goes to false.

## Not in this patch

A reserved share for background runs (item 5 of issue #5664); `durable_pending_page_full` already logs it.
