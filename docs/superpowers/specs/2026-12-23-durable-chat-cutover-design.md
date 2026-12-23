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

## Build plan for stages C to E (from reading the code, 2026-12-23)

Not built yet. Facts first, each checked in the code.

- Hub's attempt runs in `CuriosityInvestigation._generate` (`persist_as="chat"`). It calls `execute_unified_turn` with no page.
  `run_unified_turn` is the same turn plus frames to a socket, but it does not take `persist_correlation_id`, `stored_user_message`,
  `chat_retry_remains` or `persist_attempt`. Add those four and pass them on.
- Frames carry the attempt's id. The page finds its message by the message id.
- A page keeps no thread after a refresh: it draws nothing from history. After a reconnect without a refresh it still shows her message, and
  `loseSocketTurns()` in `app.js` gives the turn up.
- `GET /runs/{run_id}` gives `status`, `error`, and `harness_steps.turn` with `text` and `cut_short`. `POST /runs/{run_id}/cancel` works for
  every admitted workflow. `DurableRunsClient` (`scripts/orion_day_order.py`) has both calls.
- An Orion refusal comes back as a `turn_deferred` frame with no final. Today the run would ask again, up to 3 times. A stance timeout is the
  same frame type, so the reason or disposition must tell them apart.
- The page's `presence_context` reaches the live turn but is not in the brief, so a durable turn would lose it. `llm_route` must be turned
  into `fcc_model_label` with `_resolve_fcc_model_label` before the brief is built.

### Stage C: submit, delivery, outcome, stop

1. `scripts/durable_chat_delivery.py`, one registry in Hub's process. One entry per message: pages attached, current attempt, last error frame,
   an outcome that resolves once, the lane message's live reply stamp. An attempt whose entry is missing (Hub restarted) makes one with no page.
2. The attempt's socket: puts the message id in `correlation_id`, keeps the attempt's as `attempt_correlation_id`, adds `attempt`.
   - A final that will be retried (cut short, retry remains) is not sent. The turn must say so on the frame; the socket must not guess.
   - Any other final: `mark_shown` first, then send. No page took it: `unmark_shown`. Refused: drop it.
   - Errors are held. With a retry left the page gets `turn_retry` (attempt, next, of how many, reason).
   - The attempt's own `{"state": "idle"}` is dropped. The lane sends idle when the message is over.
3. The waiter ends on a shown final, a decline, a stop, or the run's end (polled). Completed: saved reply, else the kept cut-short text, saved
   under the message id and shown with its label. Failed: the held error frame, then `mark_told`, so the sweep does not tell her twice.
4. `websocket_handler.py` unified branch: when the message is eligible, wait for the outcome and use its frames where `run_unified_turn`'s
   frames are used now, so voice, mood capture, history and the stamp stay one piece of code. `live_may_answer`: fall through to live chat.
   Pass `bus` to `dispatch_tts_reply` for durable turns: that is the once-per-message claim.
5. Decline: `close_message(declined)`, show the deferral, return `REFUSED_CLOSED` so the run ends at once.
6. Stop: `cancel_turns_for_connection` asks the registry first. `close_message(stopped)`, cancel the run, then the attempt in flight. A stop during
   the submit is repeated after it, because the claim row may not exist yet. A stopped message never falls back to live chat.
7. `_already_answered` also reads `shown_reply`: a reply she read whose save was lost is saved again, never asked for a second time.
8. New optional fields, deployed with `sent_at` (these models forbid unknown keys, so consumers first): `presence_context` on the brief,
   `chat_presence_context` and `chat_max_attempts` on `CuriosityTurnRequestV1` ("of 3" comes from durable-runs' own setting).

### Stage D: the page

- `session_hello` is answered with `turns_resumed`: messages of this session still running, and finished replies that were never shown. The page
  keeps those turns, draws her line if it does not have it, and gives up only the turns not in the list.
- Hub puts each one on its lane as a resume message, so Stop, order and `turn_closed` work as for a new message.
- After a Hub restart the list comes from `chat_turn_path` (durable, this session, not closed, not shown) and the brief in `durable_admission_runs`.

### Stage E

Pictures of an earlier attempt on the saved reply; voice, mood and stamp tests; README, `.env_example`, PR report.
