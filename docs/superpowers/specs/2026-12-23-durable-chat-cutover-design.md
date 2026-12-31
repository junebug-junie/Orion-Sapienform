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

### Stage D in detail (from reading the page and the handler, 2026-12-23; replaces the three Stage D lines above)

Facts: `orionSessionId` is shared by every tab of the browser. A page names a running turn by `client_turn_id`; Hub's message id reaches it
in `turn_started`. After a Hub restart nothing in Hub knows `client_turn_id`, so a resumed turn is matched by message id.

Hub:

1. `session_hello` takes `open_turns`: the message ids this page still waits for. The answer is
   `{"kind": "turns_resumed", "turns": [{correlation_id, message, sent_at, mode}]}`, always sent, also when empty. `connection_ready` gets
   `turns_resumed_frames: true`, so a newer page knows an older Hub will not answer.
2. Which messages: those in this process (`_MESSAGES`; keep the brief on `ChatMessage`) and those in `chat_turn_path` joined to
   `durable_admission_runs.request -> 'brief'`: path durable, this session, not closed, claimed in the last 24 h, and either named in
   `open_turns`, or (not shown, not told, not unanswered, and no open page has it). The second half serves a refreshed page. A named one is
   offered also when it is recorded as shown: a dead socket can take a frame.
3. "No open page has it" needs pages that know whether they are open: `ChatMessage.pages` holds objects with a send and an `open`, not bare functions.
4. Each one goes on its lane through `lanes.submit(..., resume=brief)`, a field of `LaneMessage` that client JSON can not set. The lane sets
   `active_turn` and `message.correlation_id`, adds her line to this socket's history with `sent_at`, waits, speaks (the Redis claim keeps it
   to once) and adds the reply. No new mood capture.
5. `rejoin` in `durable_chat_delivery.py` is `answer_durably` without the submit. It looks at the saved reply and the run at once, not after
   `RUN_POLL_SEC`. If an attempt already sent its final to an older page (`message.final`, or an ANSWERED outcome while the entry lives), the
   new page is sent that final: `mark_shown` with the same turn id says yes again.

Page:

6. On close and before the hello on open: running socket turns that have a message id are marked as reconnecting (clock chip says so), the
   others are lost as today. On `turns_resumed`: turns in the list go on; a listed one the page does not have gets her line and a new turn; a
   reconnecting turn not in the list is lost. A Hub without the flag: all are lost, as today.
7. `turn_retry`: take the failed attempt's draft off the page (`OrionDraftRevision` keeps one draft per message id, so attempt 2's draft would be
   ignored), and say "Attempt 1 gave no reply (reason). Trying again: attempt 2 of 3."
8. Cockpit records, Mind runs and organ signals are stored under the ATTEMPT's id. The page asks for them with `correlation_id`, which is now the
   message id. Use `attempt_correlation_id` when a frame has it: `openCockpitForTurn`, `cockpitHudOpenForCorrelation` for `cockpit_hop` and
   `cockpit_timeline_complete`, and the message's own Cockpit, Mind and signals buttons. Feedback and the memory graph keep the message id,
   because the saved chat row has that id. Check each reader of `meta.correlationId` in `app.js`.
9. Tests: `turn-tracker.test.js` and `draft-revision.test.js` (the Python wrapper pins the number of cases), and the socket side in
   `tests/test_durable_chat_delivery.py`.

Built on 2026-12-23. Differences from the plan above:

- An unnamed message in this process is given back only while it has no final yet. After that the database decides, because it knows what was shown.
- A reply is drawn once per page (`turnRepliesShown` in `app.js`). A turn that had its final or its error before the socket closed is finished, not asked for.
- Stop on a resumed message that still waits for its lane ends its run too (`stop_unjoined`).
- A page that names a message which live chat took meanwhile gets an error line that says so.
- Known gap: a page refreshed so fast that Hub has not seen the old socket close is not given its running message. Another refresh gives it.
- Known gap: a message whose `turn_started` never reached the page is marked lost there and then drawn a second time, with its running turn.

### Checked on 2026-12-23 by reading

- With stage F a chat turn is not held: it names the route she chose, as live chat does, so the model and the warm Claude process are the ones live chat uses.

## Stage F: a chat run holds no GPU (decided 2026-12-23 from the code review, built 2026-12-24)

**Why.** A run-long hold can not use the gaps between another run's calls (`free_for` in `orion/gpu_pool/scheduler.py`); a live chat call can. So a
durable message would wait for a round-up or a background run to end or be recalled (600 s of grace). The review counted about 21 of her 59 turns
in 7 days that arrived while a run held the chat card. That breaks the "under 2 s added" acceptance. A hold also moves a Deep Thinker
turn's judge off hecate and shuts other chat calls out of the card for the whole turn.

**What.** `ResourceRequirementV1.lease_scope` gets a second value, `"call"`: the run takes no hold, and each model call asks the pool for its own lease,
as live chat does. The run keeps its deadline, attempts, restart recovery and driver order. Only `chat.orion_turn` uses it.

1. `AdmissionRuntime`: for such a run `register` asks the pool nothing and raises `hold_seq`; `lease` grants at once with a marker that is truthy but
   not a hold ref (`_drive` reads `state["lease"]` to notice a dead worker's turn) and still calls `acts.on_grant` and `bids.on_grant`; `execute` skips every heartbeat
   and keeps the operator-control check, the timer and the deadline; `_recover` cancels the old turn and raises `turn_fence` as for a hold.
   A listener wait (`hold.retry_at`) still parks the run. `_gpu_lease(state)` must give None for the marker.
2. Hub: `_turn_result_for` refuses a chat request without a hold (`chat_durable_no_gpu_hold`), because the hold proved that the request came from
   a real run. Replace that proof: the run must be in `durable_admission_runs`, not ended, with this session and message id. `_generate` must still get the attempt's
   `timeout_sec` and its finalize reserve, which today only come with `gpu_lease`.
3. Deploy order: the model forbids unknown values, so orion-cortex-orch and orion-durable-runs before orion-hub submits. Hub must also accept `chat_max_attempts`
   before durable-runs sends it. Until both are new, a refused submit falls back to live chat.

Built differently from the list above: `run.lane_assigned` is not written (no lane is assigned), a chat request that carries a hold is refused by its
schema, a chat run is admitted only with `lease_scope="call"`, and Hub's sweep no longer looks for a lent GPU (a chat run can not lend one).
durable-runs' turn RPC must treat a chat turn as admitted (`Runner._run_turn`): it used to read that from the hold.

**Test** (`test_chat_run_holds_no_gpu_postgres.py`). With the real scheduler: a round-up holds the chat card, a chat message comes in, and its first model call is granted in the round-up's gap.

## After the code review (2026-12-24)

- **A reply missing from the table.** `save_lost_reply` saves it: the text she was shown, else the text the ended run holds. The
  once-a-minute sweep (`scripts/unanswered_chat.py`) calls it before it marks messages as unanswered. 6 tries, 1 to 16 minutes apart,
  because each send also reaches the other listeners on the chat channel. Then she is told, and it is tried once an hour up to 24 hours. A
  failed read of the run is no try. A restart of Hub starts the count again.
- **orion-durable-runs down after it accepted.** The page gets `turn_service` after 30 s of failed reads, and again when it is back.
- **Stop while the page reconnects.** The page sends the Stop to the old connection at once (this also stops a live-chat turn). If Hub
  does not take it, the page keeps it and sends it on the new connection, after `turns_resumed`, once more after a second if refused. Known gap: a
  page that is refreshed meanwhile forgets it.
