# Body car Phase 7 — attention spike

- Date: 2026-12-11
- Status: Juniper said go on 2026-12-12, and the same day said the hold ships turned on, so no later pull request is required to enable it. The go-closer loop stays out. The speech bridge is a different design and is not this patch. A live session that sets the hold and clears it is still UNVERIFIED. The broadcast log may still be stopped (issue #5004). The hold is on the next row that loop writes.
- Parent: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` §9, §18.2, §21 Phase 7, open decision #9.
- Depends on: Phase 6 command mode (PR #4964 merged). The live "move reports completed" check is still open (issue #4932) and is not this spike.
- Tickets: issue #4767 (`world:body` has no publisher). Issue #4448 is the old battery allowance; Juniper replaced it on 2026-12-11.

## Arsonist summary

The grammar already says a car act answers a target called `world:body`. Nothing ever publishes that target, so the link never fires.

The contest already picks one thing to turn toward. That one slot is the right shape for a surprise: her latest message, a sight, a game. It is the wrong shape for a car session. A session lasts while she is there. Talk during that session is not a rival for the same slot. If the session has to win the contest, her conversation loses the slot. If chat wins, the move has nowhere to stamp. One of them is erased either way. Juniper pushed on this on 2026-12-11: both stay.

This spike does not put the car into that contest. It adds a hold beside the winner. While the Pi says the session is live, the broadcast carries `world:body` as the held loop for that lease. Chat still wins the turn-toward slot when she is talking, and a chat reply still stamps `world:chat`. A move stamps the hold. Same moment, two loops. Talk does not clear the session. The session ending clears the hold.

Attention never starts or stops a motor.

The roaming loop (notice, go closer, hold, look) stays out. The car cannot measure "closer."

Battery: Juniper said on 2026-12-11 that this car will never have a meter. `not_fitted` stays. Exploration is no longer blocked for lack of a reading. Watt-hours are not estimated from motor commands. Unattended drive stays locked. She still has to be at the car.

### What changes, and what does not

- Capability: Orion can keep a live car session while also talking. A move stamps the session. A reply stamps the conversation. Orion still moves only inside a session she armed, one small move at a time.
- Data: the published body state (`orion_session` on `orion:physical_body:state`), copied onto the attention broadcast as an optional hold. No new table. No camera frames. No chat text.
- Privacy: the hold carries the lease id and the status word. It does not carry what anyone said.
- Trace: a live session sets the hold; an ended session clears it; a traverse act stamps the hold; a chat reply in the same window still stamps `world:chat` when chat won the turn-toward slot.
- Dangerous failure: a hold that never clears after the session ends, or a chat reply that starts stamping the car loop and stops stamping `world:chat`. Losing the broadcast must not refuse or command motion.
- Rollback: one flag, `ATTENTION_WORLD_BODY_ENABLED`. It ships on. Off, the written row omits the three hold keys and a car act finds no hold to stamp.

## Current architecture

Facts from code, 2026-12-11 (main at `5bf8313277`).

- **One slot.** `AttentionBroadcastProjectionV1` has one `selected_open_loop_id`. `attended_node_ids` is that loop's refs only (`broadcast_projection_from_frame` in `orion/substrate/attention_broadcast.py`). A goal loop can take that same slot away from the ranking. There is no second subject on the broadcast today.
- **The bind uses that one slot.** `ACT_ANSWERS_WORKSPACE_REFS["orion-body-runtime"]` is `("world:body",)` in `orion/grammar/act_ledger.py`. `bind_workspace_winner` stamps an act only when the selected winner's first bindable ref is in the actor's list, the broadcast is at most 90 seconds old, and it has been selected for at least 2 ticks (`orion/autonomy/self_shed.py`). A chat winner does not stamp a car act. A car winner would not stamp a chat reply. Nothing publishes `world:body` (issue #4767).
- **The contest.** World sources are external candidates in `orion/attention/world_first.py`. Chat, reading, and play are built there and fed from `services/orion-substrate-runtime/app/worker.py` `_world_first_external_candidates`. `yield_reading_to_chat` drops reading and play when chat is eligible. Chat itself never yields. That rule stays. The car does not join it.
- **A car act does not claim it acted.** `act_may_answer_loop` refuses an `acted` verdict on a traverse close while the posterior flag is off, and it refuses the motor-echo close even when the flag is on. Only a graded `motion_witnessed` close may write that verdict. The flag ships off.
- **The session is already on the bus.** `orion-body-runtime` publishes `PhysicalBodyStateV1` on `orion:physical_body:state`, including `orion_session` (`lease_id`, `status` `pending_rc_proof` / `live` / `ended`). Hub and sql-writer consume it. Substrate-runtime does not. Silence after 12 seconds is stale, after 60 seconds unreachable (`channels.yaml` on that channel).
- **Battery.** Wiring §7 says `not_fitted`. The 2026-12-06 text blocked Phase 7 exploration. Juniper overrode that on 2026-12-11. The override is written in the wiring doc and in the parent §18.2 in this same change.
- **What Phase 7 is not ready to do.** No wheel sensors, no map. A goal like "go to the door" still has nothing to measure. That cut was Phase 6 and it stands.

## Missing questions

None. Talk and the session are two jobs, and this spike keeps both.

## Proposed schema / API changes

No new bus channel and no new table. One optional object on the broadcast projection, which already exists.

`AttentionBroadcastProjectionV1` (`orion/schemas/attention_frame.py`) gains:

- `held_open_loop_id: str | None = None`. The value is `open_loop_id("world:body " + lease_id)` from `orion/substrate/attention/scoring.py`, so it looks like every other loop id (`open-loop-<hash>`). The hash input is the lease id, not a move count and not an age. One arm is one loop.
- `held_node_ids: list[str]` default empty. First id is `world:body`. The lease id is the next ref.
- `held_since: datetime | None = None`. This is the state's `observed_at`. It is a timestamp, not a tick count.

Old rows lack these keys and still load. The projection model is `extra="forbid"`. Three running readers validate it, not one:

- `services/orion-substrate-runtime/app/store.py` `load_attention_broadcast` reloads the row it just wrote.
- `orion/hub/association.py` `_parse_broadcast` runs `model_validate` on the stored row. `build_hub_association_bundle` catches that error (`association.py` around the read), logs it at debug, and continues the turn with `broadcast=None` and `broadcast_stale=True`. The turn does not crash. Hub silently loses the real broadcast, including the chat winner.
- `services/orion-thought/app/bus_listener.py` validates `StanceReactRequestV1`, and that request nests the same projection. A new key fails the nested model. The handler logs `stance_react error` and publishes a failure thought. The chat turn fails out loud.

The act path does not validate the model. It reads five keys by hand in `_BROADCAST_AT_SQL` (`orion/grammar/act_ledger.py`) and would ignore the new ones. The later patch adds those keys to that query.

While the flag is off, the writer omits the three keys. A null value still counts as a present key, and `extra="forbid"` rejects it. Substrate-runtime can be deployed alone only because the keys are absent. Before the flag turns on, `orion-hub` and `orion-thought` are already running the new model. Shipping the writer first, with the keys present, trips the Hub catch or the thought failure.

Also:

- Add `WORLD_BODY_SOURCE_ID = "world:body"` next to the other world ids in `orion/schemas/attention_candidate.py`. The hold uses that constant. The car is not added to `_world_first_external_candidates`.
- Add `orion-substrate-runtime` to `consumer_services` on `orion:physical_body:state`. It reads the newest state. It does not command the car.
- Two settings. `ATTENTION_WORLD_BODY_ENABLED` ships on (Juniper, 2026-12-12). Set it false to omit the three keys. `ATTENTION_WORLD_BODY_STAMP_MAX_AGE_SEC`, default 360. The 360 is a stored ceiling, not a median read at bind time. Issue #3456 measured the gap between broadcast rows at 37 seconds, then 117, then 138, clustering near 45, 92, 137, and 182 seconds. The gap is the graph reload plus the 30 second sleep. 360 covers that slowest documented cluster and still refuses a row from a log that has been dead for hours. A bind does not compute a median. A median over a stalled log would widen with the stall.

The worker reads the newest `PhysicalBodyStateV1` on `orion:physical_body:state`. It does not read `embodied_body_event`. That table's `session_opened` is the Uno serial session. Its `session_ended` is the lease end (`detail.lease_id`). Heartbeats are not stored, and `detail` does not carry `orion_session.status`. A count of those kinds cannot say whether the lease is live.

The worker sets the hold after `broadcast_projection_from_frame`, so the contest cannot clear it. It does not append a loop onto `frame.open_loops`. `OpenLoopV1` requires a description and defaults salience, combined salience, novelty, askability, and top-down bias to 0.0. These readers walk that list:

- `coalition_ids_from_association` in `orion/thought/coalition.py` puts every loop id into the turn's coalition.
- `orion/thought/stance_react.py` publishes those ids into the stance pass.
- `orion/substrate/attention_self_model.py` counts the loops and takes the max top-down bias.
- `orion/memory/retrieval_intent.py` treats any loop as retrieval intent `open_loop`.
- `orion/memory/crystallization/active_packet.py` copies the list into a memory packet.
- `_LOOP_SALIENCE_SQL` in `orion/grammar/act_ledger.py` and `load_loop_salience` in `orion/autonomy/world_settlement_store.py` read `salience` off the list.

A bare append would hand all of them a fake 0.0 loop. The hold lives only on the three new fields.

Rules:

1. State `observed_at` inside 12 seconds and status `live`: set the hold.
2. State fresh and status not `live` (`pending_rc_proof`, `ended`, or missing): clear the hold. A stored `session_ended` row is not the clear. The next fresh state is.
3. Read failed, or the state is older than 12 seconds: keep the hold only while `held_since` is inside 60 seconds. Past that, clear it. There is no tick counter. Substrate-runtime restarting does not keep a count, and it does not need one. The next state message sets the hold again if the lease is still live. This 60 seconds is how long the worker keeps a hold through a missed reading. It is not the stamp window.

Bind, in `bind_act_to_workspace`:

- Actor `orion-body-runtime`: read the newest broadcast row. Stamp only if that row has a hold and its `generated_at` is inside `ATTENTION_WORLD_BODY_STAMP_MAX_AGE_SEC` of the act's open. When the move's action row names a session, that session must be the hold's lease. A move in a new session does not stamp the previous session's loop. Do not skip a newer empty row to find an older hold. That walk would let a dead lease stamp a later move. Do not use the 90 second window and do not use `dwell_ticks`. Those belong to the contest winner. Do not stamp from `held_since`. Do not compute a median at bind time. Do not look at `selected_open_loop_id`.
- Actor `hub.chat_reply`: unchanged. It still uses the 90 second window and stamps only when the selected winner is `world:chat`.
- Do not let a chat reply stamp the hold. Do not let a traverse act stamp `world:chat`.

`bind_workspace_winner` stays the rule for the selected slot. The hold is a separate branch, used only by the actor whose map entry is `world:body`.

Do not turn on `ORION_BODY_TRAVERSE_POSTERIOR`. A stamp can exist. An `acted` verdict on `world:body` still cannot, until a real witness grades the close. There is no salience on the hold, and this spike does not invent one. `write_orion_loop_outcome` looks salience up in `frame.open_loops`. A traverse close whose loop id is missing there does not write a row, even after the posterior flag is on. A missed lookup must not be stored as salience 0.0. The posterior patch does not inherit the chat reply's 90 second window or its dwell rule. The car stamp stays the newest row inside `ATTENTION_WORLD_BODY_STAMP_MAX_AGE_SEC`. That patch has to make the lookup return a real salience before a traverse close can write `acted`. A chat reply's `acted` verdict stays on the chat loop.

The hold cannot be seen on a broadcast row until the log is writing again (issue #5004). Juniper said on 2026-12-12 to ship the flag on in this patch anyway. These three checks are what a person looks at after deploy. They are not a second pull request.

1. The newest row is younger than `ATTENTION_WORLD_BODY_STAMP_MAX_AGE_SEC`. A log stopped for hours fails this. The window does not grow to fit the stop.
2. Over a moving hour, the median gap between rows, ignoring any gap longer than 10 minutes, is at most that same setting. If the reload has gotten slower than the stored ceiling, say so. Do not raise the setting to make this pass.
3. One live session sets the hold and clears it.

Issue #5004's fix is not a person restarting the container. Both dead loops are one `asyncio.to_thread` call, and nothing starts the task again if that call never returns. The fix times the call out so the loop logs and schedules the next tick, and the worker starts the task again if it has exited. A restart that only makes lines appear does not close the issue. Shipping the flag on does not restart that loop. The hold is on the next row the loop writes.

### Metric gate (the "session is live" bit)

1. Provenance: `PhysicalBodyStateV1.orion_session.status`, published by `services/orion-body-runtime/app/body_state.py` on `orion:physical_body:state`.
2. Independence: it is the Pi's lease, not a rewrite of chat rate, play minutes, or a prediction error.
3. Why it measures the claim: the hold is set only while the Pi says a session is live (or a live reading is still inside the 60 second window during a blip). The claim is that one status word, not "the car seems interesting."
4. Live check: one real session sets the hold, talk during that session leaves the hold set, and the hold is empty after the session ends. A state older than 60 seconds clears it. UNVERIFIED until that session is seen. Juniper said to ship the flag on before that session (2026-12-12).
5. The state channel already exists. The hold on the broadcast does not. Do not add a second target id, and do not put this id into the turn-toward contest. Adding `orion-substrate-runtime` to `consumer_services` is the catalog line. `scripts/platform_audits/audit_channels.py` only checks that the catalog keys are present. The patch still has to subscribe.
6. Removal is the flag. The grammar line can stay.

## Files likely to touch

The code patch, after this design is accepted:

- `orion/schemas/attention_frame.py` (the three hold fields)
- `orion/schemas/attention_candidate.py` (the id constant)
- `orion/schemas/registry.py` if the projection snapshot test pins the fields
- `services/orion-substrate-runtime/app/worker.py` (read the newest body state, set the hold after the frame)
- `services/orion-body-runtime/app/body_state.py` (one line: the battery leaf reason still says "issue #4448 allowance"; cite the 2026-12-11 decision)
- `orion/grammar/act_ledger.py` (`_BROADCAST_AT_SQL` returns the hold keys; the body actor reads them; the chat actor does not)
- `orion/bus/channels.yaml` (add the consumer)
- the substrate-runtime settings flag, the stamp-age setting, and `.env_example`
- tests for the hold rules and for one broadcast where a chat reply stamps `world:chat` and a traverse act stamps `world:body`

This design change already edits:

- `docs/hardware/orion-body-wiring.md` §7
- `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` §18.2

## Non-goals

- Putting `world:body` into the turn-toward contest, or making it yield to chat. That is the design this spike rejects.
- The notice / go-closer / look loop. Nothing measures a place. The hold is the armed session, not a destination.
- An `embodied_episode` table. The loop id is the session handle. A table with no reader is a label pile.
- GPU yielding while the car moves. That is a later Phase 7 patch, after a live session has set this hold and cleared it.
- Retargeting speech that is not a chat reply. A reply during a session keeps stamping `world:chat`. Other speech is unchanged.
- Turning on posterior learning, or writing `acted` on `world:body`.
- A path from attention into the motor gate. If this contest is down, the car still obeys the lease, the remote control, and the stop rules.
- Unattended drive. No meter does not mean Orion drives alone.
- Estimating watt-hours from speed.
- Hub arm button, E-stop hardware, witness calibration.

## Acceptance checks

1. Fresh state, status `live`: the hold's loop id is `open_loop_id` of that lease, `held_since` is the state's `observed_at`, and the selected winner is unchanged. The id is not added to `frame.open_loops`.
2. Fresh state, status `pending_rc_proof`, `ended`, or no session: the hold is empty.
3. A failed or stale read keeps the hold only while `held_since` is inside 60 seconds. Older than that, the hold is empty. No tick counter is consulted.
4. On one broadcast, chat is the selected winner and the hold is set. A chat reply stamps `world:chat` through the existing 90 second path. A traverse act stamps the hold only from the newest row, and only when that row has a hold and its `generated_at` is inside `ATTENTION_WORLD_BODY_STAMP_MAX_AGE_SEC`. A newer row with an empty hold does not fall through to an older hold. It does not use `held_since`, `dwell_ticks`, a median, or the 90 second cutoff. Neither stamps the other's loop. The traverse act does not write `acted` while the posterior flag is off. `frame.open_loops` is unchanged by the hold.
5. The car id does not appear in `_world_first_external_candidates`. `yield_reading_to_chat` is unchanged.
6. Flag off: the written row omits the three hold keys. Motors are not referenced from the hold or the bind branch. An old Hub and an old thought still validate the row.
7. Wiring §7 and parent §18.2 both say exploration is allowed without a meter, and both say unattended drive stays locked.

## Recommended next patch

This patch ships the hold with the flag on. The fields, the bus read, the bind query, the channel consumer line, the stamp-age setting, the tests above, and the battery leaf reason in `body_state.py`. The reason string and the speaker leaf show on the live car only after a later body-runtime deploy. Rebuild `orion-hub` from this commit with `orion-substrate-runtime`. Hub accepts the three keys on the stored row and drops them on the message it sends to thought, so an older thought does not fail the turn. Rebuild `orion-sql-writer` so a car act can stamp the hold. An older Hub that has not been rebuilt drops the broadcast for that turn and lets the turn continue. Issue #5004's timeout fix is not this patch.

The GPU yield shipped in `docs/superpowers/specs/2026-12-18-body-session-gpu-yield.md`: long jobs let go of the GPU while a session is live, and pick up when the session ends. The roaming loop still waits until something can measure a place.
