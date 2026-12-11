# Body car Phase 7 — attention spike

- Date: 2026-12-11
- Status: design, for Juniper and Orion review. It touches attention and what Orion may do with the car, so proposal mode applies. No code until Juniper says go.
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
- Rollback: one flag, default off. Off, the hold stays empty and the bind path is the one that ships today.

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

- `held_open_loop_id: str | None = None`
- `held_node_ids: list[str]` default empty. First id is `world:body`. The lease id is the next ref, so one arm is one loop.
- `held_since: datetime | None = None`

Old rows lack these keys and still load. A process running the old model rejects a row that contains them (`extra="forbid"`). The patch that writes the hold and every process that reloads `AttentionBroadcastProjectionV1` ship together.

Also:

- Add `WORLD_BODY_SOURCE_ID = "world:body"` next to the other world ids in `orion/schemas/attention_candidate.py`. The hold uses that constant. The car is not added to `_world_first_external_candidates`.
- Add `orion-substrate-runtime` to `consumer_services` on `orion:physical_body:state`. It reads the newest state. It does not command the car.
- One settings flag, `ATTENTION_WORLD_BODY_ENABLED`, default off.

The worker sets the hold after `broadcast_projection_from_frame`, so the contest cannot clear it. Rules, from session status, lease id, `observed_at`, and whether the read failed:

1. Fresh state and status `live`: set the hold. The loop id is stable for that lease. It does not include a move count or an age.
2. Fresh state and status not `live` (`pending_rc_proof`, `ended`, or missing): clear the hold.
3. Read failed, or the state is stale: keep the current hold if its last good `observed_at` is still inside the unreachable window (60 seconds, the same window the state channel already uses). Past that, clear it. A one-tick blip does not drop the session. A dead Pi does not leave a hold up all afternoon.
4. Publish the hold only after the same lease has been live for 2 ticks. One flicker does not become a loop an act can stamp. This is the same 2-tick idea the contest already uses for a winner. It is not a demand that the car beat chat.

Bind, in `bind_act_to_workspace`:

- Actor `orion-body-runtime`: stamp `held_open_loop_id` when the hold is set, the broadcast row is at most 90 seconds old, and the hold has those 2 ticks. Do not look at `selected_open_loop_id`.
- Actor `hub.chat_reply`: unchanged. It still stamps only when the selected winner is `world:chat`.
- Do not let a chat reply stamp the hold. Do not let a traverse act stamp `world:chat`.

`bind_workspace_winner` stays the rule for the selected slot. The hold is a separate branch, used only by the actor whose map entry is `world:body`.

Do not turn on `ORION_BODY_TRAVERSE_POSTERIOR`. A stamp can exist. An `acted` verdict on `world:body` still cannot, until a real witness grades the close. A chat reply's `acted` verdict stays on the chat loop.

### Metric gate (the "session is live" bit)

1. Provenance: `PhysicalBodyStateV1.orion_session.status`, published by `services/orion-body-runtime/app/body_state.py` on `orion:physical_body:state`.
2. Independence: it is the Pi's lease, not a rewrite of chat rate, play minutes, or a prediction error.
3. Why it measures the claim: the hold is set only while the Pi says a session is live (or a live reading is still inside the 60 second window during a blip). The claim is that one status word, not "the car seems interesting."
4. Live check, before the flag defaults on: one real session sets the hold, talk during that session leaves the hold set, and the hold is empty after the session ends. A state older than 60 seconds clears it. UNVERIFIED until that session is seen. The flag stays off until then.
5. This publisher does not exist yet. The grammar slot does. Do not add a second target id, and do not put this id into the turn-toward contest.
6. Removal is the flag. The grammar line can stay.

## Files likely to touch

The code patch, after this design is accepted:

- `orion/schemas/attention_frame.py` (the three hold fields)
- `orion/schemas/attention_candidate.py` (the id constant)
- `orion/schemas/registry.py` if the projection snapshot test pins the fields
- `services/orion-substrate-runtime/app/worker.py` (read the newest body state, set the hold after the frame)
- `orion/grammar/act_ledger.py` (the body actor reads the hold; the chat actor does not)
- `orion/bus/channels.yaml` (add the consumer)
- the substrate-runtime settings flag and `.env_example`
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

1. Fresh state, status `live`, same lease for 2 ticks: the hold is that lease, and the selected winner is unchanged by it.
2. Fresh state, status `pending_rc_proof`, `ended`, or no session: the hold is empty.
3. A failed or stale read keeps the hold only while the last good reading is inside 60 seconds. Older than that, the hold is empty.
4. On one broadcast, chat is the selected winner and the hold is `world:body`. A chat reply stamps `world:chat`. A traverse act stamps the hold. Neither stamps the other's loop. The traverse act does not write `acted` while the posterior flag is off.
5. The car id does not appear in `_world_first_external_candidates`. `yield_reading_to_chat` is unchanged.
6. Flag off: the hold fields stay empty. Motors are not referenced from the hold or the bind branch.
7. Wiring §7 and parent §18.2 both say exploration is allowed without a meter, and both say unattended drive stays locked.

## Recommended next patch

One patch, flag off: the hold fields, the state read, the bind branch, the channel consumer line, and the tests above. No Hermes rebuild. No Hub rebuild. Turn the flag on only after one live session is seen to set the hold and then clear it. Ship the writer and every process that reloads the projection in the same deploy, because an old model rejects the new keys.

After that flag is on, the following patch is the one that was deferred here: long jobs let go of the GPU while a session is live, and pick up at the next real boundary. The roaming loop waits until something can measure a place.
