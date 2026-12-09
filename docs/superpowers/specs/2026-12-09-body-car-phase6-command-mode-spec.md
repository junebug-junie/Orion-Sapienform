# Body car Phase 6 — Orion asks for one move (Cortex command mode)

- Date: 2026-12-09
- Status: design, for Juniper and Orion review. It adds autonomy-adjacent action (Orion moves its body), so proposal mode applies (CLAUDE.md section 0A). No code until Juniper says go.
- Parent: \`docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md\` sections 5, 6, 10.3, 11, 13, 16, 20.1, 20.3, 21 (Phase 5 and 6), 23, 24. Its locks stand. This doc turns Phase 6 into one build and folds the first slice of Phase 5 into it.
- Siblings: \`2026-12-08-body-car-phase3-perception-spec.md\` (camera ring, motion witness), \`2026-12-08-body-car-phase4-experience-spec.md\` (tables, durable ack, traverse grammar). Both are built and live since PR #4763.
- Open blockers named here: issue #4744 (witness uncalibrated), issue #4791 (ring covers about 2 s), issue #4449 (no E_STOP latch), issue #4767 (\`world:body\` has no publisher), issue #4768 (no fresh look). Related: issue #4511 (operator name not verified), issue #4790 and issue #4799 (camera leaf flips).

## Arsonist summary

Today Orion can see its car (\`skills.body.inspect.v1\`) but cannot move it. The runtime refuses every Orion-source request with \`no_orion_lease\`, because no lease exists.

Phase 6 lets Orion ask for **one small move at a time**, only while Juniper is at the car and has said so. In order:

1. **Juniper arms a session at the car.** One command on Hermes. The runtime mints a short lease (15 min, 10 moves). The lease goes live only after the runtime sees the RC transmitter take over and let go once. That proves the human stop works right now.
2. **Orion asks through Cortex.** A new verb, \`skills.body.traverse.v1\`, takes a direction, an effort word and a duration. No motor numbers come from a model. The verb reads Orion's now, checks the lease, and sends one typed request on a new bus channel.
3. **The Pi decides and acts.** The runtime runs its existing gate, translates the request through a fixed table into one bounded motor command (at most 1 s), opens the grammar acts, and reports the outcome.
4. **Orion sees the result.** The camera witness compares a before frame and an after frame. Until the witness is calibrated (issue #4744) it says "uncalibrated" and \`motion_observed\` stays NULL. Orion's first move does not wait for that.
5. **Every record settles.** \`embodied_action\` row, \`act:traverse\` open and resolver close, and a Temporal Self \`embodied_action\` item under organ \`physical_body\`. Then the verb records which now items it used.

RC always wins. The firmware already drops a Pi command the moment the RC sticks move (\`orion_body_proto.h\` \`step()\`), and the runtime already closes the command as \`interrupted_manual_takeover\`. Phase 6 adds: a takeover also ends the session.

**Phase 5 folded in (Juniper's direction).** The same armed sessions record Juniper's RC drives as demonstrations: what the Uno applied, sample by sample, plus a witness pair and an optional label Juniper gives at drive time. These are the labeled pairs issue #4744 needs. Training a model on them stays out (Phase 5's offline half and Phase 8). Orion's first move uses a fixed table, not a trained model.

What we cut:
- **\`embodiment.stop\` verb.** Every move ends by itself within 1 s (firmware TTL), and RC is the human stop. A stop verb would race a command that is already over.
- **Goal-seeking ("go to the door").** No encoders, no odometry, no map. A goal Orion cannot measure is a keyword cathedral.
- **Autonomous origins.** Only a chat turn may call the verb in Phase 6 (decision D6).
- **\`embodied_episode\`.** A session is not an episode yet. It arrives with Phase 7 missions.

## Current architecture

Facts from code, 2026-12-09 (main at efd58164e7).

- **Runtime (Hermes).** \`services/orion-body-runtime/app/runtime.py\`. Single owner of the Uno port. Requests arrive only on the local control socket (\`_handle_request\`, op \`nudge\`, always \`source="attended_operator"\`). No bus input for motion.
- **Gate.** \`app/motion_gate.py admit()\`. Orion source needs \`dedupe_known\` (else \`dedupe_store_blank_network_down\` / \`dedupe_authority_unavailable\`) and \`orion_lease_id\` (else \`no_orion_lease\`). Then link, telemetry < 0.5 s, not E_STOP, not RC, no fault, not busy, range.
- **Range.** \`app/serial_protocol.py\`: \`MAX_SPEED = 120\`, \`MAX_TTL_MS = 1000\`. Firmware enforces the same. \`PhysicalBodyCommandV1.ttl_ms\` is 100..1000.
- **Request contract.** \`PhysicalBodyActionRequestV1\` (\`orion/schemas/physical_body.py:233\`) is registered (\`orion/schemas/registry.py:2181\`) but has no channel, no producer, no consumer. Fields: skill, goal_ref, max_speed, timeout_ms (up to 60 s), stop_conditions, source_controller. \`extra="forbid"\`.
- **Arbitration.** \`orion/embodiment/physical_body_control.py\`: precedence table with \`RC_TEACH\`, \`RC_CONTROL\`, \`ORION_COMMAND\` already present. \`orion_may_issue_command\` is defined; the runtime does not call it for Orion yet.
- **RC visibility.** Uno telemetry \`t mode=rc steer=.. throttle=.. left=.. right=..\` reports the applied RC output. The runtime reads it (\`runtime.py:221\`) but stores only the \`control_changed\` event. The Phase 4 spec's line "RC wheel commands never reach the Pi" is wrong for telemetry: the applied output does reach the Pi. Telemetry rate during RC is UNVERIFIED live.
- **Outcome + witness.** Terminal outcome carries \`motion_observed\`, \`witness_reason\` (\`witnessed\` / \`uncalibrated\` / \`late_pair\` / \`device_down\` / \`policy_off\` / \`gate_refused\`). Retina ring is 3 s (\`RETINA_BODY_RING_SECONDS=3.0\`); \`ORION_BODY_WITNESS_MIN_STRENGTH\` is empty, so every pair reads \`uncalibrated\`.
- **Storage.** sql-writer stores \`embodied_action\` / \`embodied_body_event\`, acks on \`orion:physical_body:stored\`.
- **Grammar.** \`orion/grammar/body_acts.py\`: \`build_traverse_act\` (actor \`orion-body-runtime\`, key = action_id, signal \`motor_applied\`; second act keyed \`<action_id>:motion_witnessed\`), \`TRAVERSE_HORIZON_SEC = 120\` provisional, grading in \`resolve_due_acts\`. \`ORION_BODY_TRAVERSE_POSTERIOR\` off (SHADOW lock). Nothing opens a traverse act live yet. \`body_acts.py\` imports sqlalchemy at the top; the runtime's \`requirements.txt\` has only pydantic and redis.
- **Workspace.** \`ACT_ANSWERS_WORKSPACE_REFS["orion-body-runtime"] = ("world:body",)\`; nothing publishes \`world:body\` (issue #4767).
- **Temporal Self.** Organ \`physical_body\` emits \`embodied_action\`, \`embodied_body_event\`; \`reads_now: null\` with the exemption "Cortex-side reader ships in Phase 6". \`record_use\` is in \`orion/temporal_self/now.py:597\`, served by durable-runs (\`app/main.py:1529\`).
- **Cortex skills.** \`skills.body.inspect.v1\` reads Hub \`GET /api/physical-body/state\`. \`orion/cognition/skills_manifest.py\` sorts skills into families and risk classes; an unlisted skill defaults to \`read_only\`, and the daily selector offers read-only skills as probes. A move skill must be listed in \`ACTUATING_SKILL_MARKERS\`, or it would be offered as a probe.
- **Family.** \`embodiment.active\` exists, priority \`interactive\` (Phase 4 D2).

## Design

### 6.1 The session lease (consent and presence)

Orion may move only inside a session Juniper opens at the car.

- **Arm.** On Hermes: \`./attended_session.sh --i-am-present --minutes 15 --moves 10\`. Defaults and caps: 15 min (max 30), 10 moves (max 20). The script calls a new control-socket op \`arm\`.
- **RC proof.** After \`arm\`, the lease is \`pending_rc_proof\`. It goes live only when telemetry shows \`mode=rc\` and then \`mode=stop\` within 60 s. Juniper wiggles the sticks once. No wiggle in 60 s: the arm fails with \`rc_proof_missing\`. This checks, every session, that the human stop reaches the motors.
- **Lease id.** Minted on the Pi: \`session:<who>:<uuid>\`. Kept in memory and in the SQLite store. Published on state as a new \`orion_session\` block: \`{lease_id, who, armed_at, live_at, expires_at, moves_used, moves_max, ended_reason}\`.
- **End.** The lease ends on any of: \`--end\`, expiry, moves used up, **any RC takeover** (D2), E_STOP, link loss, Uno session change, runtime restart. An ended lease never revives. A new session needs a new arm.
- **Why this also settles dedupe.** The lock says a blank Pi store without Postgres must refuse Orion motion. The lease is minted on the Pi after the store exists, and every Orion request must carry the live lease id. A request formed before a wipe, a reboot or an earlier session carries a lease id the Pi does not hold, so it is refused. With this, \`dedupe_authority_unavailable\` is replaced by \`lease_unknown\`. The action_id check stays as is.
- **Presence is claimed, not proven.** \`--i-am-present\` and \`who\` are self-declared (issue #4511). The RC proof shows a working transmitter was near the car one minute earlier. It does not show who holds it.

### 6.2 The verb: \`skills.body.traverse.v1\`

Input (the model fills only these):

| field | values | notes |
|---|---|---|
| \`motion\` | \`forward\` / \`back\` / \`spin_left\` / \`spin_right\` | no free steering |
| \`effort\` | \`low\` / \`medium\` | \`medium\` refused until the witness is calibrated (D3) |
| \`duration_ms\` | 200..1000 | the firmware TTL cap; never longer |
| \`why\` | text, 1..280 chars | Orion's reason in its own words; stored, shown in the now label |

Not accepted from the model: speeds, ttl, lease id, action_id, body id.

Steps, all in cortex-exec, no model call:

1. **Origin check.** Refuse unless the plan's origin is a chat turn (D6). Daily selector, endogenous runtime and autonomy origins get \`origin_not_allowed\`. The skill is listed in \`ACTUATING_SKILL_MARKERS\` with \`requires_execute_opt_in=True\`, so no selector offers it as a probe.
2. **Read body state.** Hub \`GET /api/physical-body/state\` (same call as inspect). Refuse \`no_session\` unless \`orion_session\` is live, unexpired, has moves left, and the state is \`live\` (12 s).
3. **Read the now.** \`orion/embodiment/physical_now.py\` calls durable-runs \`GET /temporal-self/now\` as reader organ \`physical_body\`. It refuses \`recent_body_trouble\` if the now holds a \`physical_body\` item from this session that is a takeover, a safety stop or a \`link_lost\`. That is the use: the now changes what the body does.
4. **Build and send.** Fresh \`action_id = orion-<uuid>\`, \`correlation_id\` from the turn. Publish one \`PhysicalBodyActionRequestV1\` on \`orion:physical_body:action_request\`.
5. **Wait for the outcome.** Listen on \`orion:physical_body:outcome\` for that action_id, up to \`duration_ms + 5 s\`, then 2 s more for the witness fields. Return the terminal status, reason, \`witness_reason\`, \`motion_observed\` and frame sha256s. No outcome in time: return \`outcome_unknown\`. **Unknown is not success, and the verb never retries.** A second move needs a new model choice and a new action_id.
6. **Record use.** \`record_use(shown_id, reader_organ="physical_body", cites=<the body items step 3 checked>)\`. Empty cites are recorded as uncited, not skipped.

Verb YAML: \`side_effect_level: low\` (house scale has no higher value in use; the manifest's actuating class carries the risk), \`requires_gpu: false\`, \`timeout_ms: 15000\`, physiology family \`embodiment.active\`.

**Cortex routing gate.** The verb makes no model call. The choice to move is made by the model inside an existing cortex turn. No entry in \`config/integration/cortex_routing.yaml\`.

### 6.3 The Pi: admit, translate, act

New: the runtime subscribes to \`orion:physical_body:action_request\` (same Redis client as the ack listener; the listener thread only queues, the control loop decides).

Admission, in this order (all reasons are typed and stored):
1. Schema valid, \`body_id\` matches, \`requested_at\` within 5 s of the Pi clock (\`request_stale\`).
2. \`orion_session_id\` equals the live lease (\`lease_unknown\` / \`lease_expired\` / \`lease_moves_used\`). Min gap 3 s since the last Orion move ended (\`too_soon\`).
3. \`effort=medium\` while the witness is uncalibrated: \`effort_not_allowed\`.
4. Then the existing \`admit()\` gate unchanged: link, telemetry, E_STOP, RC, fault, busy, range.

Translation table (in \`app/motion_table.py\`, pinned by a test; the only place speeds come from):

| motion | low | medium |
|---|---|---|
| forward | (40, 40) | (60, 60) |
| back | (-40, -40) | (-60, -60) |
| spin_left | (-40, 40) | (-60, 60) |
| spin_right | (40, -40) | (60, -60) |

\`ttl_ms = duration_ms\`. 40 is the speed of every attended nudge so far. 60 is half the firmware cap. Nothing in the table reaches 120.

**Acts.** For every request that passes step 1 and 2 (it is a real Orion request for this session), the runtime builds both traverse acts with \`build_traverse_act\` (actor \`orion-body-runtime\`, key = action_id, locked) and puts them in the first outcome row (\`accepted\` or \`rejected\`) as a new field \`traverse_acts: list[ActV1]\`. sql-writer opens them in the same transaction that stores the outcome. So the act open rides the existing durable ack: no second outbox path, no grammar row without its action row. The close is the existing resolver (\`resolve_due_acts\` reading \`embodied_action\`).

A request refused at step 1 or 2 gets a \`rejected\` outcome row with source \`orion\` and no act: there was no admitted goal, only a bad or stale message.

**Grading fix.** A refusal with \`rc_owns_motors\` or \`estop_latched\` means the human held the body. Today \`body_act_outcome\` grades every \`rejected\` as 0. Phase 6 censors these two reasons (void note), like a takeover. A busy, stale or range refusal stays 0.

**Split for the runtime.** \`build_traverse_act\` moves to a new pure module \`orion/grammar/body_act_build.py\` (pydantic only; \`acts.py\` imports no SQL). \`body_acts.py\` re-exports it. The runtime image does not gain sqlalchemy.

### 6.4 RC demonstrations (Phase 5, first slice)

Inside an armed session only:

- When telemetry enters \`mode=rc\`, the runtime opens a demonstration: action_id \`rc-<lease>-<n>\`, source \`rc\`, mode \`RC_TEACH\` on state (the precedence table already has it).
- Each telemetry line while \`mode=rc\` appends \`[t_ms, left, right]\` to an in-memory trace. Cap 30 s (about 300 samples at 10 Hz; the real rate is checked live, acceptance check 9). Over the cap: the trace is cut and the row says \`trace_truncated\`.
- When telemetry leaves \`mode=rc\`, the runtime writes one terminal outcome: status \`completed\`, reason \`rc_demonstration\`, \`applied_trace\`, and asks Retina for the witness pair (applied_at = first rc sample, ended_at = last).
- **The arm-time RC proof wiggle is also a demonstration**, usually wheels up. That is fine: it is labeled by what Juniper says, not by guess.
- **Label.** \`./attended_session.sh --label moved|not_moved|confounder:<person|lamp|door>\` sets the label for the next demonstration or nudge. The label rides the outcome as \`human_label\` with \`label_by=<who>\`. No label: NULL. Orion never infers a label (parent section 14).
- An RC drive takeover during an Orion move still ends the session (6.1). The takeover drive itself is recorded as a demonstration, because the ring and telemetry are already running.

A demonstration is Juniper's act. It opens no grammar act, touches no posterior, and gets no Temporal Self item unless it is consequential by the Phase 4 rule.

**Ring length (issue #4791).** A demonstration is often longer than 2 s, so the 3 s ring would make most pairs \`late_pair\`. Phase 6 adds Retina \`POST /witness/pin {action_id, at}\`: the runtime calls it when a command is applied or RC starts, and Retina keeps that one before frame aside until the witness call or 60 s. Plus a SQL view \`embodied_witness_reason_counts\` (by day, source, witness_reason) granted to \`orion_readonly\`, so the \`late_pair\` rate is visible.

**Calibration (issue #4744).** Two or three sessions give the ≥30 labeled pairs. A script \`scripts/body_witness_calibrate.py\` reads \`embodied_action\` rows with a \`human_label\` and both frame sha256s, recomputes peak shift and strength, prints the per-pair table, and proposes \`ORION_BODY_WITNESS_MIN_STRENGTH\`. Juniper sets it. Then Orion's moves get \`witnessed\`.

### 6.5 What settles each record

| record | opened by | settled by | if the Pi dies mid-move |
|---|---|---|---|
| \`embodied_action\` row (Orion move) | first outcome, sql-writer upsert | terminal outcome + durable ack | outbox replays on reconnect; firmware TTL already stopped the wheels |
| \`act:traverse\` motor_applied | sql-writer, from \`traverse_acts\` in the first outcome | \`resolve_due_acts\` from the row; 120 s horizon | censored (\`body_link_lost\` / \`body_no_row\`), never a graded 0 |
| \`act:traverse\` motion_witnessed | same | resolver; NULL witness at horizon is censored | censored |
| Temporal Self \`embodied_action\` | durable-runs adapter | already settled once the row is terminal | appears when the replayed row lands |
| now use | verb step 3 | \`record_use\` in verb step 6 | verb timed out: \`record_use\` still runs with \`outcome_unknown\` |
| demonstration row | RC entry | RC exit | link loss: \`failed\` with \`serial_disconnect\`, partial trace kept |
| session | \`arm\` | end reason on state, plus one \`embodied_body_event\` kind \`session_ended\` | runtime restart ends it (\`runtime_restart\`) |

**Temporal Self rule change.** The Phase 4 filter drops a completed drive with \`motion_observed\` NULL from the now. For an **Orion-source** action, every terminal row is consequential: it is Orion's own act, and at most 10 per session cannot crowd the now (\`build_now\` caps an organ at 2 of 12). The label stays honest: "I asked to move forward, low, 0.5 s (why: ...): Uno applied it; motion not observed, witness uncalibrated". Decision D4.

**Workspace binding (issue #4767).** Nothing publishes \`world:body\`, so the binding never fires. Phase 6 does not fake a broadcast. The acts close with no workspace binding, and the acceptance checks say so. The attention bridge is Phase 7 (parent open decision #9). This relaxes the parent's line "do not ship attended-movement claims that cannot stamp a workspace winner". Decision D5.

**Fresh look (issue #4768).** Not needed for Phase 6: Orion sees the outcome through the witness pair, whose frames the verb returns. \`body.inspect look=true\` stays "latest frame, not fresh".

## Proposal-mode block

- **Capability that changes.** Orion can move its body: one move of at most 1 s at speed 40 (60 after calibration), only during a session Juniper arms at the car. Juniper's RC drives in those sessions become stored demonstrations.
- **Data touched.** \`embodied_action\` gains columns (\`why\`, \`orion_session_id\`, \`human_label\`, \`label_by\`, \`applied_trace\`); \`embodied_body_event\` gains kind \`session_ended\`; \`grammar_acts\` gets traverse acts; \`temporal_self_event\` gets Orion-source \`embodied_action\` items; \`now_use\` rows from \`physical_body\`. Witness frames stay in percept-store (1 h retention); only sha256 is stored in SQL. No audio.
- **Privacy boundary.** None between Juniper and Orion (standing rule). Frames show the room near the floor; they follow the existing percept-store retention. The operator name is self-declared (issue #4511).
- **Trace that proves it worked.** One correlation id links: the cortex turn's verb call, the \`orion:physical_body:action_request\` message, the Hermes log line \`motion admitted action_id=orion-...\`, the \`embodied_action\` row with \`source='orion'\`, two \`grammar_acts\` rows with actor \`orion-body-runtime\` (opened and closed), a \`temporal_self_event\` of kind \`embodied_action\` visible in \`GET /temporal-self/now\` under \`physical_body\`, and a \`now_use\` row with reader \`physical_body\`.
- **Dangerous failure modes.**
  1. The car moves with nobody able to stop it. Guards: armed session, RC proof every session, 1 s TTL in firmware, Uno watchdog, low speed. Residual: no E_STOP latch (issue #4449); if the transmitter dies mid-session, a move still ends in at most 1 s, and the lease ends on the next RC loss only if RC was active.
  2. A lost reply makes Orion ask again and move twice. Guards: the verb never retries; 3 s gap; move budget; \`outcome_unknown\` is reported as unknown.
  3. A move is read as success with no evidence. Guards: \`motor_applied\` is named as the Uno echo, never motion; \`motion_observed\` NULL until calibrated; SHADOW posterior.
  4. A non-chat caller (daily selector, autonomy) moves the car. Guards: origin check, \`ACTUATING_SKILL_MARKERS\`, opt-in flag; test pins each.
- **Disable / roll back.** Instant: do not arm a session (no lease, every request refused). Runtime: \`ORION_BODY_ORION_COMMAND_ENABLED=0\` refuses the \`arm\` op. Cortex: remove the verb from \`active.yaml\`. Tables are additive; columns stay.

## Metric gate (new signals)

- **\`applied_trace\` (RC demonstrations).** Provenance: Uno telemetry \`left=\` / \`right=\` in \`mode=rc\` (\`orion_body_proto.h\` \`step()\` and \`telemetry()\`), parsed in \`runtime.py _on_line\`. Independence: same motor path as \`motor_applied\`; it is a record of what was applied, not evidence of motion, and is never used as a motion label. Theory anchor: actuator-side command logging for learning from demonstration (parent section 14: keep command, applied output and result separate). Live sanity: UNVERIFIED. Before the trace is used, one RC drive must show non-zero samples at a steady rate and a return to (0, 0) at rest (acceptance check 9). Reversible: one nullable jsonb column.
- **\`witness_reason\` counts.** A count of an existing field, a readout only. Feeds nothing.
- **No new signal feeds a model or a posterior in Phase 6.** \`ORION_BODY_TRAVERSE_POSTERIOR\` stays off (parent lock): the horizon basis needs ≥20 Orion-issued drives, and \`motion_witnessed\` needs calibration.

## Missing questions

Decisions Juniper must make (recommendation first):

- **D1. Move before the E_STOP latch is fitted?** Recommendation: yes, only inside armed sessions with the RC proof, speed 40, at most 1 s, car on the floor in a clear area. RC is then the only human stop. The alternative is to wait for issue #4449.
- **D2. Session limits and takeover.** Recommendation: 15 min, 10 moves, 3 s gap, and any RC takeover ends the session (Juniper re-arms).
- **D3. Effort.** Recommendation: \`low\` only until the witness is calibrated; then \`medium\` (60) is allowed. Turning in place allowed from the first session.
- **D4. Should every Orion move reach the now, even unwitnessed?** Recommendation: yes for Orion-source moves only. Attended nudges keep the Phase 4 rule.
- **D5. Ship acts with no workspace binding?** Recommendation: yes; \`world:body\` waits for the Phase 7 attention bridge (issue #4767 stays open). The alternative is pulling the attention spike into Phase 6.
- **D6. Who may originate a move?** Recommendation: only a chat turn (Orion chooses while talking with Juniper). No autonomy, endogenous, daily or curiosity origin in Phase 6.
- **D7. Per-move OK?** Recommendation: no. The armed session is the consent. Juniper is at the car with the transmitter, and a per-move chat OK would add delay without adding a stop.
- **D8. Demonstration labels.** Recommendation: a flag on the session script before each drive (\`--label moved\` etc.), stored with \`label_by\`. No labeling after the fact in Phase 6.

Open facts (not decisions):
- Which turn surface lists \`skills.body.*\` to the model today is UNVERIFIED. The build checks it before claiming Orion can call the verb from chat.
- Telemetry rate in \`mode=rc\` is UNVERIFIED (acceptance check 9).
- Orion's own question for review: should the \`why\` text appear in the now label verbatim, or summarized? This doc says verbatim, capped at 280 chars.

## Proposed schema / API changes

All additive. \`extra="forbid"\` models mean consumer first: runtime and sql-writer deploy before cortex-exec sends the new fields.

1. \`PhysicalBodyActionRequestV1\`: add \`motion\` (Literal 4 values), \`effort\` (\`low\`/\`medium\`), \`duration_ms\` (200..1000), \`why\` (1..280), \`orion_session_id\`. \`skill\` must be \`traverse\` when \`motion\` is set (validator).
2. \`PhysicalBodyStateV1\`: add optional \`orion_session\` (\`PhysicalBodyOrionSessionV1\`: lease_id, who, status \`pending_rc_proof\`/\`live\`/\`ended\`, armed_at, live_at, expires_at, moves_used, moves_max, ended_reason).
3. \`PhysicalBodyOutcomeV1\`: add \`traverse_acts: list[ActV1] | None\`, \`why\`, \`orion_session_id\`, \`human_label\`, \`label_by\`, \`applied_trace\` (list of 3-int lists, max 600), \`trace_truncated\`.
4. \`ChangeKind\`: add \`session_ended\` (not now-worthy).
5. Channel \`orion:physical_body:action_request\` (kind \`physical_body.action_request.v1\`; producer orion-cortex-exec; consumer orion-body-runtime) in \`orion/bus/channels.yaml\`, and in \`physical_body.channels\` in \`organs.yaml\`.
6. Migration \`manual_migration_embodied_body_v2.sql\`: the outcome columns above on \`embodied_action\`; view \`embodied_witness_reason_counts\`; grant to \`orion_readonly\`. Additive, fits the auto-apply allowlist.
7. Retina \`POST /witness/pin\` (Hermes-local HTTP, not a bus API).
8. Runtime control-socket ops \`arm\`, \`end\`, \`label\`.
9. \`organs.yaml\` \`physical_body\`: \`reads_now: orion/embodiment/physical_now.py\`, \`exempt_read\` removed.
10. Env: runtime \`ORION_BODY_ORION_COMMAND_ENABLED=1\` (ships on; arming is the real gate), \`ORION_BODY_SESSION_MAX_MIN=30\`, \`ORION_BODY_SESSION_MAX_MOVES=20\`. cortex-exec \`BODY_HUB_URL\` reused from inspect; \`TEMPORAL_SELF_URL\` if not present. Every \`.env_example\` change runs the sync script.

## Files likely to touch

- \`orion/schemas/physical_body.py\`, \`orion/schemas/registry.py\` (session model), \`orion/bus/channels.yaml\`
- \`services/orion-body-runtime/app/{runtime.py,motion_gate.py,body_state.py,bus.py,store.py,cli.py}\`, new \`app/motion_table.py\`, new \`attended_session.sh\`, \`.env_example\`, \`README.md\`, tests
- \`services/orion-vision-retina/app/body_ring.py\` (pin), tests
- \`orion/grammar/body_act_build.py\` (new, pure), \`orion/grammar/body_acts.py\` (re-export, censor two refusal reasons)
- \`services/orion-sql-writer/app/{worker.py,models/embodied_body.py}\` (open acts from outcome, new columns)
- \`services/orion-sql-db/manual_migration_embodied_body_v2.sql\`, \`scripts/sql/<date>_grant_orion_readonly_embodied_v2.sql\`
- \`orion/temporal_self/sources.py\` (Orion-source rule, label), \`services/orion-durable-runs/app/temporal_self_sources.py\` if the reader needs the new columns
- \`orion/embodiment/physical_now.py\` (new), \`orion/cognition/verbs/skills.body.traverse.v1.yaml\` (new), \`orion/cognition/verbs/active.yaml\`, \`orion/cognition/skills_manifest.py\` (actuating marker), \`services/orion-cortex-exec/app/{verb_adapters.py,actions_skill_registry.py,settings.py}\`, \`.env_example\`
- \`config/integration/organs.yaml\`
- \`scripts/body_witness_calibrate.py\` (new)
- \`services/orion-hub/static/js/physical-body-chip.js\` (show "session live, 7 moves left")

## Non-goals

- Goal-seeking, maps, odometry, obstacle avoidance.
- Training the transition model, action bets from demonstrations, model influence on moves (Phase 5 offline half, Phase 8).
- Posterior learning on \`act:traverse\` (SHADOW lock).
- \`world:body\` attention publishing and sustained mission attention (Phase 7, issue #4767).
- Fresh look over the bus (issue #4768).
- Hub browser driving or a Hub arm button (needs Hub auth; parent open decision #13).
- E_STOP hardware (issue #4449).
- Autonomous or multi-step moves.

## Acceptance checks

Unit (no hardware):
1. Gate: Orion request refused for each of \`request_stale\`, \`lease_unknown\`, \`lease_expired\`, \`lease_moves_used\`, \`too_soon\`, \`effort_not_allowed\`; admitted with a live lease; busy while one is in flight (one at a time).
2. Lease: \`arm\` stays \`pending_rc_proof\` until telemetry shows rc then stop; fails after 60 s; ends on RC takeover, E_STOP, link loss, Uno session change, expiry, budget; never revives. A restart with a blank store holds no lease.
3. Translation table pinned: every cell, no speed above 60, \`ttl_ms == duration_ms\`, duration outside 200..1000 rejected by the schema.
4. RC wins (firmware sim, \`obp_sim.cpp\`): Orion command running, RC sticks move: Uno mode \`rc\` at the next step, outcome \`interrupted_manual_takeover\`, session \`ended\`, act closes censored.
5. Acts: the first outcome of an admitted request carries two traverse acts with \`act_id\` equal to \`stable_act_id("orion-body-runtime","traverse",action_id[...])\`; sql-writer opens them in the outcome transaction; a replayed outcome opens nothing new; \`rc_owns_motors\` / \`estop_latched\` refusals close censored.
6. Verb: refuses non-chat origins; refuses \`no_session\`, \`recent_body_trouble\`; never retries on timeout; returns \`outcome_unknown\`; calls \`record_use\` in both cases. Manifest test: \`skills.body.traverse.v1\` is actuating, not read-only, opt-in.
7. Demonstration: rc telemetry stream produces one row with trace, cap and truncation; label attaches to the next demonstration only.
8. Gates: \`check_integration_seam.py\` passes with \`exempt_read\` removed; \`check_cortex_routing.py\` shows no new bypass; schema registry, channel and env parity checks; migration auto-apply check.

Live (attended, Juniper at the car, after deploy):
9. One RC drive in an armed session: \`embodied_action\` row with \`source='rc'\`, non-empty \`applied_trace\` at a steady rate, samples back to (0, 0) after. Record the rate.
10. One Orion move from a chat turn, wheels down: the full trace in the proposal block, with one correlation id. \`witness_reason\` reads \`uncalibrated\` (honest) until \`ORION_BODY_WITNESS_MIN_STRENGTH\` is set.
11. RC takeover during an Orion move: \`interrupted_manual_takeover\`, session ended, censored act, \`embodied_body_event\` \`session_ended\`.
12. A 5 s RC drive gets a \`witnessed\` or \`uncalibrated\` pair, not \`late_pair\` (issue #4791 check).
13. After ≥30 labeled pairs: calibration table posted on issue #4744; no false "moved" on wheels-up pairs; then one Orion move reads \`witnessed\`. Phase 6 exit ("Orion observes the result") is met only here.

## Recommended next patch

One implementation PR (after Juniper's go and decisions D1-D8), three deploy steps, consumer first:

1. Contracts + migration v2 + sql-writer (opens acts from outcomes, new columns) + durable-runs adapter rule.
2. Hermes: runtime (lease, RC proof, request subscriber, table, demonstrations) and Retina pin. Armed sessions and RC demonstrations work from here, before Orion can move. Start labeled sessions for issue #4744 at this step.
3. cortex-exec verb + \`physical_now.py\` + \`organs.yaml\` reader. Then live checks 10-11.

Start with the runtime lease and its tests: every other piece is refused without it.
