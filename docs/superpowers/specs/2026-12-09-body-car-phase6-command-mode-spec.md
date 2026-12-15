# Body car Phase 6 — Orion asks for one move (Cortex command mode)

- Date: 2026-12-09
- Status: design, for Juniper and Orion review. It adds autonomy-adjacent action (Orion moves its body), so proposal mode applies (CLAUDE.md section 0A). No code until Juniper says go.
- Authority: the branch `docs/body-car-phase6-design` (PR #4818) is the single authority for the build. Copies attached to review threads can lag its head (Orion's round 2 read one). Juniper re-pulls the branch before deciding D1-D8.
- Parent: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` sections 5, 6, 10.3, 11, 13, 16, 20.1, 20.3, 21 (Phase 5 and 6), 23, 24. Its locks stand. This doc turns Phase 6 into one build and folds the first slice of Phase 5 into it.
- Siblings: `2026-12-08-body-car-phase3-perception-spec.md` (camera ring, motion witness), `2026-12-08-body-car-phase4-experience-spec.md` (tables, durable ack, traverse grammar). Both are built and live since PR #4763.
- Open blockers named here: issue #4744 (witness uncalibrated), issue #4791 (ring covers about 2 s), issue #4449 (no E_STOP latch), issue #4767 (`world:body` has no publisher), issue #4768 (no fresh look). Related: issue #4511 (operator name not verified), issue #4790 and issue #4799 (camera leaf flips).

## Arsonist summary

Today Orion can see its car (`skills.body.inspect.v1`) but cannot move it. The runtime refuses every Orion-source request with `no_orion_lease`, because no lease exists.

Phase 6 lets Orion ask for **one small move at a time**, only while Juniper is at the car and has said so. In order:

1. **Juniper arms a session at the car.** One command on Hermes. The runtime mints a short lease (15 min, 10 moves). The lease goes live only after the runtime sees the RC transmitter take over and let go once. That proves the transmitter-to-Uno override path works right now. It does not prove the motors work (6.1).
2. **Orion asks through Cortex.** A new verb, `skills.body.traverse.v1`, takes a direction, an effort word and a duration. No motor numbers come from a model. The verb checks the lease, and sends one typed request on a new bus channel.
3. **The Pi decides and acts.** The runtime runs its existing gate, translates the request through a fixed table into one bounded motor command (at most 1 s), opens the grammar acts, and reports the outcome.
4. **Orion sees the result.** The camera witness compares a before frame and an after frame. Until the witness is calibrated (issue #4744) it says "uncalibrated" and `motion_observed` stays NULL. Orion's first move does not wait for that.
5. **Every record settles.** `embodied_action` row, `act:traverse` open and resolver close, and a Temporal Self `embodied_action` item under organ `physical_body`.

> Changed 2026-12-10 (PR #4964): the idle and RC-freshness windows went from 300 s to 600 s. A 10 s chat-context build ran before the move's gate check and let a lease idle out (issue #4962). The dead-transmitter window below doubles with it.

RC always wins. The firmware already drops a Pi command the moment the RC sticks move (`orion_body_proto.h` `step()`), and the runtime already closes the command as `interrupted_manual_takeover`. Phase 6 adds: a takeover (RC during an Orion move or within 3 s after) also ends the session; each Orion move needs RC activity within the last 10 min; 10 min with no Orion request and no RC activity ends the session.

**Phase 5 folded in (Juniper's direction).** The same armed sessions record Juniper's RC drives as demonstrations: what the Uno applied, sample by sample, plus a witness pair and an optional label Juniper gives at drive time. These are the labeled pairs issue #4744 needs. Training a model on them stays out (Phase 5's offline half and Phase 8). Orion's first move uses a fixed table, not a trained model.

What we cut:
- **`embodiment.stop` verb.** Every move ends by itself within 1 s (firmware TTL), and RC is the human stop. A stop verb would race a command that is already over.
- **Goal-seeking ("go to the door").** No encoders, no odometry, no map. A goal Orion cannot measure is a keyword cathedral.
- **Autonomous origins.** Only a chat turn may call the verb in Phase 6 (decision D6).
- **`embodied_episode`.** A session is not an episode yet. It arrives with Phase 7 missions.

## Current architecture

Facts from code, 2026-12-09 (main at efd58164e7).

- **Runtime (Hermes).** `services/orion-body-runtime/app/runtime.py`. Single owner of the Uno port. Requests arrive only on the local control socket (`_handle_request`, op `nudge`, always `source="attended_operator"`). No bus input for motion.
- **Gate.** `app/motion_gate.py admit()`. Orion source needs `dedupe_known` (else `dedupe_store_blank_network_down` / `dedupe_authority_unavailable`) and `orion_lease_id` (else `no_orion_lease`). Then link, telemetry < 0.5 s, not E_STOP, not RC, no fault, not busy, range.
- **Range.** `app/serial_protocol.py`: `MAX_SPEED = 120`, `MAX_TTL_MS = 1000`. Firmware enforces the same. `PhysicalBodyCommandV1.ttl_ms` is 100..1000.
- **Request contract.** `PhysicalBodyActionRequestV1` (`orion/schemas/physical_body.py:233`) is registered (`orion/schemas/registry.py:2181`) but has no channel, no producer, no consumer. Fields: skill, goal_ref, max_speed, timeout_ms (up to 60 s), stop_conditions, source_controller. `extra="forbid"`.
- **Arbitration.** `orion/embodiment/physical_body_control.py`: precedence table with `RC_TEACH`, `RC_CONTROL`, `ORION_COMMAND` already present. `orion_may_issue_command` is defined; the runtime does not call it for Orion yet.
- **RC visibility.** Uno telemetry `t mode=rc steer=.. throttle=.. left=.. right=..` reports the applied RC output. The runtime reads it (`runtime.py:221`) but stores only the `control_changed` event. The Phase 4 spec's line "RC wheel commands never reach the Pi" is wrong for telemetry: the applied output does reach the Pi. Telemetry rate during RC is UNVERIFIED live.
- **Outcome + witness.** Terminal outcome carries `motion_observed`, `witness_reason` (`witnessed` / `uncalibrated` / `late_pair` / `device_down` / `policy_off` / `gate_refused`). Retina ring is 3 s (`RETINA_BODY_RING_SECONDS=3.0`); `ORION_BODY_WITNESS_MIN_STRENGTH` is empty, so every pair reads `uncalibrated`.
- **Storage.** sql-writer stores `embodied_action` / `embodied_body_event`, acks on `orion:physical_body:stored`.
- **Grammar.** `orion/grammar/body_acts.py`: `build_traverse_act` (actor `orion-body-runtime`, key = action_id, signal `motor_applied`; second act keyed `<action_id>:motion_witnessed`), `TRAVERSE_HORIZON_SEC = 120` provisional, grading in `resolve_due_acts`. `ORION_BODY_TRAVERSE_POSTERIOR` off (SHADOW lock). Nothing opens a traverse act live yet. `body_acts.py` imports sqlalchemy at the top; the runtime's `requirements.txt` has only pydantic and redis.
- **Workspace.** `ACT_ANSWERS_WORKSPACE_REFS["orion-body-runtime"] = ("world:body",)`; nothing publishes `world:body` (issue #4767).
- **Corpus today (Orion's live read, 2026-12-09).** `embodied_action` holds 0 rows. `embodied_body_event` holds one row: kind `session_opened`, node `hermes`, fw `v2.0`, session 87680638, 01:27Z. So no drive has ever been stored. Any nudges run before PR #4763 (which added storage) left no row. The only hardware evidence note in the repo (`docs/hardware/evidence/2026-12-08-hermes-body-runtime-phase2-smoke.md`) says no motion command was sent. The `attended_operator` nudge -> outcome publish -> sql-writer -> `embodied_action` path has never produced a row: UNVERIFIED live. The `witness` jsonb column has never been written. The labeled pairs for issue #4744 start from zero, and acceptance check 9's telemetry rate has never been seen.
- **Temporal Self.** Organ `physical_body` emits `embodied_action`, `embodied_body_event`; `reads_now: null` with the exemption "Cortex-side reader ships in Phase 6". `record_use` is in `orion/temporal_self/now.py:597`, served by durable-runs (`app/main.py:1529`).
- **Cortex skills.** `skills.body.inspect.v1` reads Hub `GET /api/physical-body/state`. `orion/cognition/skills_manifest.py` sorts skills into families and risk classes; an unlisted skill defaults to `read_only`, and the daily selector offers read-only skills as probes. A move skill must be listed in `ACTUATING_SKILL_MARKERS`, or it would be offered as a probe.
- **Family.** `embodiment.active` exists, priority `interactive` (Phase 4 D2).

## Design

### 6.1 The session lease (consent and presence)

Orion may move only inside a session Juniper opens at the car.

- **Arm.** On Hermes: `./attended_session.sh --i-am-present --minutes 15 --moves 10`. Defaults and caps: 15 min (max 30), 10 moves (max 20). The script calls a new control-socket op `arm`.
- **RC proof.** After `arm`, the lease is `pending_rc_proof`. Juniper moves the sticks once. The lease goes live only when the runtime sees, within 60 s and all under the Uno `session=<hex8>` that was open at arm time:
  1. at least one line `t mode=rc steer=<s> throttle=<t> left=<l> right=<r> ... estop=<nf|ok>` (the firmware sets `mode=rc` only when steer or throttle is non-zero after the deadzone, `orion_body_proto.h` `step()`), then
  2. a line `t mode=stop steer=0 throttle=0 left=0 right=0 ... estop=<nf|ok>`.
  `mode_word()` prints `stop` for the rest state, and the runtime parser accepts it (`serial_protocol.py` `TELEMETRY_V2_RE`). No such pair in 60 s: the arm fails with `rc_proof_missing`. A Uno reboot or `estop=latched` during the proof fails it too.
- **What the RC proof proves, and what it does not.** It proves the override path works right now: transmitter to receiver, receiver pulses read by the Uno, the Uno's precedence branch that clears a Pi command (`clear_pi` in `step()`), and the Uno reporting it over serial to a runtime that parses it. That branch is the human stop: it is what drops an Orion command. It does not prove that the motors, the H-bridge or the wheels work: `left`/`right` are the values the Uno computed, not measured current. With wheels up it proves nothing about traction. It does not prove who holds the transmitter. A dead motor path is not a stop failure: it stops Orion's moves too.
- **Hardware evidence.** v1.2 firmware printed `mode=stop steer=0 throttle=0 left=0 right=0` at rest on the real car (`docs/hardware/evidence/2026-12-06-hermes-body-uno-v1.2-flash.md`). For v2, `t mode=stop` at rest comes from code and the simulator tests only (`tests/test_runtime_safety.py`). A v2 hardware transcript of the rest line and of `mode=rc` is UNVERIFIED and waits on Juniper's attended session (acceptance check 0).
- **No failsafe signal reaches the Pi.** The firmware computes `rcLost` (`orion_body_uno_v2.ino`, pulse missing or outside 900-2100 us) and then zeroes the sticks (`orion_body_proto.h` `step()`: `rc_active` needs non-zero sticks). So a lost signal, a dead transmitter and a transmitter held centred all print the same `t mode=stop ... steer=0 throttle=0` line. What the receiver itself outputs when the transmitter is off is UNVERIFIED. Issue #4842 adds an `rc=ok|lost` telemetry token (firmware flash, waits on Juniper).
- **Idle end.** The lease ends with `idle` after 10 min with neither an Orion request reaching the runtime nor any RC activity (`ORION_BODY_SESSION_IDLE_S=600`, max 600). Orion can think through a long chat turn without Juniper touching the sticks.
- **RC freshness per move.** Each Orion move needs RC activity (at least one `mode=rc` line) within the last 10 min (`ORION_BODY_RC_FRESH_S=600`). The arm proof counts as the first RC activity. If the last RC activity is older, the runtime refuses `rc_proof_stale`: the session stays live, no move is spent, and Juniper moves the sticks once to refresh it. Orion asks again only with a new choice and a new action_id (the verb never retries).
- **Cadence.** One arm per session (15 min default, 30 max). Inside it, at most one stick move per 10 min, and only when Orion wants to move more than 10 min after the last RC activity. A session whose moves all fall within 10 min of the arm needs no extra stick move. A re-arm (with a fresh RC proof) is needed only after the session ends.
- **What stays undetectable until issue #4842.** The freshness rule proves only that the transmitter worked within the last 10 min. If it dies, or is set down, inside that window, the runtime cannot tell. Worst case: Orion moves still pass for up to 10 min after the last RC activity, each at most 1 s at speed 40, at least 3 s apart, within the move budget.
- **Lease id.** Minted on the Pi: `session:<who>:<uuid>`. Kept in memory and in the SQLite store. Published on state as a new `orion_session` block: `{lease_id, who, armed_at, live_at, expires_at, moves_used, moves_max, ended_reason}`.
- **End.** The lease ends on any of: `--end`, expiry, moves used up, `idle`, an **RC takeover** (D2), E_STOP, link loss, Uno session change, runtime restart. An ended lease never revives. A new session needs a new arm. (`rc_proof_stale` refuses one move; it does not end the session.)
- **Takeover means RC during an Orion move.** RC activity ends the session only when it starts while an Orion move is in flight or within 3 s after one ended. Any other RC activity refreshes RC freshness and is recorded as a demonstration; the session continues. An Orion request within 3 s after RC activity ends is refused `too_soon`. The 3 s window is longer than Retina's after-frame wait (`AFTER_DELAY_S` 0.3 s + `AFTER_WAIT_S` 1.0 s, `body_ring.py`), so an Orion move's after frame is never taken during an RC drive that does not count as a takeover.
- **Why this also settles dedupe.** The lock says a blank Pi store without Postgres must refuse Orion motion. The lease is minted on the Pi after the store exists, and every Orion request must carry the live lease id. A request formed before a wipe, a reboot or an earlier session carries a lease id the Pi does not hold, so it is refused. With this, `dedupe_authority_unavailable` is replaced by `lease_unknown`. The action_id check stays as is.
- **Presence is claimed, not proven.** `--i-am-present` and `who` are self-declared (issue #4511). The RC proof shows a working transmitter was near the car one minute earlier. It does not show who holds it.

### 6.2 The verb: `skills.body.traverse.v1`

Input (the model fills only these):

| field | values | notes |
|---|---|---|
| `motion` | `forward` / `back` / `spin_left` / `spin_right` | no free steering |
| `effort` | `low` / `medium` | `medium` refused until the witness is calibrated (D3) |
| `duration_ms` | 200..1000 | the firmware TTL cap; never longer |
| `why` | text, 1..280 chars | Orion's reason in its own words; stored, shown in the now label; where it may appear: 6.2 "Where `why` goes" |

Not accepted from the model: speeds, ttl, lease id, action_id, body id.

Steps, all in cortex-exec, no model call:

1. **Origin check.** Refuse unless the plan's origin is a chat turn (D6). Daily selector, endogenous runtime and autonomy origins get `origin_not_allowed`. Manifest classification is in "Manifest marker" below.
   **Effort check.** Refuse `effort=medium` here with `effort_not_allowed` while body state says the witness is uncalibrated, so the request is never sent. The runtime keeps the same check as a backstop.
2. **Read body state.** Hub `GET /api/physical-body/state` (same call as inspect). Refuse `no_session` unless `orion_session` is live, unexpired, has moves left, and the state is `live` (12 s).
3. **Trouble guard: on the Pi, not in the now.** An organ never sees its own items in the now. `build_now` drops every candidate and pin whose organ is the reader (`orion/temporal_self/now.py:550`, `:559`), and durable-runs passes the reader straight in (`services/orion-durable-runs/app/main.py:1441`; its docstring at `:1385` says "experiences of OTHER organs"). So a `physical_body` read can never hold a body takeover, and a guard built on it would never fire. The guard is the lease itself. The Pi holds every fact in memory, with no Postgres or network hop:
   - takeover, E_STOP, link loss and Uno session change already end the lease (6.1);
   - Phase 6 adds: an Orion move that ends `failed` or `timeout` ends the lease too, with `ended_reason` `trouble:failed` or `trouble:timeout`.
   After any of these, every request is refused `lease_ended` and Juniper re-arms. The rule reads status words only: a completed move with `motion_observed` NULL never ends the lease, so an unwitnessed act cannot block or allow the next move. The proof is in stored rows: the terminal `embodied_action` row and the `embodied_body_event` `session_ended` row carrying `ended_reason` (acceptance checks 11 and 11b).
   **The verb does not read the now.** It has no model, so it could cite nothing; a read would only store uncited uses. `use_rate` never counts an organ using its own events (`now.py` `use_rate`: "A use by the event's own organ never counts"). The choice to move is made by the model in the chat turn. `organs.yaml` keeps `physical_body.reads_now: null` with a new exemption reason (Proposed item 9).
4. **Build and send.** Fresh `action_id = orion-<uuid>`, `correlation_id` from the turn. Publish one `PhysicalBodyActionRequestV1` on `orion:physical_body:action_request`.
5. **Wait for the outcome.** Listen on `orion:physical_body:outcome` for that action_id, up to `duration_ms + 5 s`, then 2 s more for the witness fields. Return the terminal status, reason, `witness_reason`, `motion_observed` and frame sha256s. No outcome in time: return `outcome_unknown`. **Unknown is not success, and the verb never retries.** A second move needs a new model choice and a new action_id.
6. **No `record_use`.** It follows from step 3: the verb reads no now, so it records no use. The earlier draft's `physical_now.py` is dropped.

Verb YAML: `side_effect_level: moderate`, `requires_gpu: false`, `timeout_ms: 15000`, physiology family `embodiment.active`.

**Why `moderate`.** The enum is `none | low | moderate | high` (`orion/schemas/agents/schemas.py:25`). The only runtime readers are in `services/orion-cortex-exec/app/supervisor.py`: line 299 counts `low`, `moderate` and `high` the same (all "operational", none "safe"), and line 326 only adds the word to a text haystack for tool scoring. No consumer treats `low` as safe, so the choice does not change runtime behavior. `moderate` is the honest label for moving a body, and it costs nothing. Two verbs use `low` today (`housekeep_runtime`, `send_operator_notification`); `skills.body.inspect.v1` uses `none`. The real guards are the origin check, the lease, the manifest class and the opt-in flag, not this field.

**Manifest marker.** Today the marker tuples are duplicated: `orion/cognition/skills_manifest.py:67` and `services/orion-cortex-exec/app/actions_skill_registry.py:63`, both substring-matched. The build moves them into one new module, `orion/cognition/skill_markers.py` (`HOST_MUTATING_SKILL_MARKERS`, `STATE_CHANGING_SKILL_MARKERS`, `ACTUATING_SKILL_MARKERS`, and `BODY_MOVE_SKILL_MARKER = "skills.body.traverse"`), and both files import it. cortex-exec already imports from `orion.cognition` (`verb_adapters.py:32`), so this adds no new dependency. One list cannot drift. The literal is not a substring of `skills.body.inspect.v1`. Two more changes, in both files:
- `requires_execute_opt_in` is today true only for host-mutating markers. The build extends that expression to the same literal, so traverse is opt-in.
- `_family_for_skill` puts every `skills.body.*` skill in family `physical_body` (`skills_manifest.py:107`, `actions_skill_registry.py:103`), and the capability bridge picks the first candidate in a family (`capability_bridge.py`). In both files a new branch `if BODY_MOVE_SKILL_MARKER in sid: return "physical_body_move"` goes above the `skills.body.` branch, so a verb that asks for `physical_body` can only resolve to inspect.

Planned test `orion/cognition/tests/test_body_skill_classification.py`: inspect is `read_only`, idempotent, family `physical_body`, and appears in the read-only probe catalog (`build_bounded_skill_catalog(read_only_only=True)`); traverse is `benign_actuation`, not read-only, opt-in, family `physical_body_move`, absent from the probe catalog; both registries give the same class and family for every `skills.*.yaml` verb.

**Where `why` goes.** Stored in `embodied_action.why`. Shown in the `physical_body` now label, so it appears in the Hub Temporal Self tab (Tailscale only) and in any Orion turn that loads the now. The Hub body chip shows status and reason only. Rule: no code path copies `why` to an outside system (GitHub, PR bodies, notifications, the issue #4744 calibration table). `scripts/body_witness_calibrate.py` prints no `why` column, pinned by its test. Orion may still quote its own reason in something Orion writes; that is Orion's speech, like any other memory.

**Cortex routing gate.** The verb makes no model call. The choice to move is made by the model inside an existing cortex turn. No entry in `config/integration/cortex_routing.yaml`.

### 6.3 The Pi: admit, translate, act

New: the runtime subscribes to `orion:physical_body:action_request` (same Redis client as the ack listener; the listener thread only queues, the control loop decides).

Admission, in this order (all reasons are typed and stored):
1. Schema valid, `body_id` matches, `requested_at` within 5 s of the Pi clock (`request_stale`).
2. `orion_session_id` equals the live lease (`lease_unknown` / `lease_ended` / `lease_expired` / `lease_moves_used`). RC activity within the last 10 min (`rc_proof_stale`). Min gap 3 s since the last Orion move ended or the last RC activity ended (`too_soon`).
3. `effort=medium` while the witness is uncalibrated: `effort_not_allowed`.

Refusals at steps 1 to 3 are stored with reason prefix `admission:`, not `gate:`, so `embodied_gate_refusal` (`sources.py`) never matches them and they never reach the now (D4). They spend nothing: no `moves_used`, no act, no now item. `too_soon` and `rc_proof_stale` carry `retry_after_s` in the outcome, and the verb returns it to the model as "wait N s".

**`too_soon` after a stick move is intended.** The stick move that clears `rc_proof_stale` also restarts the 3 s gap, so a request sent at once lands on `too_soon`. The gap keeps an Orion before-frame out of an RC drive's after-frame window, and lets the sticks settle at centre before the Pi drives. The verb's `rc_proof_stale` answer tells the model: "ask Juniper to move the sticks once, then wait 3 s after she stops". A `too_soon` refusal spends nothing.
4. Then the existing `admit()` gate unchanged: link, telemetry, E_STOP, RC, fault, busy, range.

Translation table (in `app/motion_table.py`, pinned by a test; the only place speeds come from):

| motion | low | medium |
|---|---|---|
| forward | (40, 40) | (60, 60) |
| back | (-40, -40) | (-60, -60) |
| spin_left | (-40, 40) | (-60, 60) |
| spin_right | (40, -40) | (60, -60) |

`ttl_ms = duration_ms`. 40 is the default speed of the attended nudge CLI (`services/orion-body-runtime/app/cli.py`, `--left`/`--right` default 40). No stored drive backs it: `embodied_action` holds 0 rows (see "Corpus today"). 60 is half the firmware cap. Nothing in the table reaches 120.

**Acts.** Only for an admitted request (it passed steps 1 to 4), the runtime builds both traverse acts with `build_traverse_act` (actor `orion-body-runtime`, key = action_id, locked) and puts them in the first outcome row (`accepted` or `rejected`) as a new field `traverse_acts: list[ActV1]`. sql-writer opens them in the same transaction that stores the outcome. So the act open rides the existing durable ack: no second outbox path, no grammar row without its action row. The close is the existing resolver (`resolve_due_acts` reading `embodied_action`).

Any refused request gets a `rejected` outcome row with source `orion` and no act. So a refusal is never graded as a failed traverse, and the grader needs no new censor rule.

**Split for the runtime.** `build_traverse_act` moves to a new pure module `orion/grammar/body_act_build.py` (pydantic only; `acts.py` imports no SQL). `body_acts.py` re-exports it. The runtime image does not gain sqlalchemy.

### 6.4 RC demonstrations (Phase 5, first slice)

Inside an armed session only:

- When telemetry enters `mode=rc`, the runtime opens a demonstration: action_id `rc-<lease>-<n>`, source `rc`, mode `RC_TEACH` on state (the precedence table already has it).
- Each telemetry line while `mode=rc` appends `[t_ms, left, right]` to an in-memory trace. Cap 30 s (about 300 samples at 10 Hz; the real rate is checked live, acceptance check 9). Over the cap: the trace is cut and the row says `trace_truncated`.
- When telemetry leaves `mode=rc`, the runtime writes one terminal outcome: status `completed`, reason `rc_demonstration`, `applied_trace`, and asks Retina for the witness pair (applied_at = first rc sample, ended_at = last).
- **The arm-time RC proof wiggle is also a demonstration**, stored with `demo_kind=arm_proof` (a fact the runtime knows, not an inferred label). Arm-proof rows never enter the calibration fit.
- **Label.** `./attended_session.sh --label moved|not_moved|wheels_up|confounder:<person|lamp|door>` sets the label for the next demonstration or nudge. `not_moved` means wheels on the floor and the car held still; `wheels_up` is its own label. The label rides the outcome as `human_label` with `label_by=<who>`. A label not used within 120 s is dropped and logged (`LABEL_TTL_S`), so it cannot land on a much later stick move. No label: NULL. Orion never infers a label (parent section 14).
- An RC drive that is a takeover (6.1: during an Orion move or within 3 s after) ends the session. It is still recorded as a demonstration, because the ring and telemetry are already running. Other RC drives keep the session alive.
- **Freshness stick moves.** A stick move made only to refresh RC freshness is an ordinary demonstration. It never spends `moves_used` (that counts Orion moves only). Each demonstration has its own 30 s trace cap; nothing is shared across demonstrations. With no `--label` it has `human_label` NULL, and the calibration fit reads only labeled rows, so it never enters the fit.

A demonstration is Juniper's act. It opens no grammar act, touches no posterior, and gets no Temporal Self item unless it is consequential by the Phase 4 rule.

**Ring length (issue #4791).** A demonstration is often longer than 2 s, so the 3 s ring would make most pairs `late_pair`. Phase 6 adds Retina `POST /witness/pin {action_id, at, kind}` (`kind` = `orion` or `rc`): the runtime calls it when a command is applied or RC starts. Retina keeps one pinned before frame **per action_id**, in a map of at most 4 slots. A pin is freed by its own witness call, or by age: an RC pin after 60 s, an Orion pin after its `duration_ms` + 5 s (at most 6 s). The short Orion age covers an outcome that never came (the runtime died mid-move, or the verb timed out): Retina cannot know, so the age frees the orphan. Moves are at least 3 s apart and an Orion pin lives at most 6 s, so at most 2 Orion pins exist at once. Eviction order when all 4 slots are full: an expired pin first, then the oldest RC pin, then the oldest Orion pin older than its age. **An Orion pin is never evicted by an RC pin while it is within its age.** With at most 2 Orion pins in 4 slots, a new pin always finds a slot. An evicted or expired pin's witness answers `late_pair` with `missing: before_pin_evicted` or `before_pin_expired`. An Orion move followed 3 s later by an RC demonstration holds two pins under two keys; neither overwrites the other. None of this exists in Retina today: `body_ring.py` has no pin; the before frame comes from the 3 s ring. Plus a SQL view `embodied_witness_reason_counts` (by day, source, witness_reason), so the `late_pair` rate is visible. The grant to `orion_readonly` is its own file, `scripts/sql/<date>_grant_orion_readonly_embodied_witness_reason_counts.sql`, not inside the migration. It follows the shape of `scripts/sql/2026-12-09_grant_orion_readonly_episode_memory_evidence.sql` (PR #4784): a header saying why, what it exposes, and that it is applied after the migration; the one-line apply command; `BEGIN; GRANT SELECT ...; COMMIT;`; an `-- Undo:` REVOKE line; and a `-- Verify (expect t, f):` query that checks SELECT is granted and INSERT is not. GRANT is not on the post-pull auto-apply allowlist, so it is a named deploy step.

**Retention.** Retina scores the pair in memory at the witness call (`body_ring.py` `witness()` runs `witness_pair` before upload), so percept-store's 1 h retention (`PERCEPT_RETENTION_SECONDS=3600`) cannot age a frame out before scoring. The scores (`peak_shift_px`, `peak_strength`, `threshold`) are stored in `embodied_action.witness`, and calibration reads those, not frames. So no retention exemption is needed. The cost: a disputed pair's frames can be looked at only within the hour. Plus a SQL view `embodied_witness_reason_counts` (by day, source, witness_reason), so the `late_pair` rate is visible. The grant to `orion_readonly` is its own file, `scripts/sql/<date>_grant_orion_readonly_embodied_witness_reason_counts.sql`, in the house convention (header, apply line, undo, verify), not inside the migration. GRANT is not on the post-pull auto-apply allowlist, so it is a named deploy step.

**Calibration (issue #4744).** A new script `scripts/body_witness_calibrate.py` reads `embodied_action` rows with a `human_label` and the stored witness scores. It prints the per-pair table and proposes `ORION_BODY_WITNESS_MIN_STRENGTH`. Juniper sets it. Then Orion's moves get `witnessed`.
- **Fit set.** Only `moved` and `not_moved` pairs (wheels on the floor), never `arm_proof` rows. Wheels-up and `confounder:` pairs are excluded: a wheels-up pair is two near-identical frames, so it gives a very strong peak at (0, 0). In the fit it would make strong peaks look common and pull the threshold up.
- **Held-out set.** The most recent labeled session (at least 10 pairs) is held out by session, not by row, because pairs in one session share light and scene. The fit uses earlier sessions only: at least 30 pairs with at least 10 of each label.
- **Pre/post calibration.** The code stamps `witness.threshold` (NULL means uncalibrated) and `witness_reason` on every witnessed outcome (`body_ring.py` `witness()`), and sql-writer stores the `witness` jsonb. No row has been written yet, so this is code-level only until acceptance check 13b reads it back. Rows are never re-scored after a threshold is set: an old row stays `uncalibrated`, and its now label keeps "motion not observed (uncalibrated)". A test pins that.

### 6.5 What settles each record

| record | opened by | settled by | if the Pi dies mid-move |
|---|---|---|---|
| `embodied_action` row (Orion move) | first outcome, sql-writer upsert | terminal outcome + durable ack | outbox replays on reconnect; firmware TTL already stopped the wheels |
| `act:traverse` motor_applied | sql-writer, from `traverse_acts` in the first outcome | `resolve_due_acts` from the row; 120 s horizon | censored (`body_link_lost` / `body_no_row`), never a graded 0 |
| `act:traverse` motion_witnessed | same | resolver; NULL witness at horizon is censored | censored |
| Temporal Self `embodied_action` | durable-runs adapter | already settled once the row is terminal | appears when the replayed row lands |
| lease end on trouble | a `failed` / `timeout` Orion outcome, takeover, E_STOP, link loss | `embodied_body_event` `session_ended` with `ended_reason` | runtime restart ends the lease (`runtime_restart`) |
| demonstration row | RC entry | RC exit | link loss: `failed` with `serial_disconnect`, partial trace kept |
| session | `arm` | end reason on state, plus one `embodied_body_event` kind `session_ended` | runtime restart ends it (`runtime_restart`) |

**Temporal Self rule change.** The Phase 4 filter drops a completed drive with `motion_observed` NULL from the now. For an **Orion-source** action, every terminal row of an admitted move is consequential: it is Orion's own act. Refusals are not: `admission:` refusals (`request_stale`, `lease_*`, `rc_proof_stale`, `too_soon`, `effort_not_allowed`) never reach the now, and `effort_not_allowed` is normally refused in the verb before any row exists. A `gate:` refusal of an Orion request (`rc_owns_motors`, `estop_latched`, busy, range) stays consequential, as in Phase 4: it means the body itself said no.
- **Who sees these items.** Every reader organ except `physical_body`, because `build_now` hides an organ's own items. Today that is `prime` (`orion-mind` `prime_loop.py`), `dream`, `memory` (reminiscence), `curiosity`, `play`, `field_goals`, `projects`, and the `orion-thought` reverie and painting readers (`config/integration/organs.yaml` `reads_now`). The `chat` organ has `reads_now: null`; whether a chat turn sees body items through another path is UNVERIFIED. The Hub Temporal Self tab shows all of them.
- **What the cap of 2 does to 10 moves.** Each read shows at most `NOW_MAX_PER_ORGAN = 2` items per organ, of `NOW_MAX_ITEMS = 24` (`orion/schemas/temporal_self.py:602-603`). A read covers the window since that reader's last closed read. Body items have no salience, so they stand at 0.5 (`now.py` `_fair_order`): the newest `embodied_action` comes first, then the newest `embodied_body_event` if there is one, else the second-newest action. If 10 moves land inside one reader's window, that reader sees 2 and counts 8 in `dropped_by_organ`, and its cursor moves past them on close. Every row stays in `temporal_self_event` and in the Hub tab.
- **Label.** "I asked to move forward, low, 0.5 s (why: ...): Uno applied it; motion not observed, witness uncalibrated". The durable-runs SELECT must add `why` for this. A row the store rewrites gets the "revised: " prefix (`now.py` `now_label`, PR #4797). Until issue #4744 sets the threshold, a revision can rest on an uncalibrated witness. The label keeps that: the witness words ("motion not observed (uncalibrated)", `sources.py` `_embodied_witness_words`) come before the who-clause, and the who-clause is what the length cut removes (PR #4797, `test_embodied_sources.py`). The build adds one test: a revised Orion-source row with `witness_reason = uncalibrated` keeps "uncalibrated" in the shown label. Decision D4.

**Workspace binding (issue #4767).** Nothing publishes `world:body`, so the binding never fires. Phase 6 does not fake a broadcast. The acts close with no workspace binding, and the acceptance checks say so. The attention bridge is Phase 7 (parent open decision #9). This relaxes the parent's line "do not ship attended-movement claims that cannot stamp a workspace winner". Decision D5.

**Fresh look (issue #4768).** Not needed for Phase 6: Orion sees the outcome through the witness pair, whose frames the verb returns. `body.inspect look=true` stays "latest frame, not fresh".

## Proposal-mode block

- **Capability that changes.** Orion can move its body: one move of at most 1 s at speed 40 (60 after calibration), only during a session Juniper arms at the car. Juniper's RC drives in those sessions become stored demonstrations.
- **Data touched.** `embodied_action` gains columns (`why`, `orion_session_id`, `human_label`, `label_by`, `demo_kind`, `applied_trace`, `trace_truncated`); `embodied_body_event` gains kind `session_ended`; `grammar_acts` gets traverse acts; `temporal_self_event` gets Orion-source `embodied_action` items. Witness frames stay in percept-store (1 h retention); only sha256 is stored in SQL. No audio.
- **Privacy boundary.** None between Juniper and Orion (standing rule). Frames show the room near the floor; they follow the existing percept-store retention. The operator name is self-declared (issue #4511).
- **Trace that proves it worked.** One correlation id links: the cortex turn's verb call, the `orion:physical_body:action_request` message, the Hermes log line `motion admitted action_id=orion-...`, the `embodied_action` row with `source='orion'`, two `grammar_acts` rows with actor `orion-body-runtime` (opened and closed), and a `temporal_self_event` row of kind `embodied_action` for that action_id. Shown to another organ: an `experience_shown` row of a reader such as `prime` that lists that event id. (No `now_use` row from `physical_body`: that organ cannot be shown its own items.) For trouble: the `embodied_body_event` `session_ended` row with its `ended_reason`.
- **Dangerous failure modes.**
  1. The car moves with nobody able to stop it. Guards: armed session, RC proof at arm, RC activity within 10 min before every move, 1 s TTL in firmware, Uno watchdog, low speed. Residual: no E_STOP latch (issue #4449). If the transmitter dies mid-session, the runtime cannot tell (a dead transmitter reads as sticks centred, issue #4842); moves can still pass for up to 10 min after the last RC activity. The session also ends after 10 min idle; Juniper can end it by command.
  2. A lost reply makes Orion ask again and move twice. Guards: the verb never retries; 3 s gap; move budget; `outcome_unknown` is reported as unknown.
  3. A move is read as success with no evidence. Guards: `motor_applied` is named as the Uno echo, never motion; `motion_observed` NULL until calibrated; SHADOW posterior.
  4. A non-chat caller (daily selector, autonomy) moves the car. Guards: origin check, `ACTUATING_SKILL_MARKERS`, opt-in flag; test pins each.
- **Disable / roll back.** Instant: do not arm a session (no lease, every request refused). Runtime: `ORION_BODY_ORION_COMMAND_ENABLED=0` refuses the `arm` op. Cortex: remove the verb from `active.yaml`. Tables are additive; columns stay.

## Metric gate (new signals)

- **`applied_trace` (RC demonstrations).** Provenance: Uno telemetry `left=` / `right=` in `mode=rc` (`orion_body_proto.h` `step()` and `telemetry()`), parsed in `runtime.py _on_line`. Independence: same motor path as `motor_applied`; it is a record of what was applied, not evidence of motion, and is never used as a motion label. Theory anchor: actuator-side command logging for learning from demonstration (parent section 14: keep command, applied output and result separate). Live sanity: UNVERIFIED. Before the trace is used, one RC drive must show non-zero samples at a steady rate and a return to (0, 0) at rest (acceptance check 9). Reversible: one nullable jsonb column.
- **`witness_reason` counts.** A count of an existing field, a readout only. Feeds nothing.
- **No new signal feeds a model or a posterior in Phase 6.** `ORION_BODY_TRAVERSE_POSTERIOR` stays off (parent lock): the horizon basis needs ≥20 Orion-issued drives, and `motion_witnessed` needs calibration.

## Missing questions

Decisions Juniper must make (recommendation first):

- **D1. Move before the E_STOP latch is fitted?** Recommendation: yes, only inside armed sessions with the RC proof, speed 40, at most 1 s, car on the floor in a clear area. RC is then the only human stop. The alternative is to wait for issue #4449.
- **D2. Session limits and takeover.** Recommendation: 15 min, 10 moves, 3 s gap. RC during an Orion move or within 3 s after ends the session (Juniper re-arms). Other RC activity keeps the session live and refreshes RC freshness. Each Orion move needs RC activity within the last 10 min (else `rc_proof_stale`; the session stays live). The session ends after 10 min with no Orion request and no RC activity.
- **D3. Effort.** Recommendation: `low` only until the witness is calibrated; then `medium` (60) is allowed. Turning in place allowed from the first session.
- **D4. Should every Orion move reach the now, even unwitnessed?** Recommendation: yes, for admitted Orion-source moves only. Other organs see them, at most 2 body items per read; `physical_body` never does. Refusals at admission (`too_soon`, `rc_proof_stale`, `effort_not_allowed`, lease reasons) never reach the now. Attended nudges keep the Phase 4 rule.
- **D5. Ship acts with no workspace binding?** Recommendation: yes; `world:body` waits for the Phase 7 attention bridge (issue #4767 stays open). The alternative is pulling the attention spike into Phase 6.
- **D6. Who may originate a move?** Recommendation: only a chat turn (Orion chooses while talking with Juniper). No autonomy, endogenous, daily or curiosity origin in Phase 6.
- **D7. Per-move OK?** Recommendation: no. The armed session is the consent. Juniper is at the car with the transmitter, and a per-move chat OK would add delay without adding a stop.
- **D8. Demonstration labels.** Recommendation: a flag on the session script before each drive (`--label moved` etc.), stored with `label_by`. No labeling after the fact in Phase 6.

Open facts (not decisions):
- Which turn surface lists `skills.body.*` to the model today is UNVERIFIED. The build checks it before claiming Orion can call the verb from chat.
- Telemetry rate in `mode=rc` is UNVERIFIED (acceptance check 9).
- Orion's own question for review: should the `why` text appear in the now label verbatim, or summarized? This doc says verbatim, capped at 280 chars, and never copied to an outside system by code (6.2 "Where `why` goes").

## Proposed schema / API changes

All additive. `extra="forbid"` models mean consumer first: runtime and sql-writer deploy before cortex-exec sends the new fields.

1. `PhysicalBodyActionRequestV1`: today it has no channel, producer, consumer or stored row; only the registry and one contract test use it. So the build reshapes it instead of keeping dead fields:
   - **Removed:** `max_speed`, `timeout_ms`, `stop_conditions`, `goal_ref`, `state_ref`, `deadline_at`, `expected_outcome_ref`. Speed comes only from the table, duration only from `duration_ms`; a stop condition nothing reads is not kept. With `extra="forbid"`, a message that still carries one fails validation and the runtime answers `request_invalid`.
   - **Narrowed:** `skill: Literal["traverse"]`, `source_controller: Literal["orion-cortex-exec"]`.
   - **Added (required):** `motion` (Literal 4 values), `effort` (`low`/`medium`), `duration_ms` (200..1000), `why` (1..280), `orion_session_id`.
   - **Kept:** `kind`, `schema_version`, `body_id`, `action_id`, `correlation_id`, `requested_at`.
   - **Version step.** The repo's convention for changing a published kind is a new class and kind (`TurnSelfPredictionV2` / `turn.self_prediction.v2` in `orion/schemas/registry.py`). This kind has never been published, consumed or stored (no channel exists), so the build edits `PhysicalBodyActionRequestV1` in place, keeps `schema_version: Literal["v1"]` and kind `physical_body.action_request.v1`, and adds a comment at its `registry.py` registration naming the reshape and the PR. I found no gate that checks field removal. `orion/schemas/tests/test_physical_body_contract.py:130` (`test_action_request_rejects_blank_skill`, which builds the old shape with `source_controller="cortex"`) is rewritten in the same PR: a valid new-shape request passes, each removed field is refused, and a `skill` other than `traverse` is refused.
2. `PhysicalBodyStateV1`: add optional `orion_session` (`PhysicalBodyOrionSessionV1`: lease_id, who, status `pending_rc_proof`/`live`/`ended`, armed_at, live_at, expires_at, moves_used, moves_max, ended_reason).
3. `PhysicalBodyOutcomeV1`: add `traverse_acts: list[ActV1] | None`, `why`, `orion_session_id`, `human_label` (`moved`/`not_moved`/`wheels_up`/`confounder:<x>`), `label_by`, `demo_kind` (`arm_proof`/`drive`), `applied_trace` (list of 3-int lists, max 600), `trace_truncated`.
4. `ChangeKind`: add `session_ended` (not now-worthy).
5. Channel `orion:physical_body:action_request` (kind `physical_body.action_request.v1`; producer orion-cortex-exec; consumer orion-body-runtime; `single_consumer: true`) in `orion/bus/channels.yaml`, and in `physical_body.channels` in `organs.yaml`, both in the contract step. `check_integration_seam.py` rule 6 fails a new channel that no organ owns, so the two land together. A catalog test (pattern of `tests/test_physical_body_bus_catalog.py`) pins producer, consumer and `single_consumer`.
6. Migration `manual_migration_embodied_body_v2.sql`: the outcome columns above on `embodied_action`; view `embodied_witness_reason_counts`. Additive, fits the auto-apply allowlist. The grant is a separate file in `scripts/sql/` (6.4).
7. Retina `POST /witness/pin` (Hermes-local HTTP, not a bus API).
8. Runtime control-socket ops `arm`, `end`, `label`.
9. `organs.yaml` `physical_body`: `reads_now` stays null. New `exempt_read`: "The Pi never reads the now (architecture v2 §16). The Cortex verb has no model, so a now read could cite nothing, and build_now hides an organ's own items, so a physical_body read cannot hold body trouble. The trouble guard is the Pi lease (Phase 6 spec 6.2 step 3). The choice to move is made in the chat turn."
10. Env: runtime `ORION_BODY_ORION_COMMAND_ENABLED=1` (ships on; arming is the real gate), `ORION_BODY_SESSION_MAX_MIN=30`, `ORION_BODY_SESSION_MAX_MOVES=20`, `ORION_BODY_SESSION_IDLE_S=600`, `ORION_BODY_RC_FRESH_S=600`. cortex-exec `BODY_HUB_URL` reused from inspect; `TEMPORAL_SELF_URL` if not present. Every `.env_example` change runs the sync script.

## Files likely to touch

- `orion/schemas/physical_body.py`, `orion/schemas/registry.py` (session model), `orion/bus/channels.yaml`
- `services/orion-body-runtime/app/{runtime.py,motion_gate.py,body_state.py,bus.py,store.py,cli.py}`, new `app/motion_table.py`, new `attended_session.sh`, `.env_example`, `README.md`, tests
- `services/orion-vision-retina/app/body_ring.py` (pin), tests
- `orion/grammar/body_act_build.py` (new, pure), `orion/grammar/body_acts.py` (re-export, censor two refusal reasons)
- `services/orion-sql-writer/app/{worker.py,models/embodied_body.py}` (open acts from outcome, new columns)
- `services/orion-sql-db/manual_migration_embodied_body_v2.sql`, `scripts/sql/<date>_grant_orion_readonly_embodied_witness_reason_counts.sql`
- `orion/temporal_self/sources.py` (Orion-source rule, `admission:` refusals excluded, label), `services/orion-durable-runs/app/temporal_self_sources.py` (required: select `why` for the label)
- `orion/cognition/verbs/skills.body.traverse.v1.yaml` (new), `orion/cognition/verbs/active.yaml`, `orion/cognition/skill_markers.py` (new, shared marker tuples), `orion/cognition/skills_manifest.py` (import markers, family branch), `services/orion-cortex-exec/app/{verb_adapters.py,actions_skill_registry.py (import markers, family branch),settings.py}`, `.env_example`
- `config/integration/organs.yaml`
- `scripts/body_witness_calibrate.py` (new)
- `services/orion-hub/static/js/physical-body-chip.js` (show "session live, 7 moves left")

## Non-goals

- Goal-seeking, maps, odometry, obstacle avoidance.
- Training the transition model, action bets from demonstrations, model influence on moves (Phase 5 offline half, Phase 8).
- Posterior learning on `act:traverse` (SHADOW lock).
- `world:body` attention publishing and sustained mission attention (Phase 7, issue #4767).
- Fresh look over the bus (issue #4768).
- Hub browser driving or a Hub arm button (needs Hub auth; parent open decision #13).
- E_STOP hardware (issue #4449).
- Autonomous or multi-step moves.

## Acceptance checks

Hardware, before any Orion move (attended, waits on Juniper):
0. Arm transcript from the real car on v2 firmware: the `t mode=rc ...` line(s) and the `t mode=stop steer=0 throttle=0 left=0 right=0 ...` line under one session, and the runtime log line for the lease going live. Posted on the build PR. Until then the v2 rest-state string on hardware is UNVERIFIED.

Unit (no hardware):
1. Gate: Orion request refused for each of `request_stale`, `lease_unknown`, `lease_ended`, `lease_expired`, `lease_moves_used`, `rc_proof_stale`, `too_soon` (including at once after a stick move), `effort_not_allowed`; each spends no move, opens no act and carries the `admission:` prefix; `too_soon` and `rc_proof_stale` carry `retry_after_s`; admitted with a live lease; busy while one is in flight (one at a time).
2. Lease: `arm` stays `pending_rc_proof` until telemetry shows rc then stop under one Uno session; fails after 60 s; ends on RC takeover (RC during an Orion move or within 3 s after), `idle` after 10 min with no Orion request and no RC activity, E_STOP, link loss, Uno session change, expiry, budget; never revives. RC activity between Orion moves does not end it. An Orion move more than 10 min after the last RC activity is refused `rc_proof_stale`, spends no move and leaves the session live. A restart with a blank store holds no lease.
3. Translation table pinned: every cell, no speed above 60, `ttl_ms == duration_ms`, duration outside 200..1000 rejected by the schema.
4. RC wins (firmware sim, `obp_sim.cpp`): Orion command running, RC sticks move: Uno mode `rc` at the next step, outcome `interrupted_manual_takeover`, session `ended`, act closes censored.
5. Acts: the first outcome of an admitted request carries two traverse acts with `act_id` equal to `stable_act_id` of actor `orion-body-runtime`, verb `traverse`, key `action_id` (and `<action_id>:motion_witnessed` for the second); sql-writer opens them in the outcome transaction; a replayed outcome opens nothing new; a refused request (any reason) opens no act.
6. Verb: refuses non-chat origins; refuses `no_session` and `effort_not_allowed` (before sending); passes `retry_after_s` to the model; never retries on timeout; returns `outcome_unknown`; makes no now read and no `record_use`. Manifest test `test_body_skill_classification.py` (6.2): inspect stays read-only and in the probe pool; traverse is actuating, opt-in, own family; both registries agree.
6b. Request schema: a payload with any removed field (`max_speed`, `timeout_ms`, `stop_conditions`, `goal_ref`, `state_ref`, `deadline_at`, `expected_outcome_ref`) fails validation; the runtime answers `request_invalid`.
6c. Retina pin (fake clock): two action_ids pinned 3 s apart keep two frames; an RC pin never evicts an Orion pin within its age; an Orion pin with no witness call expires at `duration_ms` + 5 s and answers `late_pair` `before_pin_expired`; Orion pins at t, t+3 s, t+6 s, t+9 s with no witness calls never fill the map (at most 2 live); with all slots full, the order is expired, oldest RC, then aged Orion.
6e. Demonstrations: an unlabeled demonstration spends no `moves_used`, has its own trace cap, and is absent from the calibration fit.
6f. Trouble end: an Orion outcome `failed` and one `timeout` each end the lease with `trouble:<status>` and a `session_ended` row; a completed move with `motion_observed` NULL does not; the next request is refused `lease_ended`. A now-label test: a revised, uncalibrated Orion-source row keeps "uncalibrated" in the shown label.
6d. Calibration script: excludes `wheels_up`, `confounder:` and `arm_proof` rows from the fit; holds out by session; prints no `why`.
7. Demonstration: rc telemetry stream produces one row with trace, cap and truncation; label attaches to the next demonstration only.
8. Gates: `check_integration_seam.py` passes with the new `exempt_read` text; `check_cortex_routing.py` shows no new bypass; schema registry, channel and env parity checks; migration auto-apply check.

Live (attended, Juniper at the car, after deploy):
9. One RC drive in an armed session: `embodied_action` row with `source='rc'`, non-empty `applied_trace` at a steady rate, samples back to (0, 0) after. Record the rate.
10. One Orion move from a chat turn, wheels down: the full trace in the proposal block, with one correlation id. `witness_reason` reads `uncalibrated` (honest) until `ORION_BODY_WITNESS_MIN_STRENGTH` is set.
11. RC takeover during an Orion move: `interrupted_manual_takeover`, session ended, censored act, `embodied_body_event` `session_ended`.
11b. Live trouble on real rows (not a stubbed now): during an Orion move, Juniper pulls the Uno USB cable. Expect the `embodied_action` row `failed` `serial_disconnect`, an `embodied_body_event` `session_ended` row with `ended_reason` `link_lost`, and the next verb call answers `no_session`. Then a `temporal_self_event` row with `source_kind = 'embodied_action'` holds the failed move, and another organ's now read (for example `prime`) can show it.
12. A 5 s RC drive gets a `witnessed` or `uncalibrated` pair, not `late_pair` (issue #4791 check).
13. After the fit set (≥30 pairs, ≥10 per label, earlier sessions): calibration table posted on issue #4744, graded only on pairs the fit never saw: the held-out session's `moved`/`not_moved` pairs, every `wheels_up` pair and every `confounder:` pair. Pass: no false "moved" on held-out `not_moved` or `wheels_up` pairs, and every confounder pair reads not moved or `weak_pair`. Then one Orion move reads `witnessed`. Phase 6 exit ("Orion observes the result") is met only here.
13b. After Juniper sets `ORION_BODY_WITNESS_MIN_STRENGTH`: read back one new stored row (`SELECT witness->>'threshold', witness_reason FROM embodied_action WHERE action_id = ...`) and see the value she set and `witnessed` (or `weak_pair`); a row stored before calibration still reads threshold NULL and `uncalibrated`.

## Recommended next patch

One implementation PR (after Juniper's go and decisions D1-D8), three deploy steps, consumer first:

1. Contracts (schemas, registry, the new channel in `channels.yaml` and `organs.yaml`) + migration v2 + the grant file + sql-writer (opens acts from outcomes, new columns) + durable-runs adapter rule.
2. Hermes: runtime (lease, RC proof, request subscriber, table, demonstrations) and Retina pin. Armed sessions and RC demonstrations work from here, before Orion can move. Start labeled sessions for issue #4744 at this step.
3. cortex-exec verb + `organs.yaml` exemption text. Then live checks 10-11b.

Why no gate fails between steps. All code lands in one PR, so CI sees producer, consumer and catalog together. There is no `scripts/check_bus_channels.py` in this repo. The CI gates that read `channels.yaml` (`check_integration_seam.py` rule 6 and the per-channel catalog tests) check that a channel is registered and owned, not that a live producer exists. At deploy time, a subscriber with no publisher just waits: Redis pub/sub has no such error. The live `check_single_consumer_channels.py` counts subscribers: zero before step 2 is a warning, one after.

Start with the runtime lease and its tests: every other piece is refused without it.
