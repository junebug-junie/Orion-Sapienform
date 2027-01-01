# orion-body-runtime

Pi-side runtime for Orion's physical ELEGOO body. **Hermes only.** It is the single owner of the Uno serial port and the single place that may send a motion command.

Design: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` §4.2–4.3, §5, §7.2, §21 Phase 2. Wiring: `docs/hardware/orion-body-wiring.md`.

**Do not deploy on athena or circe.** Athena post-pull rebuild and bring-up read `mesh-utilities/common/exclude_services.txt` (lists this service). Circe uses `include_services_circe.txt` and does not list it.

## What it does

Compose runs `python -m app.cli run`, a daemon that:

1. Opens `/dev/ttyUSB0` exclusively (`TIOCEXCL`). If the Uno is unplugged it reports the serial leaf `unreachable` (or `unknown` if never opened) and retries every 2 s. It does not crash-loop.
2. Opens a firmware session. The Uno resets when the port opens and prints `boot … proto=2 session=<hex>`. The daemon sends `hello`, and motion is refused until the reply arrives. An Uno still on v1.x firmware (proto 1) is reported honestly, and all motion is refused (`firmware_proto_1_reflash_required`).
3. Publishes `PhysicalBodyStateV1` on `orion:physical_body:state` on every change of mode, owner, fault, session or leaf availability. Otherwise it sends a heartbeat: every 1 s when not `SAFE_IDLE`, every 5 s when idle. Battery and E_STOP leaves are `not_fitted` (issues #4448 and #4449).
4. Gates every motion request (`app/motion_gate.py`). A request needs all of these: an open session, Uno telemetry younger than 0.5 s, no RC, no E_STOP, no fault, no command in flight, an in-range speed and TTL, and an `action_id` it has never seen. Orion-sourced motion also needs the live session lease (Phase 6, below): no lease id is refused `no_orion_lease`, and a lease id the Pi does not hold live is refused `lease_unknown`. The lease replaced the Phase 2 blank-store rule (`dedupe_store_blank_network_down` / `dedupe_authority_unavailable`): the lease lives in the Pi store, so a blank store holds none.
5. Follows each command to one terminal outcome on `orion:physical_body:outcome`. Possible outcomes are `accepted` → `applied` (Uno telemetry shows the command running) → `completed`, or `rejected` / `timeout` / `interrupted_manual_takeover` / `stopped_by_safety` / `failed`. It then sends `stop` and records the `action_id` for 24 h.
6. Writes every event to a SQLite outbox (`/data/body.sqlite`, named volume) before the bus. If Redis or the network is down, events wait and replay in order later. Old heartbeats (>10 s) are dropped instead of replayed. Change events and outcomes are never dropped.
7. Waits for a durable ack (Phase 4). orion-sql-writer stores each outcome in `embodied_action` and each change state in `embodied_body_event`, then publishes `PhysicalBodyStoredV1` on `orion:physical_body:stored` (also when the row already existed). A background thread listens for it; the control loop never waits on it. An outcome or change row is done only when its ack arrives. Until then it is republished after 60 s, then 120 s, doubling up to 1 h, and it is never pruned by age. When the bus comes back after a gap, every unacked row is republished once at once. Done rows are pruned 24 h after their ack. Heartbeats and changes without a `change_kind` are done when PUBLISH returns. Change kinds: `link_lost`, `link_restored`, `session_opened`, `control_changed`, `fault` (the first in `CHANGE_KIND_PRIORITY` is primary, the rest go in `change_detail.also`). Phase 6 adds `session_ended`, always as its own row. `ORION_BODY_REQUIRE_DURABLE_ACK=0` turns the wait off (Phase 2 publish-only marking). `app.cli status` shows `durable_lag_s` (age of the oldest unacked row) and `outbox_unacked`; the `pi` leaf carries `durable_lag_s` too. With an empty bus URL the lag grows, so "unconfigured" is visible (issue #4695).
8. On `docker stop` (SIGTERM) it fails any in-flight command, sends `stop`, and closes the port.

Nothing retries motion. A lost link fails the in-flight command. The firmware session check also refuses any command formed before a reboot or E_STOP.


## Camera and mic (Phase 3)

Spec: `docs/superpowers/specs/2026-12-08-body-car-phase3-perception-spec.md` §3.1, §3.3, D1.

- **Camera leaf.** A background thread polls `orion-body-retina`'s `GET /health` every 2 s (`app/retina_link.py`). The control loop only reads the cached answer, so a hung Retina cannot stall it. `app/senses.py camera_leaf` turns the newest ring frame age, as Retina reported it at poll time, into `observed` (< 2 s), `stale` (2-30 s) or `unreachable` (30 s, or Retina does not answer). The poll's own age is judged apart: an answer more than 10 s old reads `unreachable` (issue #4790: adding the 2 s poll age to the frame age made a live ring flip to `stale`). A camera flip republishes the state at once (it is in the state signature) but never writes a change row. `ORION_BODY_CAMERA_ENABLED=0` gives `expected_offline` and Retina is never called.
- **Mic and speaker leaf.** `senses.audio_leaf` reads `/proc/asound` every 5 s (never `arecord`). A USB `Capture:` section is the mic. A USB `Playback:` section is the speaker. The Pi headphone jack and HDMI have no `stream0`, so they are not the speaker. Docker masks the container's own `/proc/asound`, so compose binds the host's copy read-only at `/host/proc/asound`.
- **Motion witness.** After a drive reaches its terminal outcome, a worker thread calls `POST /witness {action_id, applied_at, ended_at}` (timeout 2 s) and attaches `witness_reason`, `motion_observed` and the `witness` dict to that outcome. The terminal outcome is enqueued in the thread's `finally`, so it is always emitted. The call is local HTTP: never a bus message and never an outbox row.
  - `gate_refused`: the gate or the Uno refused the command; no call.
  - `policy_off`: camera off by policy; no call.
  - `device_down`: Retina did not answer, the ring is empty or stale, or the thread crashed.
  - `late_pair` / `uncalibrated` / `witnessed`: what Retina answered. `motion_observed` is set only with `witnessed`; every other reason keeps it null, never false.
  - `applied_at` is the time telemetry first showed the command applied. Without it (a `timeout`), the send time is used; `witness.anchor` says which.
- **Network.** Both containers join the `orion-body-net` bridge network, created by this compose file. Deploy this service first; then `orion-body-retina` can join. This service publishes no port. Retina publishes its HTTP on the Pi's Tailscale address (port 8733) for the roam planner and the Hub panel; the runtime itself keeps using `orion-body-net`.
- Until `ORION_BODY_WITNESS_MIN_STRENGTH` is set from the labeled attended pairs (issue #4744), every witnessed drive reads `uncalibrated` with `motion_observed` null.

## Orion sessions (Phase 6)

Spec: `docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md` §6.1, §6.3, §6.4, §6.5. Code: `app/session.py` (lease and demonstration facts), `app/runtime.py` (the wiring), `app/motion_table.py` (speeds).

Orion may ask for one small move at a time, only inside a session Juniper arms at the car. RC always wins.

```bash
cd services/orion-body-runtime
./attended_session.sh --i-am-present --minutes 15 --moves 10   # arm, then move the RC sticks once and let go
./attended_session.sh --label moved                            # label the next RC drive or nudge (dropped if unused after 120 s)
./attended_session.sh --end                                    # end the session now
```

**The lease.** `arm` mints `session:<who>:<uuid>` on the Pi, in memory and in the SQLite store. It is `pending_rc_proof` until the runtime sees a `t mode=rc` line and then a `t mode=stop steer=0 throttle=0 left=0 right=0` line, within 60 s, under the Uno session that was open at arm time. Then it is `live`. The proof shows the RC override path works right now. It does not prove the motors work, and it does not prove who holds the transmitter. The script waits for the proof and exits 0 when the lease is live. The lease is on state as `orion_session` (`lease_id`, `who`, `status`, `armed_at`, `live_at`, `expires_at`, `moves_used`, `moves_max`, `ended_reason`).

**Arm refusals.** `orion_command_disabled`, `operator_not_present`, `session_already_armed`, `command_in_flight` (a command has not reached its outcome yet), `rc_sticks_in_use` (an RC drive from an older session is still running: let go of the sticks, then arm), `minutes_out_of_range`, `moves_out_of_range`, `link_not_ready`, `telemetry_stale`, `estop_latched`.

**Ends.** An ended lease never revives; a new session needs a new arm. Each end publishes one state row with `change_kind=session_ended`, `change_to=<reason>` and `change_detail={lease_id, who, moves_used, moves_max}`.

| reason | when |
|---|---|
| `ended_by_operator` | `--end`. An Orion move still running is stopped at once; its outcome reads `failed` / `session_ended_by_operator` |
| `rc_proof_missing` | no RC proof within 60 s of the arm |
| `expired` | the minutes ran out (counted from the arm) |
| `moves_used` | the last move of the budget reached its outcome |
| `idle` | `ORION_BODY_SESSION_IDLE_S` with no Orion request and no RC activity |
| `rc_takeover` | RC started during an Orion move, or within 3 s after one ended |
| `estop` | the Uno reports E_STOP |
| `link_lost` | the serial link dropped (this wins over `trouble:failed` for the move it killed) |
| `uno_session_changed` | the Uno rebooted or rotated its session |
| `runtime_restart` | the daemon stopped, or started and found a stored lease still open |
| `trouble:failed` / `trouble:timeout` | an Orion move ended `failed` or `timeout` |

A completed move that nobody witnessed (`motion_observed` null) never ends the lease.

**Requests.** The runtime subscribes to `orion:physical_body:action_request` (`PhysicalBodyActionRequestV1`, sent by orion-cortex-exec). The listener thread only queues the message; the control loop decides. Redis pub/sub does not replay, so a request sent while the daemon was down is lost. Admission order:

1. The request: schema and `body_id` (`request_invalid`), then `requested_at` within 5 s of the Pi clock (`request_stale`). An invalid payload is answered only when its `action_id` can be read; otherwise it is logged.
2. The lease: `lease_unknown`, `lease_ended`, `lease_expired`, `lease_moves_used`. Then RC activity within `ORION_BODY_RC_FRESH_S` (`rc_proof_stale`: the session stays live, Juniper moves the sticks once). Then 3 s since the last Orion move ended and since the last `mode=rc` line (`too_soon`).
3. `effort=medium` while the witness is uncalibrated: `effort_not_allowed`.
4. The motion gate, the same one a nudge passes (`gate:busy` while a move is in flight: one at a time).

A refusal at steps 1 to 3 is a `rejected` outcome with reason `admission:<word>`. It spends no move, opens no act and sends nothing to the Uno. `too_soon` and `rc_proof_stale` carry `retry_after_s`. A gate refusal keeps the `gate:` prefix and also spends nothing. An admitted move logs `motion admitted action_id=orion-...`, spends one move, and its first outcome row carries both traverse acts (`traverse_acts`, built by `orion/grammar/body_act_build.py`); orion-sql-writer opens them with that row. Every outcome row of an Orion action carries `source=orion`, `who=orion`, `why` and `orion_session_id`.

**Speeds.** Only from the one shared table (`orion/embodiment/body_motion_table.py`, wrapped by `app/motion_table.py`): `low` is 110, `medium` is 150 (raised from 40 and 60 on 2026-12-25: the old values did not visibly move the car; the new ones are UNVERIFIED on the car), `ttl_ms` is the request's `duration_ms` (200 to 1000). No request field, model or env key supplies a speed. On a v2.0 Uno (cap 120) `medium` is refused, not cut.

**RC demonstrations.** Inside an armed session, each RC drive is stored as one outcome row: `action_id rc-<lease_id>-<n>`, `source=rc`, `status=completed`, `reason=rc_demonstration`, `demo_kind` `arm_proof` (the proof wiggle) or `drive`, and `applied_trace` (`[t_ms, left, right]` per `mode=rc` line, then the rest sample). The trace is cut at 30 s or 599 samples and the row then says `trace_truncated`. State shows `RC_TEACH` while one is recorded. A demonstration never spends a move and opens no act. A label set with `--label` goes to the next drive or nudge only, as `human_label` with `label_by`; the arm-proof row never takes it. Link loss mid-drive gives `failed` / `serial_disconnect` with the partial trace. A nudge inside a session also carries `orion_session_id`.

**Retina.** The runtime calls `POST /witness/pin` when an Orion command is applied and when an RC drive starts, on a worker thread, so a long drive still gets a before frame (issue #4791). `camera.value.witness_calibrated` on state is true only when Retina's `/health` reports a `witness_threshold`.

| env key | default | meaning |
|---|---|---|
| `ORION_BODY_ORION_COMMAND_ENABLED` | `1` | `0` refuses the arm op (`orion_command_disabled`). No lease means no Orion move and no demonstration. |
| `ORION_BODY_SESSION_MAX_MIN` | `30` | Longest session an arm may ask for (default at arm: 15). |
| `ORION_BODY_SESSION_MAX_MOVES` | `20` | Largest move budget an arm may ask for (default at arm: 10). |
| `ORION_BODY_SESSION_IDLE_S` | `600` | Idle end. Capped at 600. A slow chat turn can take over 5 minutes to reach its tools. |
| `ORION_BODY_RC_FRESH_S` | `600` | How recent the last RC activity must be for an Orion move. Same as the idle window, so a slow chat turn is not refused as `rc_proof_stale`. |

Roll back: do not arm (instant), or set `ORION_BODY_ORION_COMMAND_ENABLED=0` and restart the daemon.

## Free roam (2026-12-25)

Spec: `docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`. Code: `app/roam.py`, wired into `app/runtime.py`. Shapes: `orion/schemas/physical_body_roam.py`.

Orion drives the car by themselves, from the camera, while a **roam window** is open. Juniper opens the window from the Hub panel or at the Pi. Nobody has to stand at the car. RC still wins in the firmware, and that is the safety layer (the waiver is in `docs/hardware/orion-body-wiring.md` section 5).

**The window.** `open_window` mints a lease `window:<who>:<uuid>`. It is live at once, with no RC proof. It has a length (1 to 240 minutes; the Pi CLI's default is 30) and a speed ceiling (default 200, or the firmware cap when that is lower; never above the cap). It does not idle out. One window or one armed session at a time. An armed `session:` lease keeps every Phase 6 rule and refuses a roam (`session_lease_no_roam`). Inside a window:

- Orion's single moves (`body.traverse`) need no fresh RC line and wait 1 s between moves, not 3. `medium` is allowed without the witness calibration; the limit is the window's speed ceiling.
- RC drives are still recorded as demonstrations. RC, a failed move or a link fault do not close the window. Only `close_window`, its end time, a lost link, a Uno reset or e-stop do.

**A roam.** A `start` on `orion:physical_body:roam:request` names the window's `lease_id`, an intent and a reason. The loop then runs about four times a second:

1. Read Retina's `/nav` answer (polled on its own thread while a window is open): nine free-floor numbers and the view shift.
2. `reflex(state, seen, paces)` decides the two motor speeds. It is a pure function. Open floor: drive at the pace speed. Less floor ahead: slower, and turn toward the freest side (a turn only slows the inner wheel). Floor ahead under 0.25: no forward motion, turn in place until it is over 0.40. No frame newer than 0.5 s, or `floor_seen` false: stop and hold. A lit frame that is one blurred surface (`close_up`): something is at the nose, all nine sectors read 0, so turn in place. If the turn does not clear the picture and no view shift can be measured, the roam ends `camera_blind` after 3 s; the car does not back out blind. Motors on and the view still for 1.5 s (a tick's shift under `STALL_SHIFT_PX`, currently 0.5 px in a 0.25 s tick from `orion/embodiment/roam/pace_policy.py`): stuck, so back up 0.6 s and spin 0.6 s.
3. Send one `m` line with a 600 ms TTL and a new `seq`. The next line replaces it in the firmware with no stop between. If the loop hangs, the TTL stops the car.

**The eyes** (front distance sensor, firmware v2.2) cap the three middle sectors, so "ahead" is the worse of what the camera and the eyes say. Under 30 cm of room: no forward motion, turn in place until there is more than 40. Under 80 cm: slower, and turn to the more open side. They can stop the car and can never open a way the camera calls blocked. The nearest reading of the last 0.5 s counts, so one missed ping does not open the way. A near reading while the car drives forward is acted on at the next loop, not up to 0.25 s later. No reading for 0.5 s, or firmware without the sensor: the slow pace, on the camera alone. Eyes that answered in this roam and then stay silent for 2 s more end it (`eyes_lost`): a sensor that worked and stopped is a fault, not a car without one. Eyes that never answered leave the roam running at the slow pace, so a roam started after such an end goes slowly. Events on the segment: `near` (cm, when the eyes and not the camera stopped the car), `close_up`, `eyes` (`lost` or `back`). The readings on the car are in `docs/hardware/orion-body-wiring.md`; the three distances are chosen, and how far the car rolls on is UNVERIFIED until a roam with sensor rows is read (`services/orion-body-roam/evals/stopping_distance.py`). The eyes look straight ahead: a corner of the car can still touch a thing beside it.

A `steer` (from the planner) only leans the reflex: `bias` -1..1, a pace word (`hold`, `slow`, `cruise`, `fast`) and how long it holds. The newest steer wins; an expired one is dropped. One asked for more than 3 s before it arrives is refused (`request_stale`) and leaves the steer in force alone, so the Pi and athena clocks must agree to within that. A steer never carries a speed, and the reflex still stops for a wall. The status names each decision that got the car stuck in this roam: the one in force when the trouble behind an escape began (`stuck_decision_ids`), so the planner can tell Kev which choice got the car stuck.

**Paces.** `slow` 110, `cruise` 150, `fast` 160 (`ROAM_PACE_SPEEDS` in the shared table), each cut to the window ceiling. Those three are fitted, not picked: `orion/embodiment/roam/pace_policy.py` carries the numbers with the fit id and sample counts they came from, and `scripts/check_body_roam_pace_policy.py` re-derives them from the newest row of `body_roam_motion_model` and says what moved. Nothing at run time reads the fit: this process has no database, and the spec says no model supplies a speed. A number changes by PR, never by push. **Learning:** when a pace speed shows no view shift for 1 s on open floor, the Pi raises that pace's floor by 15 for the rest of that roam, at most two steps above its stored value in one roam and never above the ceiling. Past that, stillness is stuck, not too slow. The raised floor is stored in SQLite (`meta` rows `roam_floor:<pace>`) only after the camera saw the car move at it for four ticks running, so the next roam starts from it. A car held off the floor, or pinned against a thing, shows no shift at any speed: its floors rise for that roam, the roam ends `stuck`, and nothing is stored. A raise made with a thing at the nose (eyes under 30 cm, or `close_up`) is kept for that roam only. `roam forget` clears what is stored. Each raise is a `learned` event on the segment.

**How a roam ends.** Always with a `stop` line, a last segment and a status with `phase=ended`. It never resumes by itself.

| reason | when |
|---|---|
| `rc_takeover` | a `mode=rc` telemetry line (the sticks) |
| `stopped_by_juniper` / `stopped_by_orion` | a stop from the panel or the Pi / from Orion |
| `window_closed` / `window_expired` | the window was closed / ran out |
| `time_up` | the roam's own `max_seconds` (default 600) |
| `stuck` | three escapes inside 60 s. Turning in place for 4 s with no rise in the free floor ahead counts as one |
| `camera_blind` | no usable frame for 5 s, or motors on with no measured view shift for 3 s (the stuck rule cannot see then) |
| `eyes_lost` | the front distance sensor answered in this roam, then gave no reading for 2.5 s. sql-writer, orion-body-roam and Hub must know this word before the car says it, or the last segment is refused |
| `bus_lost` | nothing reached the bus for 10 s, or a request listener was off the bus for 3 s (a STOP could not arrive). A listener that hears nothing from Redis for 6 s, not even an answer to its ping every 2 s, counts as off |
| `link_lost` / `uno_session_changed` / `estop` | the serial link, a Uno reset, the e-stop |
| `fault` | a Uno fault bit, a refused or unanswered motor line, a loop error |
| `runtime_restart` | the daemon is stopping, or it died in the middle of the roam and the next start closed it (below) |

**The car's own sensors** (firmware v2.2). Every reading during a roam is stored with its segment as `sense_trace`: `[t_ms, dist_cm, line_left, line_middle, line_right, acc_x_mg, acc_y_mg, acc_z_mg, turn_x_dps, turn_y_dps, turn_z_dps, volt_raw]` (`ROAM_SENSE_COLUMNS`), about 15 rows a second. `null` means not read, `dist_cm` -1 means nothing within 2 m. Each segment also has one `senses` event: the firmware, how many readings it kept, how many it left out past 900 (`cut`) and how many arrived damaged. So an empty `sense_trace` explains itself. `app.cli status` shows the newest reading under `senses`. Of these only `dist_cm` steers the car (see "The eyes" above). sql-writer and orion-body-roam must know the field before the car sends readings, or every segment is rejected and lost. A segment with no readings leaves the field out. After a roam's first escape the status also carries `stuck_decision_ids`, on any firmware, so Hub and orion-body-roam must be new before this runtime. A sensor line that was damaged on the wire (its `x=` does not match) or holds a number no sensor can read is dropped.

**Her hand holds.** No E_STOP is fitted, so the remote and STOP are the stops Juniper has. After a roam ends `rc_takeover` or `stopped_by_juniper` (and after any STOP from the panel), a roam start by Orion is refused `held_after_<reason>`. A roam start of hers, or a new window, clears it. Orion's single moves in the window are held the same way (`admission:held_after_<reason>`); a jog of hers clears it too. A stop also cancels a start, jog or open_window that was still waiting for the loop when it arrived (`stop_arrived_first`). A stop or close_window the Pi cannot read as a valid request (a field from a newer Hub) still stops the car. Her roam stop ends the running roam whichever roam id it names.

**Juniper decides.** The hold after STOP or a remote takeover goes beyond the spec text. The spec says only that the sticks and STOP end the roam, and that "a roam Orion stopped is not restarted for them". The hold was added in code review because no E_STOP is fitted: without it Orion could drive again 3 s after she let go of the stick. If she wants Orion free to start again by themself, remove `Lease.orion_hold` (`app/session.py`) and its three readers.

**A roam cut by a crash.** While a roam runs, the store keeps one small record of it (`meta` row `open_roam`), written at the start and with each segment, never more often. The last segment clears it in the same transaction. When the daemon starts and the record is still there, it queues one closing segment: `roam_ended_reason=runtime_restart`, an empty trace, `driven_share` 0, `started_at` = `ended_at` = the last stored moment, and one event `end_not_observed`. So up to 30 s of driving before the crash is not in the record, and the segment says the end was not seen. This holds when the process dies. A power cut is weaker: the store does not force each write to the SD card (`synchronous=NORMAL`), so the last writes can be lost, and then the ending can be missing or say `runtime_restart` for a roam that had just ended.

**What is stored.** One `PhysicalBodyRoamSegmentV1` per 30 s of roam (and one at the end), through the same outbox and durable ack as outcomes (event id `pbr-<segment_id>`). It holds a trace of about four samples a second (`[t_ms, left, right, ahead_pct, shift_x10, phase]`; -1 means no fresh frame or shift not measured), the events and the steer decision ids. `PhysicalBodyRoamStatusV1` goes out about once a second while a window is open, and at once on a phase change. Status lines are never stored and never enter the outbox. `left` / `right` on it are what the motors were last told: the roam's speeds, or those of a jog or single move while it is in flight.

**Operator ops** (`orion:physical_body:operator_request`, answered on `orion:physical_body:operator_reply`): `open_window`, `close_window` (ends the window; with no window it ends the session armed at the car, live or waiting for its stick proof, as `ended_by_operator`, motors stopped first; with neither it answers `no_window`), `stop` (always writes a stop line; never dropped from the inbox; the panel repeats it under one `request_id` until it is answered, and each copy only adds a stop line and a reply), `jog` (one move at any speed up to the window's speed ceiling, 100 ms to 5 s; it ends with the window, stored as an `attended_operator` outcome with `via:roam_window`; long jogs re-send the line, with no stop between), `label` (re-sends the stored terminal outcome with her label; `labelled_at` is when she asked, so the later of two labels can be told apart), `talk` (records the mic for N seconds and sends the clip to Hub like `app.cli talk`; needs `ORION_BODY_TALK_ENABLED`; the reply means the clip was sent, not that Orion answered; from then on Talk can be pressed again, and the answer plays when it comes, see "Explore-talk at the car").

**At the Pi** (inside the container, e.g. `docker exec orion-orion-body-runtime python -m app.cli roam-status`):

```bash
python -m app.cli window open --minutes 60 --ceiling 200
python -m app.cli roam start --intent "look around the room" --why "first roam" --seconds 300
python -m app.cli roam-status
python -m app.cli roam stop
python -m app.cli window close
python -m app.cli roam forget      # clear the learned pace floors (--pace slow: only that one)
```

| env key | default | meaning |
|---|---|---|
| `ORION_BODY_ROAM_ENABLED` | `1` | `0` refuses `open_window`, every roam start and every jog (`roam_disabled`). Phase 6 sessions are not touched. |

**Deploy order on Hermes.** Nothing here was run on the Pi; all of it is UNVERIFIED there.

1. sql-writer and the migration on athena first (PR B), so segments have a table and get acked.
2. `orion-body-runtime` on Hermes (it creates `orion-body-net`). This stops the daemon for the length of a rebuild; an armed session ends `runtime_restart`.
3. `orion-body-retina` on Hermes (`/nav`, `/frame.jpg`, port 8733 on Tailscale). The camera is closed while it rebuilds.
4. Flash firmware v2.1 (`firmware/orion-body-uno/README.md`). Stop the daemon first: it owns the port. Until this is done the car is capped at 120 and `open_window` with a ceiling above 120 is refused.
5. Check: `roam-status` shows `speed_cap: 255`, `roam_enabled: true`, and `nav.free` with nine numbers. Open a window, start a roam with the wheels off the ground first.

**Roll back.** Close the window (instant). Or set `ORION_BODY_ROAM_ENABLED=0` and restart the daemon. Firmware v2.1 can stay: the old runtime never asks for more than 120.

## Firmware

`firmware/orion-body-uno/orion_body_uno_v2/` (protocol v2). The daemon refuses motion on v1.x.

The build decides the speed cap. v2.0 clamps at 120, v2.1 and v2.2 at 255. v2.2 also prints the sensor line. The daemon reads the build from the Uno's hello reply (`fw=`) and never sends a v2.0 Uno a speed above 120: the request is refused (`gate:range`, `admission:above_speed_ceiling`, or `ceiling_above_firmware_cap` on a window). So the new runtime is safe on the old firmware, only slow. Flash v2.1 to get the roam speeds: `firmware/orion-body-uno/README.md`. `status` and `roam-status` print `speed_cap`.

## Attended nudge (operator present, wheels clear)

```bash
cd services/orion-body-runtime
./attended_nudge.sh --left 110 --right 110 --ttl-ms 200 --i-am-present
```

This runs `docker exec … app.cli nudge`. It talks to the daemon over `/run/orion-body/control.sock`, so the daemon keeps the port. The nudge prints the terminal outcome as JSON and appends one line to `/data/body_drive_log.jsonl`. On the bus the drive shows as `HUB_MANUAL` / `hub_lease` with lease id `attended:<who>:<correlation_id>`. That is the human manual lease until the Hub lease ships. Attended only until the E_STOP latch is fitted (issue #4449).

Status of the running daemon: `docker exec orion-orion-body-runtime python -m app.cli status`.

## Explore-talk at the car (spec 2026-12-11, PRs #5022/#5093)

`python -m app.cli talk` holds-to-talk into Hub `/ws` and plays Orion's reply on the Jieli speaker. While a clip plays the client keeps reading, so Hub's short chime is dropped when a newer clip is already here or when it waited longer than `play_within_sec`; it still reports `playback_done` with `ok: false` and the reason. A reply holds the one speaker from its first part to its last (a lock file in the container's `/tmp`, so it holds between processes too). None sounds while the mic records: a reply waits, and a part that was already sounding is cut off and played again after. Two words from Hub change that. `{"kind": "tts_drop", "correlation_id": …}` ends a reply: the part that sounds stops, and nothing more of it plays. `ends_if_cut` on a part means it is for Juniper alone: a press of Talk ends it, and it does not play again. Both report `ok: false` with the reason `dropped`. Three lanes:

- **The panel's Talk button** (`app/talk_once.py`): one clip, its own socket. It listens until the answer has played, not for a fixed time: a full turn takes minutes. It stops early when Hub refuses the clip or ends the turn without speech, when the socket closes, when the window that it was pressed in ends, or after `longest_turn_sec`, Hub's own limit from its first frame. The daemon log says which: `talk ended … why=answer_played` (or `answer_cut_short`, `speaker_failed`, `no_spoken_answer`, `hub_refused`, `socket_closed`, `lease_ended`, `no_answer_in_time`). Hub speaks a car turn only on the socket the clip came on. When that socket closes, the turn still ends and its text is in her Hub thread, but the car does not say it. Hub runs the clip as Orion's full turn in her open thread; it decides that itself, so the clip names no `mode`. The hand-run lane below is the same. Such a turn can not move the car. Both lanes send `speech_ended_ms_ago`, the time since the recording stopped.

- **Hand-run hold-to-talk** (what the attended test uses): needs a TTY — two Enters start and send one clip. Requires a live session lease and both switches (`ORION_BODY_TALK_ENABLED`, Hub's `HUB_EXPLORE_TALK_ENABLED`). Run it from the laptop: `ssh hermes` then `docker exec -it orion-orion-body-runtime python -m app.cli talk`.
- **Supervised clock-only** (`talk --clock-only`): never records, idles through switch-off and unarmed sessions, follows the live lease. This is what answers Hub's quiet-clock lines at the car. Started at boot on Hermes by `deploy/systemd/orion-body-talk.service` (`Restart=always`, `docker exec … talk --clock-only`) — install it once: copy the unit, `systemctl daemon-reload && systemctl enable --now orion-body-talk`. If it dies, Hub sees a socket drop: the clock moves to another open car socket, or stops when there is none, and any in-flight line gets a `playback_line_unresolved` row.

Audio devices are card NUMBERS (`ORION_BODY_AUDIO_CARD` play, `ORION_BODY_AUDIO_MIC` capture), checked against `/host/proc/asound/card*/stream0` at use time; unset or moved numbers refuse rather than play/record on the Pi jack or HDMI. The device that accepted each line rides on Hub's playback rows; the card that captured each clip rides the clip upload and gets its own `capture_device_reported` row in Hub's tick log (the old "the Pi log carries it" was only ever true in the hand-run terminal, and not durably).

**Deploy order on Hermes (matters):** re-apply `services/orion-sql-db/manual_migration_explore_talk_v1.sql` on the DB **before** deploying this Hub build. The live table's decision CHECK is swapped idempotently by that file; if new code runs against the old CHECK, every new decision row is silently dropped (`explore_talk_tick_store_failed`). Hub now also logs `explore_talk_decision_check_stale` at boot when it detects exactly that mismatch, and sweeps dispatched-but-never-resolved lines to `playback_line_unresolved` (reason=hub_restart) at startup.

**`.env` keys changed meaning in this PR:** `ORION_BODY_AUDIO_MIC` is a bare card NUMBER (`1`), not the old `plughw:1,0` string — an old-format value refuses with a message that says so. `ORION_BODY_AUDIO_CARD` must name a plugged-in USB playback card; unset refuses playback outright.

**Acceptance plan (first live run — nothing here has run on Hermes yet; the tick table is empty until then):**
1. Re-apply the migration (above), then deploy Hub.
2. Install the unit on Hermes: `sudo cp deploy/systemd/orion-body-talk.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now orion-body-talk`.
3. Check it is up: `systemctl is-active orion-body-talk` → `active`, and Hub logged `clock_armed` for the live lease.
4. Arm a session, wait out the quiet gap; expect `spoke` → `playback_line_dispatched` → per-chunk `playback_device_accepted` rows with a `device` stamp → one `playback_line_complete`.
5. Kill the talk process mid-line (`docker exec … pkill -f "app.cli talk"`): expect `socket_dropped` plus `playback_line_unresolved`; systemd restarts it and the clock re-arms.

## Readers

orion-hub subscribes to both channels and serves `GET /api/physical-body/state`. That route applies the freshness rule in `orion/embodiment/physical_body_freshness.py`: `never_published` / `live` (≤12 s) / `stale` (≤60 s) / `unreachable`. Old values are kept and never zeroed.

## Tests

Free roam: `tests/test_roam_reflex.py` (the pure reflex) and `tests/test_roam.py` (window, loop, every end reason, steer, segments, learning, jog, label, talk, CLI), on the same firmware-core rig.

```bash
cd services/orion-body-runtime && PYTHONPATH=. pytest tests -q
```

`tests/test_runtime_safety.py` compiles `firmware/orion-body-uno/tests/obp_sim.cpp` with g++. That file includes the same `orion_body_proto.h` the Uno runs. The runtime is then driven against the real firmware rules: no motion before hello, replay refused, reboot kills old commands, reconnect never resends, RC takeover, TTL expiry, E_STOP rotation and RC re-arm, and a bus outage does not block a local stop. The Phase 6 tests use the same sim with a fake clock (`tests/p6.py`): `test_session_lease.py` (arm, RC proof, every end), `test_orion_admission.py` (each refusal, acts, trouble end, pins), `test_rc_demonstration.py` (trace, cap, labels), `test_motion_table.py`, `test_cli_session.py`. CI also compiles the sketch with `arduino-cli` for `arduino:avr:uno`.
