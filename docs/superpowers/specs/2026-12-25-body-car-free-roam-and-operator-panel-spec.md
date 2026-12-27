# Body car: free roam, learning, and the Hub embodiment panel

- Date: 2026-12-25
- Status: build spec. Juniper asked for the build on 2026-12-25. Three pull requests share the contract in this file.
- Parent: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. Earlier phases: `2026-12-09-body-car-phase6-command-mode-spec.md`, `2026-12-11-body-car-explore-talk-spec.md`.
- Contract code: `orion/schemas/physical_body_roam.py`, `orion/bus/channels.yaml`.

## Arsonist summary

The car does not roam today. Each move is one chat turn, at most one second, at motor power 40 of 255. On 2026-12-25 Orion made four such moves and nothing visible happened. Nothing lets the camera steer.

This build gives the car three layers, split by how fast each must be:

1. **Reflex, on the Pi, 4 to 10 times a second.** The camera says where the floor is free. The Pi drives there, slows near things, backs out when stuck. It needs no network.
2. **Gut, off the car, every few seconds.** A planner looks at one frame, names what is there, checks whether the place is new, and asks Kev which way Orion goes. The answer is a steer: a lean left or right and a pace word.
3. **Choice, Orion's own, whenever.** Orion starts, stops, or re-aims a roam in words ("find the door"). That is a cortex verb, a traced act.

Every stretch of driving is stored with what the motors were told and what the camera saw. The car learns from those rows what each speed actually does.

Juniper watches and steers all of it from one Hub panel.

What changes, as proposal mode asks:

- **Capability:** Orion can drive continuously, steer by sight, and choose to roam, inside a time window Juniper opens from Hub. She does not have to be at the car.
- **Data:** motor traces, camera frames looked at by the planner (already the percept store's kind of data), captions, a place memory of image embeddings, Kev's choices.
- **Privacy:** none between Juniper and Orion. The car camera view leaves the Pi over Tailscale only. The room is not recorded: the planner keeps one frame per decision.
- **Trace:** one roam that shows a status stream, stored segments, Juniper's label that the car moved, stored decisions with a Kev choice, and the same roam in the Hub panel. Camera shift is stored beside the label. It is not evidence of motion by itself: it is not calibrated.
- **Dangerous failure:** the car drives blind, drives after STOP, or falls down a drop. See "Safety".
- **Roll back:** close the window (instant). Or `ORION_BODY_ROAM_ENABLED=0` on the Pi.

**This reverses an earlier decision.** `docs/hardware/orion-body-wiring.md` said no unattended motor command until the E_STOP button is fitted or Juniper waives it in writing. Her words on 2026-12-25: "I want them to roam around and don't have time to supervise everything." The wiring doc records that as the waiver. The E_STOP button is still not fitted.

## Current architecture

- **Pi runtime** (`services/orion-body-runtime`, Hermes): one command in flight, then `stop`. A move needs a session armed at the car with a remote-stick proof, at most 20 moves, 3 s apart. Speeds come from `orion/embodiment/body_motion_table.py`: low 40, medium 60.
- **Firmware** (`firmware/orion-body-uno/orion_body_uno_v2`): speed is the raw PWM value (0 to 255) and is capped at 120. The remote always wins. A motor command lives at most 1 s. A new command replaces the old one with no stop between.
- **Evidence the speeds are too low:** rows of 2026-12-25 07:39 to 07:54 UTC in `embodied_action`: four Orion moves at 40, witness `uncalibrated`. Orion's own note on the last: "RC barely moved". Whether any wheel turned is UNVERIFIED.
- **Camera** (`services/orion-vision-retina/app/body_ring.py`, container `orion-body-retina`): 640x480 at 5 frames a second into a 3 s ring in memory. No route returns a picture. Frames leave the Pi only around a drive.
- **Vision on athena**: GroundingDINO, SigLIP, a Qwen2-VL caption lane. About 0.5 to 2 s a frame. No depth model anywhere.
- **Kev** (`services/orion-kev`, circe): typed choice questions over a text state, about 0.3 s. Text only.
- **Hub**: a body chip, `GET /api/physical-body/state`, no camera view of the car, no move history, no way to send the car anything from a button.

## Missing questions

1. Can the car reach stairs or a drop? The camera reflex is not a reliable drop detector. Until Juniper answers, the panel's start dialog says so.
2. Is the car battery charged? Full remote stick "barely moved" on 2026-12-25.

Neither blocks the build.

## Proposed schema / API changes

### Bus (all new; nothing existing changes shape)

| Channel | Shape | From | To |
|---|---|---|---|
| `orion:physical_body:operator_request` | `PhysicalBodyOperatorRequestV1` | orion-hub | orion-body-runtime |
| `orion:physical_body:operator_reply` | `PhysicalBodyOperatorReplyV1` | orion-body-runtime | orion-hub |
| `orion:physical_body:roam:request` | `PhysicalBodyRoamRequestV1` | orion-cortex-exec, orion-hub, orion-body-roam | orion-body-runtime |
| `orion:physical_body:roam:status` | `PhysicalBodyRoamStatusV1` | orion-body-runtime | orion-hub, orion-body-roam, orion-cortex-exec |
| `orion:physical_body:roam:segment` | `PhysicalBodyRoamSegmentV1` | orion-body-runtime | orion-sql-writer, orion-body-roam |
| `orion:body_roam:decision` | `BodyRoamDecisionV1` | orion-body-roam | orion-sql-writer, orion-hub |

The segment's durable ack rides the existing `orion:physical_body:stored` with event id `pbr-<segment_id>`.

### The roam window

Juniper opens a window from the panel: minutes (up to 240) and a speed ceiling. The Pi mints a lease `window:<who>:<uuid>`. It is live at once, with no stick proof. It shows on `PhysicalBodyStateV1.orion_session` like any lease, so every reader that knows a lease keeps working. In a window:

- A roam may run (`roam:request` start). One at a time.
- Orion's single moves (`skills.body.traverse.v1`) work too, with no stick-freshness rule and a 1 s gap.
- The move budget is the window's time, not a count.

A lease armed at the car (`session:`) keeps every Phase 6 rule. A roam does not run in it.

### The Pi reflex (pull request A)

`orion-body-retina` adds, on the Pi's Tailscale address, port 8733:

- `GET /frame.jpg`: the newest JPEG. Header `X-Frame-Ts`.
- `GET /nav`: `{ts, frame_age_ms, free: [9 numbers 0..1], shift_px, floor_seen}`.

`free` comes from appearance-based floor detection (Ulrich and Nourbakhsh, 2000): the strip of image right in front of the bumper is taken as floor; each column is free up to the first row that does not look like that floor. It runs in numpy at 160x120. `shift_px` is the phase-correlation shift between the last two frames, which the motion witness already computes.

The runtime adds a roam driver beside the single-command path:

- It sends a motor line 4 times a second with a 600 ms life. A crash, a hang or a lost serial line stops the car within 0.6 s.
- Speeds: pace words map to speeds in the Pi table (slow, cruise, fast), scaled down as the free floor ahead shrinks, never above the window ceiling. The turn comes from where the free floor is widest, leaned by the steer in force.
- Stuck: motors on and camera shift near zero for 1.5 s. Then escape: back up, turn toward the freer side. Three escapes in 60 s are tried; a fourth ends the roam (`stuck`). Each goes further than the last, and one soon after another turns the other way (changed 2026-12-27, numbers in the runtime README).
- Nose: a fresh frame that shows no floor, right after driving, means a thing at the bumper hides it. Hold 0.5 s, then escape, once. If no floor came into view during it, hold: a dark room looks the same, and the roam ends `camera_blind`. A stale frame always holds.
- Learning on the Pi: when a pace speed gives no camera shift on open floor, the Pi raises that pace's floor speed a step and keeps the number in its store. This is how the car finds the speed that moves it.
- One `PhysicalBodyRoamSegmentV1` per stretch of at most 30 s.

Firmware v2.1 raises the cap to 255. `body_motion_table.py` raises low to 110 and medium to 150. Those two numbers are UNVERIFIED until a labeled run from the panel.

### The planner (pull request B)

A new small service, `orion-body-roam`, on athena. While a roam runs it repeats, every `BODY_ROAM_PLAN_PERIOD_S` (default 3):

1. Fetch `/frame.jpg` and `/nav` from the Pi.
2. Detect things (GroundingDINO; the prompt adds any thing the intent names). Caption (Qwen2-VL). Embed (SigLIP).
3. Place memory: the nearest remembered place by embedding. Far from all: a new place. Novelty is that distance (count-based exploration; Bellemare et al., 2016).
4. Build up to five options (left, ahead, right, turn around, hold), each with free floor, novelty, things seen, and whether it holds the intent's target.
5. Ask Kev one `choice` question: the intent, the options, the last few choices.
6. Send the steer. Store the `BodyRoamDecisionV1`.

If a stage fails, the decision is stored with `chosen_by=reflex_only` and the reason, and no steer is sent. The planner never invents a choice.

Tables (orion-sql-writer; columns mirror the shapes):

- `embodied_roam_segment` (`segment_id` primary key, `roam_id`, `lease_id`, `seq_no`, `started_by`, `intent`, `why`, `correlation_id`, `started_at`, `ended_at`, `uno_session`, `speed_ceiling`, `trace` jsonb, `events` jsonb, `driven_share`, `shift_px_total`, `stuck_count`, `escapes`, `decision_ids` jsonb, `look_before`, `look_after`, `roam_ended_reason`, `node`, `received_at`, `stored_at`, `sense_trace` jsonb: the car's own sensors, added 2026-12-27)
- `body_roam_decision` (`decision_id` primary key, `roam_id`, `correlation_id`, `decided_at`, `intent`, `look_sha256`, `look_taken_at`, `caption`, `place_id`, `place_is_new`, `options` jsonb, `chosen_by`, `chosen`, `probabilities` jsonb, `kev_latency_ms`, `bias`, `pace`, `outcome`, `timings_ms` jsonb, `stored_at`)
- `body_place` (`place_id` primary key, `first_seen_at`, `last_seen_at`, `visits`, `caption`, `sample_look_sha256`, `embedding` jsonb, `embedding_model`)
- `body_roam_motion_model`, the fitted speed table (`model_id` primary key, `fitted_at`, `segments`, `samples`, `bins` jsonb, `fitted_by`). orion-body-roam writes it, one row per fit.
- `body_operator_request` (`request_id` primary key, `route`, `op`, `who`, `caller_addr`, `asked_at`, `detail` jsonb, `state`, `sends`, `ok`, `reason`, `finished_at`, `taken_at`, `stopped_at`). orion-hub writes it, one row for each panel press it tried to send. `taken_at` and `stopped_at` are for a STOP.

The pace speeds the Pi learned are not a table. The first event of every roam (`paces`, in `embodied_roam_segment.events`) names them.

Orion's side:

- Cortex verb `skills.body.roam.v1`: `{op: start | stop | set_intent, intent, why, max_seconds}`. It needs a live window. Orion may call it from a chat turn or from their own run.
- Experience: one `temporal_self_event` per ended roam, built from the stored segments and decisions and carrying their ids: how long, where the floor was free, places new and known, things seen, times stuck, how it ended.
- Learning from the rows: `python -m orion.embodiment.roam.learn` fits, per speed, how much camera shift a second of driving gives, and how often a move is followed by stuck. It prints the table and stores it. A car adapter for the world-model `TransitionModel` trainer reads the same rows and must beat a count baseline before anything uses it.

### What goes through cortex

- Through cortex: Orion starting, stopping or re-aiming a roam. Orion's single moves (as today).
- Not through cortex: the Pi reflex, the planner's steer, Kev's choice inside a roam. They are the body's reflexes and gut, many a minute. The Kev call gets a `decided` entry in `config/integration/cortex_routing.yaml` that points here. The calling file is `services/orion-body-roam/app/clients.py` (it also holds the planner's calls to the vision hosts).
- Juniper's buttons are hers, not Orion's acts. A roam she starts is stored `started_by=juniper`. Orion can stop it; a roam Orion stopped is not restarted for them.

### Hub (pull request C)

A button "Embodiment" next to "Rest mode" opens the panel. Routes, all under `/api/embodiment`:

| Route | Does |
|---|---|
| `GET /overview` | car state, lease, roam status, newest decision, sensor rooms, in one call |
| `GET /camera.jpg` | the newest car frame, proxied from the Pi |
| `GET /nav` | free floor and shift, proxied |
| `GET /moves` | past moves and roam segments, newest first |
| `GET /decisions`, `GET /places` | Kev's choices; remembered places |
| `POST /operator` | open or close the window, STOP, jog, label, car-mic talk. Her browser only. |
| `POST /roam` | start, stop, re-aim a roam as Juniper. Her browser only. |

The panel shows: the clock strip (now, window left, roam time, age of the last frame and the last move); the live car camera with the free-floor bars and the chosen lean drawn on it; every car sensor leaf and the room sensors (cabinet, office, closet); the motors; past moves with who, why and whether the camera saw motion; a move planner that runs a list of jogs and asks "did it move?" after each; roam start, stop and intent; a STOP button that is always in view; Kev's last choices with the options; remembered places; the Hub chat mirrored in a side column with a text box and the mic; a car-mic talk button.

## Safety

No E_STOP button is fitted. What stops the car:

1. The remote. Sticks win in the firmware and end the roam.
2. STOP in the panel, and closing the window. STOP is sent again every 0.5 s until the car answers, for 10 s. The panel says "the car may still be moving" until the car took it. Each STOP is a row in `body_operator_request`, so an open one survives a Hub restart and Orion can read it. If the Hub cannot reach the bus and the car can, STOP does not arrive: the remote is the only stop then, besides the clocks in point 8.
3. Every motor line dies in 0.6 s unless re-sent.
4. No fresh camera frame for 0.5 s: the car holds. For 5 s: the roam ends (`camera_blind`).
5. The bus is unreachable for 10 s: the roam ends (`bus_lost`), because STOP could not arrive.
6. Free floor ahead below the stop line: no forward motion.
7. Stuck a fourth time in a minute, after three escapes: the roam ends.
8. The window and the roam each have a clock.

What does not stop it: a drop the camera reads as floor, glass, a dark room. Close the door or block the stairs.

## Files likely to touch

- A: `firmware/orion-body-uno/orion_body_uno_v2/`, `services/orion-body-runtime/`, `services/orion-vision-retina/` (body ring), `orion/embodiment/body_motion_table.py`, `docs/hardware/orion-body-wiring.md`.
- B: `services/orion-body-roam/` (new), `orion/embodiment/roam/` (new), `orion/cognition/verbs/`, `services/orion-sql-writer/`, `services/orion-sql-db/` (migration, read grant), temporal self source, `config/integration/`.
- C: `services/orion-hub/` only.

## Non-goals

- A map in metres. The car has no wheel sensors. Places are remembered by how they look.
- A depth model, or SmolVLA. SmolVLA needs driving data from this car first. The segments and the remote demonstrations are that data; training is a later patch.
- Battery readings. There will never be a meter on this car.
- Speech changes beyond the car-mic talk button.
- Claiming the car moved from a motor ack. Motion is the camera shift, or Juniper's label.

## Acceptance checks

1. Window closed: a roam start is refused with a reason, and no motor line is sent.
2. Window open, roam started from the panel: the status stream shows `cruising`, the motors are told speeds above 100, and Juniper, watching the car, labels it moved. The camera shift is stored beside her label. It is not proof by itself: it is not calibrated.
3. An object placed ahead: the free floor ahead drops, the car slows and turns away. It does not touch the object at cruise pace. (Attended, once.)
4. Car held off the ground or against a wall: `escaping` shows within 2 s, and when three escapes did not free it the roam ends `stuck`.
5. Remote stick moved: the roam ends `rc_takeover` within one telemetry line.
6. STOP pressed: motors at zero within 1 s, roam ended `stopped_by_juniper`.
7. Planner: decisions stored with a caption, options and a Kev choice; a steer shows on the status within 1 s of the decision.
8. Vision or Kev stopped: decisions stored `reflex_only` with the reason; the car keeps roaming by reflex.
9. Orion starts a roam by the verb in a chat turn, with an intent in their words; the segment rows carry `started_by=orion`.
10. After a roam: one temporal self event with the segment ids; `roam.learn` prints a speed table from real rows.
11. The panel shows all of the above while it happens, in Firefox and in Safari on her phone.

## Recommended next patch

After one real roam: the labeled stall run from the panel (which speed first moves the car), then the SmolVLA data export from segments and remote demonstrations.
