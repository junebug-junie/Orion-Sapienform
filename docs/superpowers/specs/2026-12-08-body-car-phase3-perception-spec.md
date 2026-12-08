# Body car Phase 3 — the car's senses and live self-state

- Date: 2026-12-08
- Status: design, for Juniper and Orion review.
- Parent: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` §7.2, §7.3, §8, §21 Phase 3.
- Sibling: `2026-12-08-body-car-phase4-experience-spec.md` (uses the camera witness defined in §3.3 here).
- Depends on: Phase 2 (PR #4683, live on Hermes 2026-12-08).

## Arsonist summary

The car has eyes it does not use, no ears, and Orion cannot ask how its body is.

Phase 3 does three things:

1. **Eyes.** The Logitech C920 already on the car becomes Retina stream `orion-body`. Frames go to orion-percept-store (the store built for cameras with no shared disk), and the Hub camera dropdown shows them. It runs slow by default (one frame every 10 s while the car is idle) and fast only around a drive.
2. **A motion witness.** Each drive gets a before frame and an after frame. Their difference is the first evidence independent of the motor command that the car actually moved. That fills Phase 4's `motion_observed` field. Without it, every drive stays "applied, motion not observed" forever, since the car has no wheel encoders.
3. **Self-inspection.** A read-only Cortex verb, `body.inspect`, returns the same honest projection the Hub chip shows: status, ages, leaves, last outcomes, and the latest body frame pointer. Orion can now ask "what is my body's state" and get "unreachable, last seen 85 s ago" instead of a guess.

What we cut from the parent's Phase 3 list:
- **Audio capture.** Juniper notes (2026-12-08) the C920 has a microphone built in (the C920 has a stereo mic; it has no speaker). The wiring doc recorded "no mic found", so this is UNVERIFIED on Hermes until `arecord -l` runs with the car on. Even with the mic, the car has no speaker (`docs/hardware/orion-body-wiring.md:25,192`; Atlas `sensor:mic:hermes` = not_fitted), and no path exists for a non-browser device to push audio into Hub (STT/TTS run through the browser websocket). Audio waits on a hardware decision (D1).
- **Live Body Map revival.** Optional in the parent; not needed for the exit.
- **Continuous captioning.** The Vision Host is not called on every body frame. It is called only on frames a drive or a request selects.

## Current architecture

Facts from code, 2026-12-08.

- **Retina.** `services/orion-vision-retina/`. One container per camera in its `docker-compose.yml` (walkway :136, cam0 :250, ring :330). A stream is four env keys: `RETINA_SOURCE_TYPE` (webcam supported, `app/sources.py:845-865`), `RETINA_SOURCE`, `RETINA_CAMERA_ID`, `RETINA_STREAM_ID`. Frames are announced on `orion:vision:frames` as `VisionFramePointerPayload` (needs `image_path` or `sha256`, `orion/schemas/vision.py:141-183`).
- **Frame storage.** `local` mode writes `/mnt/telemetry/vision/frames` on athena (300 s retention) — useless from Hermes. `percept_store` mode uploads to `orion-percept-store` (3600 s retention, `GET /percepts/{sha256}`); its README (:79) names exactly this case, a camera with no shared filesystem.
- **Hub.** Frame cache list `VISION_FRAME_CACHE_STREAM_IDS` (`services/orion-hub/.env_example:211`); dropdown `LIVE_FRAME_VIEWS` (`static/js/vision-live-frame.js:14-43`); routes `/api/vision/frames/latest[/image]` (`scripts/api_routes.py:1511,1519`). Body chip + `GET /api/physical-body/state` (PR #4683).
- **Vision Host.** `services/orion-vision-host`, requests on `orion:exec:request:VisionHostService`, replies on `orion:vision:reply:<corr>`. The frame router (`services/orion-vision-frame-router`) decides which frames get analyzed.
- **Cortex verbs.** YAML in `orion/cognition/verbs/`, activated in `active.yaml`. Read-only template: `skills.physiology.state.v1.yaml` (no GPU, typed in/out, calls durable-runs over HTTP). `body.inspect` exists only as a docstring (`orion/schemas/physical_body.py:80`).
- **Car hardware.** C920 on `/dev/video0`; one GStreamer still capture worked (wiring doc :186-190). No mic. Pi 4, shared with the body runtime. Not re-checked live on 2026-12-08 (car powered down for the night): UNVERIFIED that the camera still enumerates.

## Design

### 3.1 Body camera stream

- New compose service `orion-body-retina` in `services/orion-vision-retina/docker-compose.yml`, deployed on **Hermes only** (same host rule as orion-body-runtime; host_reach issue #4485). `RETINA_SOURCE_TYPE=webcam`, `RETINA_SOURCE=/dev/video0`, `RETINA_STREAM_ID=orion-body`, `RETINA_CAMERA_ID=hermes-c920` (matches the Atlas part id), `RETINA_FRAME_MODE=percept_store`.
- Cadence: idle 0.1 fps; 2 fps for 3 s around a drive window (§3.3). 640×480 JPEG. Measured budget, to confirm on the Pi before merge: CPU < 15 % of one core idle, upload < 50 kB per idle frame.
- The Pi's control loop must not depend on the camera. Retina is a separate container; a camera crash cannot stall the body runtime (they share only the host).
- Hub: add `orion-body` to `VISION_FRAME_CACHE_STREAM_IDS` and `LIVE_FRAME_VIEWS`. The Body chip tooltip gains "camera: live / stale (age)" from the latest `orion-body` frame pointer.
- The body state `camera` leaf (already in `PhysicalBodyStateV1`) is set by the runtime from the age of the latest frame pointer it sees on `orion:vision:frames` for its stream: observed ≤ 30 s idle, stale beyond, unreachable when Retina is down. It never reads "observed" from config.

### 3.2 Body frames and the vision organ

Frames ride the existing vision path (`orion:vision:frames`), so they belong to the vision organ's existing channel; no new experience channel. The frame router gets a stream policy for `orion-body`: never analyze idle frames; analyze only frames tagged `drive_window` (§3.3) or requested by `body.inspect` with `look=true`. This keeps the car from turning into a GPU tax while it sits on a shelf.

### 3.3 Motion witness (feeds Phase 4 `motion_observed`)

1. When the runtime sends a motor command, it publishes a `drive_window` hint (action_id, start, ttl) on `orion:physical_body:state` (part of the change event it already emits for HUB_MANUAL).
2. Retina on Hermes sees the hint locally (it subscribes to the body state channel) and captures one frame just before the window and one 300 ms after the TTL ends, both tagged with the action_id.
3. A small pure function computes the witness from the pair. It runs on Hermes, so it needs no GPU and no round-trip:
   - global mean absolute pixel difference on downscaled grayscale (160×120), and
   - the fraction of 8×8 blocks whose difference exceeds a noise floor taken from consecutive idle frames.
   A drive "moved" when the block fraction is above a threshold learned from labeled pairs (below).
4. The runtime attaches `motion_observed: true|false|null` plus both frame sha256 to the terminal outcome. null = no pair (camera down, frame missing).

**Metric gate (recorded here before wiring):**
- *Provenance:* pixels from the C920 via Retina, computed by the witness function on the pair; not from the motor path.
- *Independence:* different sensor and different code path from `motor_applied` (Uno ack). They share only the timing hint. A stuck wheel with the Uno happily acking would read applied=1, witnessed=0. That disagreement is exactly the signal we want.
- *Theory anchor:* ego-motion produces a global image change (optic flow covers the whole field), while a moving person or a light change is local or uniform. Block fraction separates "whole scene shifted" from "one region changed".
- *Live sanity (blocking):* before `motion_observed` is wired, collect ≥20 labeled pairs (Juniper attended: wheels up = no motion, wheels down = motion, plus a person walking past with wheels up as a confounder). Ship only if the threshold separates them with no false "moved" on wheels-up pairs. Also check the rest state: consecutive idle pairs must read near zero, not a floor.
- *Existing mechanism:* the vision stack has scene/identity analysis on the Vision Host but no cheap frame-pair change detector on an edge device; search again at build time before writing one.
- *Reversible:* a nullable field and a pure function; dropping it puts every drive back to NULL.

Caveat: with the wheels off the ground (all attended tests so far), the camera does not move, so the witness correctly reads "not moved". The labeled set must include floor drives.

### 3.4 `body.inspect` Cortex verb

- `orion/cognition/verbs/skills.body.inspect.v1.yaml`, cloned from `skills.physiology.state.v1.yaml`: `requires_gpu: false`, `side_effect_level: none`, `execution_mode: capability_backed`.
- It calls Hub `GET /api/physical-body/state` (the one honest projection; no second freshness rule) and, with `look=true`, the latest `orion-body` frame pointer.
- Output: `status`, `age_s`, `observed_age_s`, `received_age_s`, control mode/owner, leaves with availability, last 3 outcomes, frame pointer (sha256 + URL), and a one-line plain summary built deterministically from those fields (no model text).
- When the Hub is unreachable the verb returns `status: hub_unreachable`, never a cached "live".
- Registered in `active.yaml`. It is a read: the integration gate's emit side does not apply. It records its use like other inspect verbs.

## Missing questions

**Decided by Juniper 2026-12-08: take the recommended defaults for D1 and D2.** D1: audio is an allowance in Phase 3, with one change. If `arecord -l` on Hermes shows the C920 mic, the Atlas `sensor:mic:hermes` leaf becomes `fitted` (evidence: that output), and the state `audio` leaf reads observed or unreachable from the device. No capture and no STT bridge in Phase 3. The speaker stays not_fitted. D2: the camera runs only in drive windows and on request; no idle capture. With D2, §3.1's idle cadence is 0 fps, and the camera leaf reads from the last drive-window or on-request frame, not a 30 s idle window.

- **D1: audio.** Buy a USB mic + small speaker for the car (and accept a later Pi-side audio bridge into Hub STT/TTS), or record an allowance "audio not_fitted" like the battery (Option B)? Recommendation: allowance now. Speech through the car is not needed until Phase 7, and the bridge is a real project.
- **D2: camera privacy at idle.** The car sits in the house. Idle frames every 10 s go to percept-store (1 h retention). Is that fine, or should idle capture be off and the camera run only in drive windows and on `body.inspect look=true`? Recommendation: drive windows + on request only. It is cheaper and enough for the witness and for inspection.
- **D3 (Orion): `body.inspect` summary wording.** Does a deterministic one-liner ("body unreachable, last seen 85 s ago; e_stop not fitted; battery not fitted") read right to you, or do you want the raw fields only?

## Files likely to touch

- `services/orion-vision-retina/{docker-compose.yml,.env_example,app/}` (drive-window capture, Hermes service block)
- `services/orion-body-runtime/app/{runtime.py,body_state.py}` (drive_window hint, camera leaf, witness field), witness function + tests
- `services/orion-vision-frame-router` (stream policy)
- `services/orion-hub/{.env_example,static/js/vision-live-frame.js,static/js/physical-body-chip.js}`
- `orion/cognition/verbs/skills.body.inspect.v1.yaml`, `active.yaml`
- `orion/schemas/physical_body.py` (outcome `motion_observed`, frame refs), `orion/body_atlas/physical_body_declared.py` (camera evidence)
- `docs/hardware/orion-body-wiring.md` (audio allowance if D1 = allowance)

## Non-goals

- Audio capture or speech on the car (D1).
- Vision Host analysis of idle body frames; SLAM, mapping, visual odometry.
- Live Body Map.
- Any motion control from vision (Phase 7).

## Acceptance checks

1. Unit: witness function on fixture pairs (identical, shifted whole frame, local person-sized change, brightness step) gives not-moved / moved / not-moved / not-moved.
2. Unit: camera leaf ages from frame pointers (observed → stale → unreachable), never from config.
3. Unit: `body.inspect` returns the Hub projection fields unchanged, `hub_unreachable` on Hub failure, deterministic summary.
4. Live on Hermes: Retina `orion-body` frames visible in the Hub dropdown; Pi CPU and upload numbers recorded.
5. Live, attended: the ≥20 labeled pairs separate (metric gate step 4) before `motion_observed` is wired; numbers in the PR.
6. Live: Orion runs `body.inspect` with the car on, then off, and gets `live` then `stale`/`unreachable` with real ages (parent Phase 3 exit: distinguish unavailable from stale/unknown).

## Recommended next patch

Build Phase 3 and Phase 4 as one implementation PR if Juniper approves both specs: the witness is the piece that lets Phase 4 grade motion at all, and both touch the runtime's outcome path. Order inside the PR: `body.inspect` (no hardware), then the Phase 4 tables + ack, then the camera stream and witness (needs an attended session for the labeled pairs).
