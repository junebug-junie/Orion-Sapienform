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
- **Audio capture.** Checked live on Hermes 2026-12-08 20:05 UTC: the C920 is ALSA card 1 ("HD Pro Webcam C920", USB-Audio) with a capture device only (`/proc/asound/card1` lists `pcm0c` and no `pcm0p`; stream0 shows Capture, 2 channels, 16/24 kHz, no Playback section). So the car has a stereo mic and no speaker. The two grilles beside the lens are the two mic ports. The Pi's own 3.5 mm jack (card 0, bcm2835 Headphones) could drive a small powered speaker later. No path exists yet for a non-browser device to push audio into Hub (STT/TTS run through the browser websocket), so capture waits (D1).
- **Live Body Map revival.** Optional in the parent; not needed for the exit.
- **Continuous captioning.** The Vision Host is not called on every body frame. It is called only on frames a drive or a request selects.

## Current architecture

Facts from code, 2026-12-08.

- **Retina.** `services/orion-vision-retina/`. One container per camera in its `docker-compose.yml` (walkway :136, cam0 :250, ring :330). A stream is four env keys: `RETINA_SOURCE_TYPE` (webcam supported, `app/sources.py:845-865`), `RETINA_SOURCE`, `RETINA_CAMERA_ID`, `RETINA_STREAM_ID`. Frames are announced on `orion:vision:frames` as `VisionFramePointerPayload` (needs `image_path` or `sha256`, `orion/schemas/vision.py:141-183`).
- **Frame storage.** `local` mode writes `/mnt/telemetry/vision/frames` on athena (300 s retention) — useless from Hermes. `percept_store` mode uploads to `orion-percept-store` (3600 s retention, `GET /percepts/{sha256}`); its README (:79) names exactly this case, a camera with no shared filesystem.
- **Hub.** Frame cache list `VISION_FRAME_CACHE_STREAM_IDS` (`services/orion-hub/.env_example:211`); dropdown `LIVE_FRAME_VIEWS` (`static/js/vision-live-frame.js:14-43`); routes `/api/vision/frames/latest[/image]` (`scripts/api_routes.py:1511,1519`). Body chip + `GET /api/physical-body/state` (PR #4683).
- **Vision Host.** `services/orion-vision-host`, requests on `orion:exec:request:VisionHostService`, replies on `orion:vision:reply:<corr>`. The frame router (`services/orion-vision-frame-router`) decides which frames get analyzed.
- **Cortex verbs.** YAML in `orion/cognition/verbs/`, activated in `active.yaml`. Read-only template: `skills.physiology.state.v1.yaml` (no GPU, typed in/out, calls durable-runs over HTTP). `body.inspect` exists only as a docstring (`orion/schemas/physical_body.py:80`).
- **Car hardware.** Checked live 2026-12-08 20:05 UTC: `lsusb` shows `046d:08e5 Logitech C920 PRO HD Webcam` and the CH340 (Uno); `/dev/video0` exists; one GStreamer still capture worked earlier (wiring doc :186-190). Mic: present (C920 capture device, above). The wiring doc's "no mic found" is wrong and is corrected in the build PR. Note: `aplay -l`/`arecord -l` as user hermes print "no soundcards found" because hermes is not in the `audio` group; `/proc/asound` is the reliable check. Pi 4, shared with the body runtime.

## Design

### 3.1 Body camera stream

- New compose service `orion-body-retina` in `services/orion-vision-retina/docker-compose.yml`, deployed on **Hermes only** (same host rule as orion-body-runtime; host_reach issue #4485). `RETINA_SOURCE_TYPE=webcam`, `RETINA_SOURCE=/dev/video0`, `RETINA_STREAM_ID=orion-body`, `RETINA_CAMERA_ID=hermes-c920` (matches the Atlas part id), `RETINA_FRAME_MODE=percept_store`.
- Cadence (with D2): Retina keeps the C920 open and grabs frames at 5 fps into an **in-memory ring buffer of the last 3 s** on Hermes. Ring frames never leave the Pi and are never written to disk. Only frames a drive or `body.inspect look=true` selects are uploaded to percept-store. So D2 holds (no idle frames stored or sent), and the camera is never cold when a drive starts (review round 3 on PR #4737). 640×480 MJPEG from the camera, downscaled in memory. Measured budget, to confirm on the Pi before merge: CPU < 15 % of one core for the 5 fps ring. If the ring costs more, drop to 2 fps, never to a cold start.
  - **Waits on Juniper (issue #4746):** the ring keeps the camera on (activity light, ~10-15 % of a core), which reads D2 ("no idle capture") as "nothing idle is stored or sent". The alternative that takes D2 literally is a pre-roll: open the camera before each drive and send the motor command only after its first frame arrives, at the cost of a cold-start wait that is not yet measured (UNVERIFIED). The witness rules in §3.3 (null with a reason, never false on a late pair) hold under either choice.
- The Pi's control loop must not depend on the camera. Retina is a separate container; a camera crash cannot stall the body runtime (they share only the host).
- Hub: add `orion-body` to `VISION_FRAME_CACHE_STREAM_IDS` and `LIVE_FRAME_VIEWS`. The Body chip tooltip gains "camera: live / stale (age)" from the latest `orion-body` frame pointer.
- The body state `camera` leaf (already in `PhysicalBodyStateV1`) is set by the runtime from Retina's local health endpoint on Hermes (last ring-frame age), not from uploads and never from config:
  - `observed`: the ring got a frame in the last 2 s. This is the value while the car sits on the shelf with the camera running.
  - `stale`: the last ring frame is 2–30 s old.
  - `unreachable`: no ring frame for 30 s, or Retina does not answer.
  - `expected_offline`: the camera is switched off by policy (`ORION_BODY_CAMERA_ENABLED=0`). Ageless, like `not_fitted`, so a camera that is off on purpose never reads as broken.

### 3.2 Body frames and the vision organ

Frames ride the existing vision path (`orion:vision:frames`), so they belong to the vision organ's existing channel; no new experience channel. The frame router gets a stream policy for `orion-body`: never analyze idle frames; analyze only frames tagged `drive_window` (§3.3) or requested by `body.inspect` with `look=true`. This keeps the car from turning into a GPU tax while it sits on a shelf.

### 3.3 Motion witness (feeds Phase 4 `motion_observed`)

1. No hint goes over the bus. The before frame already exists in the ring buffer (§3.1), so nothing has to be captured in a hurry. After a drive reaches its terminal outcome, the runtime asks Retina over a **local HTTP call on Hermes** (`POST /witness {action_id, applied_at, ended_at}`, localhost, timeout 2 s) for the pair. This call is not a bus message and not an outbox row, so it cannot wait on an ack, cannot be dropped by outbox overflow, and cannot create an `embodied_body_event` row (review round 3 on PR #4737).
2. Retina picks the **before** frame: the newest ring frame with `observed_at` < `applied_at` (the Uno ack time on the runtime's clock; both containers share the Pi clock). It picks the **after** frame: the first ring frame ≥ `ended_at` + 300 ms, waiting up to 1 s for it. It uploads both to percept-store, tagged with the action_id and `drive_window`.
3. A small pure function computes the witness from the pair. It runs on Hermes, so it needs no GPU and no round-trip. It uses **phase correlation** (numpy FFT, no new dependency) on downscaled grayscale (160×120):
   - Take each frame's 2D FFT, multiply one by the other's conjugate, divide by the magnitude (keep only phase), and inverse-transform. The result has one sharp peak at the image shift between the frames.
   - Ego-motion moves the whole scene, so the peak sits at a non-zero shift (dx, dy), and the peak is strong.
   - A lamp switching on or off, or a door opening onto light, changes brightness (gain and offset), not where edges are. Dividing by the magnitude removes gain, and the DC term carries the offset, so the peak stays at shift (0, 0).
   - A person walking past changes one region. The peak stays at (0, 0), with the moving region left as residual.
   - "Moved" = peak shift ≥ 2 px at 160×120 and peak strength above a threshold learned from the labeled pairs below. Turning in place shows as a horizontal shift. Driving straight shows as a weak peak (the scene zooms); the labeled set decides whether zoom pairs need a second test (log-polar phase correlation). That stays open until the data shows it.
4. The runtime attaches `motion_observed: true|false|null`, both frame sha256, and `witness_reason` to the terminal outcome. **A missing or doubtful pair is always `null`, never `false`.** Only a valid pair that the threshold reads as not-moved gives `false`. `witness_reason` says why:
   - `witnessed`: valid pair, `motion_observed` true or false.
   - `policy_off`: the camera is off by policy (leaf `expected_offline`).
   - `device_down`: Retina did not answer, or the ring is empty (leaf `unreachable` or `stale`).
   - `late_pair`: no ring frame older than `applied_at` (the ring had a gap), or no after frame within 1 s. The pair is refused.
   - `gate_refused`: the command never reached the Uno, so there is nothing to witness.

   Only `witnessed` with `false` is a stuck-wheel surprise. A late pair never manufactures one, in the now or in the posterior.

**Metric gate (recorded here before wiring):**
- *Provenance:* pixels from the C920 via Retina, computed by the witness function on the pair; not from the motor path.
- *Independence:* different sensor and different code path from `motor_applied` (Uno ack). They share only the drive timestamps (`applied_at`, `ended_at`). A stuck wheel with the Uno happily acking would read applied=1, witnessed=0. That disagreement is exactly the signal we want.
- *Theory anchor:* phase correlation (Kuglin & Hines, 1975) recovers a global translation between two images and is invariant to global brightness gain, because it keeps only the phase of the cross-power spectrum. Ego-motion is a global translation (or zoom) of the scene; lighting changes are gain/offset; a passer-by is a local change. Of these, only ego-motion moves the peak off (0, 0). (Review round 1 on PR #4737 caught that the first design, block-difference fraction, could not tell a lamp from motion.)
- *Live sanity (blocking):* before `motion_observed` is wired, collect ≥30 labeled pairs, Juniper attended: wheels down (motion: straight and turning), wheels up (no motion), and confounders with wheels up: a person walking past (≥5), a lamp switched on or off (≥5), and a door or curtain opened onto daylight (≥3). Ship only if the threshold separates them with no false "moved" on wheels-up pairs. Also check the rest state: consecutive idle pairs must read near zero, not a floor.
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

**Decided by Juniper 2026-12-08: take the recommended defaults for D1 and D2.** D1: audio is an allowance in Phase 3, with one change. The C920 mic is confirmed (card 1 capture), so the Atlas `sensor:mic:hermes` leaf becomes `fitted` (evidence: `/proc/asound/card1/stream0`), and the state `audio` leaf reads observed or unreachable from the device. The runtime probes the mic by reading `/proc/asound/cards` and `/proc/asound/card*/stream0` (a capture section for the C920), never by running `arecord`: `arecord -l` as a user outside the `audio` group prints "no soundcards found", which produced the false not_fitted on 2026-12-05. The Atlas part and the wiring doc are corrected in this PR (review round 3 on PR #4737). No capture and no STT bridge in Phase 3. The speaker stays not_fitted (the C920 has no playback device). D2: the camera runs only in drive windows and on request; no idle capture. With D2, no idle frame is stored or uploaded; the camera stays open into an in-memory ring on the Pi (§3.1), and the camera leaf reads from the ring.

- **D1: audio.** Buy a USB mic + small speaker for the car (and accept a later Pi-side audio bridge into Hub STT/TTS), or record an allowance "audio not_fitted" like the battery (Option B)? Recommendation: allowance now. Speech through the car is not needed until Phase 7, and the bridge is a real project.
- **D2: camera privacy at idle.** The car sits in the house. Idle frames every 10 s go to percept-store (1 h retention). Is that fine, or should idle capture be off and the camera run only in drive windows and on `body.inspect look=true`? Recommendation: drive windows + on request only. It is cheaper and enough for the witness and for inspection.
- **D3 (Orion): `body.inspect` summary wording.** Does a deterministic one-liner ("body unreachable, last seen 85 s ago; e_stop not fitted; battery not fitted") read right to you, or do you want the raw fields only?

## Files likely to touch

- `services/orion-vision-retina/{docker-compose.yml,.env_example,app/}` (drive-window capture, Hermes service block)
- `services/orion-body-runtime/app/{runtime.py,body_state.py}` (local witness call, camera leaf, witness field + reason), witness function + tests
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

1. Unit: witness function on fixture pairs gives these results. Identical: not moved. Whole frame shifted 4 px: moved. Local person-sized change: not moved. Global brightness ×1.6 + 20: not moved. Half-frame brightness step (light through a door): not moved.
2. Unit: camera leaf from ring-frame age (observed → stale → unreachable) and `expected_offline` when off by policy, never from config. Witness returns `null` with `late_pair` when the newest before frame is not older than `applied_at`, and with `device_down`/`policy_off` for the matching leaf; never `false` without a valid pair. A sim test shows the witness call cannot create an outbox row.
3. Unit: `body.inspect` returns the Hub projection fields unchanged, `hub_unreachable` on Hub failure, deterministic summary.
4. Live on Hermes: Retina `orion-body` frames visible in the Hub dropdown; Pi CPU and upload numbers recorded.
5. Live, attended: the ≥30 labeled pairs separate (metric gate step 4) before `motion_observed` is wired; per-pair peak shift and peak strength in the PR, at least one lighting pair and one drive pair shown side by side. Status 2026-12-08: no live pair exists yet and the witness function is not written (this PR is a spec). The gate is open, not assumed passed.
6. Live: Orion runs `body.inspect` with the car on, then off, and gets `live` then `stale`/`unreachable` with real ages (parent Phase 3 exit: distinguish unavailable from stale/unknown).

## Recommended next patch

Build Phase 3 and Phase 4 as one implementation PR if Juniper approves both specs: the witness is the piece that lets Phase 4 grade motion at all, and both touch the runtime's outcome path. Order inside the PR: `body.inspect` (no hardware), then the Phase 4 tables + ack, then the camera stream and witness (needs an attended session for the labeled pairs).
