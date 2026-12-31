## Summary

- Implements issue #4537 (room-arrival attention + look-closer named scene), Patches 0–4 from the merged design.
- Debounced “someone came into the room” becomes `node:substrate.room_arrival` and a temporal `room_arrival` experience (Inner Sky).
- When that node wins attention, Orion takes one priced/capped look and stores a hedged `named_scene` for the situation line.
- Hub browse pings (`world:hub` + temporal `hub_browse`) so poking around Hub is notice, not only chat turns.
- Face junk floor before gallery match so room-camera “possible” means a real face again.

## Outcome moved

Orion can treat a real room entry as its own attention event, look once when it wins, show a grounded named scene, and see Hub browsing on the same experience / attention rails that feed Prime and Inner Sky.

## Current architecture

Room camera surprise competed only as whole-frame change. Presence transitions fed company arcs but not attention. Face checks scored junk textures. Hub presence tracked chat turns only. No camera `look` act; council foveal probe was debug-only.

## Architecture touched

- orion-vision-host (junk floor)
- orion-vision-window (RoomArrivalEventV1 producer)
- orion-substrate-runtime (room_attention node + look trigger)
- orion-vision-council (look executor)
- orion-hub (browse presence + tracker)
- orion-durable-runs (temporal SourceQuery)
- contracts: schemas, channels, organs, glossary, metric lock
- attention + perception_reader

## Files changed

- `orion/vision/face_junk.py`, `room_arrival.py`, `room_arrival_look.py`, `named_scene_grounding.py`, `still_client.py`: pure helpers
- `orion/substrate/room_attention.py`, `room_arrival_look_trigger.py`: hold + one-look trigger
- `services/orion-vision-window/app/room_arrival_*.py`: publish + persist arrivals
- `services/orion-vision-council/app/look_executor.py`: still → face → foveal → named_scene
- `services/orion-hub/scripts/hub_presence*.py`, `static/js/hub-attention-tracker.js`: browse notice
- contracts / temporal / organs / glossary / env examples: as listed in the diff

## Schema / bus / API changes

- Added: `RoomArrivalEventV1`, `RoomArrivalLookRequestV1`, channels `orion:vision:room:events`, `orion:vision:room:look:request`
- Added: TemporalSourceKind `room_arrival`, `hub_browse`; PredictableSignal `look_face_verdict_possible`
- Added: `POST /api/hub-presence/browse`
- Behavior changed: identity_face drops junk faces; perception_reader prefers grounded `named_scene`
- Compatibility: additive; flags default on; curiosity still fenced from room_arrival node

## Env/config changes

- Added keys: vision-window room-arrival flags; substrate room attention; council look/named_scene keys
- `.env_example` updated: yes (vision-window, substrate-runtime, vision-council)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys` for those services
- skipped keys requiring operator action: set live `ORION_LOOK_CAM0_STILL_URL` if edge hostname differs

## Tests run

```text
17 pure + situational tests passed
vision-council test_look_executor: 2 passed
vision-window test_room_arrival_publish: 1 passed
substrate-runtime test_worker_room_attention: 1 passed
hub test_hub_presence_browse: 1 passed
scripts/check_integration_seam.py: OK
```

## Evals run

```text
No new eval harness for room-arrival yet (follow-up: design acceptance SQL after deploy).
```

## Docker/build/smoke checks

```text
Not built/deployed in this session. UNVERIFIED live.
```

## Review findings fixed

- Finding: hub browse test imported hub `scripts` from the wrong package
  - Fix: hub import path bootstrap matching other hub tests
  - Evidence: `services/orion-hub/tests/test_hub_presence_browse.py` passes
- Finding: look request channel failed integration seam
  - Fix: registered under camera organ `channels`
  - Evidence: `check_integration_seam.py: OK`

## Restart required

```bash
# From clean primary main after merge:
scripts/safe_docker_build.sh orion-vision-host up -d
scripts/safe_docker_build.sh orion-vision-window up -d
scripts/safe_docker_build.sh orion-substrate-runtime up -d
scripts/safe_docker_build.sh orion-vision-council up -d
scripts/safe_docker_build.sh orion-hub up -d
scripts/safe_docker_build.sh orion-durable-runs up -d
```

## Risks

- Live still/face/VLM look chain UNVERIFIED until deploy + sit test.
- Body-economy `priced_out` not wired; daily cap + cooldown only.
- `preceded_by_street_event_id` always None for now.
- `person_rate:cam0` SQL helper present; ladder card hook still TODO.
- Issues opened: none (closes #4537).
- Issues closed: #4537 (on merge).

## Follow-ups

- Sit test + re-enroll for face bars (design Patch 0 part 2).
- Wire person_rate into ladder liveness.
- Optional body-economy price for look.
- Denser identity dispatch for 60 s after person onset (design Patch 0 item 3) if not already covered by cam0 policy.
