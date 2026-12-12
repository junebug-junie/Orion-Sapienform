# Body car — explore and talk

- Date: 2026-12-11
- Status: design, for Juniper and Orion review. It says how Orion may speak during a car session. No speech code in this change.
- Parent: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` §8.2, §10, §21 Phase 7.
- Earlier decision: Phase 3 D1 in `docs/superpowers/specs/2026-12-08-body-car-phase3-perception-spec.md` left capture and the speech bridge out of Phase 3. This is that bridge.
- Sibling, not this change: `docs/superpowers/specs/2026-12-11-body-car-phase7-attention-spike.md` (PR #4986). That spike is the attention hold. This spec does not start that code.

## Arsonist summary

Explore mode and conversation are one session Juniper starts while she is at the car. Orion looks and talks with her in that session. The words use the Hub speech path that already exists. A slow clock may start a turn. The clock stays inside the session, and it never drives.

Juniper locked this on 2026-12-11. She then rejected a 180 second gap. A turn can take five minutes, so a 180 second clock fires before the line exists.

What this changes, and what it does not:

- Capability: during a session she armed, she can talk through the car mic and hear Orion from the car speaker. While the session is live, a clock may start one spoken line after a quiet gap. He still moves only by the command path that already exists.
- Data: a mic clip while she holds talk, the transcript, and the speaker audio. They are the same records as a chat turn. The mic is not open for the whole session.
- Privacy: the room is not recorded between turns. The car socket does not register for other Hub speech. Mail, reading, the game, notifications, and room replies stay on browser sockets.
- Trace: one live session where she speaks, she hears the reply, the clock speaks once, and ending the session stops the mic and the clock.
- Dangerous failure: the clock keeps talking after the session ends, or any spoken turn moves the car. Speech must not keep the session alive.
- Rollback: one switch, default off. Off, the car records nothing and the speaker stays quiet.

## Current architecture

Facts from the docs and the speech payloads, 2026-12-11 (main at the parent of this branch).

- **Who owns the sound.** Parent §8.2: the Pi owns the mic and the speaker. Conversation stays on Hub / orion-unified-chat. She starts the turn. A wake word is later. Speech and movement are separate. Orion can talk without moving, and move without narrating each wheel turn.
- **What Phase 3 shipped.** The camera mic is fitted. It is ALSA card 1, capture only (`/proc/asound/card1/stream0`, checked 2026-12-08 20:05 UTC). The C920 has no playback device. The Pi headphone jack is card 0 (`bcm2835 Headphones`) and was named as a possible later speaker. No path exists for a device that is not the browser to push audio into Hub. Speech-to-text and text-to-speech run through the browser socket. Phase 3 built no capture and no bridge.
- **Who speaks today.** Hub does not listen on the speech channels. `TTSClient` in `services/orion-hub/scripts/bus_clients/tts_client.py` publishes `STTRequestPayload` to `orion:stt:intake` and `TTSRequestPayload` to `orion:tts:intake`, then waits on the reply channel it opened. `orion-whisper-tts` is the consumer (`app/stt_worker.py` reads `orion:stt:intake`). The payloads live in `orion/schemas/tts.py`. A chat turn starts when the browser socket hands Hub the clip. Hub then calls that transcribe path. A publish from the Pi onto the intake channel does not become a turn.
- **The session that already exists.** `orion-body-runtime` publishes `PhysicalBodyStateV1` on `orion:physical_body:state`, including `orion_session` (`lease_id`, status `pending_rc_proof` / `live` / `ended`). A reply stamps `world:chat`. A move stamps the car hold once that hold exists (PR #4986). Talk does not clear the session. Attention does not start or stop a motor.
- **What keeps the session alive.** The lease ends after `ORION_BODY_SESSION_IDLE_S` with neither an `rc` telemetry line nor an Orion move request. The cap is 600 seconds. The clock is `last_activity_mono` (`services/orion-body-runtime/app/session.py`). An `rc` line and `admit_orion` each reset it (`services/orion-body-runtime/app/runtime.py`). Stick freshness is a different gate (`ORION_BODY_RC_FRESH_S`, `last_rc_mono`). A stale stick proof refuses the next move and leaves the lease up until the idle clock ends it.
- **What the car cannot do.** No wheel sensors and no map, so the roaming loop (notice, go closer, look) stays out. Battery telemetry stays `not_fitted`. This car will never have a meter (Juniper, 2026-12-11). Do not estimate watt-hours from motor speed. Unattended drive stays locked.
- **The speaker note.** The wiring table records measured devices. On 2026-12-08 the camera mic was measured and no playback device was measured. Juniper said a speaker was plugged in on 2026-12-11. That report is not a measurement. Playback stays **UNVERIFIED** until `/proc/asound` shows a playback section. Probe with `/proc/asound`, not `arecord`. User hermes is not in the `audio` group, and `arecord` then prints "no soundcards found".

## Missing questions

None. The clock, the held talk control, and the one Hub path are the mode.

## Proposed schema / API changes

No new chat service and no new bus channel. The Pi does not publish to `orion:stt:intake` or `orion:tts:intake`.

The only transcribe call on main is the browser websocket. `websocket_handler.py` transcribes when that socket sends `audio`. The HTTP chat path can synthesize a reply (`api_routes.py`, lane `http_fallback`) and does not transcribe. The later patch does not add an HTTP audio route. The Pi opens the same `/ws` endpoint the browser uses. Hold-to-talk sends that same `audio` message. `session_id` is her current browser thread, not the car lease id. Hub already learns that string from her browser socket. The comment in `websocket_handler.py` says it lives in browser localStorage. Hub does not mint it and does not validate it. The later patch gives the Pi the session id of her open browser socket. She does not copy it out of localStorage. If no browser socket has a session id, the car turn fails closed: no turn and no speech. It does not write `session_id="unknown"`. `_rehydrate_connection_history` loads the thread Hub handed over (`HUB_CONTEXT_TURNS`). A new id per lease would start the first car turn cold. `chat_history.py` stores that same `session_id` on the turn row. The lease id is a separate field on the message. It is not the chat thread.

`audio_response` is queued to the socket that owns the turn (`run_tts_remote` pushes onto that connection's queue). The Pi plays that audio on the speaker. A browser socket is a different connection, so it does not play the speaker.

Every accepted socket today registers its outbound queue with notifications, endogenous outreach, and the room relay (`websocket_handler.py` after `accept`). Outreach fans out to every registered socket. The later patch does not register the car socket with those three. If it did, mail, notifications, and room replies would play on the speaker, including after the session ended.

`client_audio_meta` cannot carry the origin. `sanitize_client_audio_meta` keeps a fixed key list and drops anything else. The later patch reads one sibling key on that same websocket message, `audio_origin=car`, before that filter. That key is a client claim. `/ws` calls `accept` with no credential check. The claim is not proof the socket is the car, and it is not authority to move. Knowing her thread id is not enough to speak as the car. Issue #5035 is the host check, and the audio patch does not merge before that check exists. A client that only knows the thread id must not join the thread as the car.

One switch, `HUB_EXPLORE_TALK_ENABLED`, default off. Hub owns it, because Hub owns the turn and the quiet timer. The name uses the `HUB_` prefix the other Hub keys use. It is not added to `services/orion-hub/.env_example` in this change, so nothing can read it as on. The later patch adds it there, still default off. Off means the Pi does not record and does not play, even if a speaker is plugged in.

The clock reads `PhysicalBodyStateV1.orion_session`. It does not read the freshness word `live` from `physical_body_freshness.py`. That word means the state row is younger than 12 seconds. A car on the shelf keeps publishing, so freshness can stay `live` after she ends the session. Hub does not read the lease today. The later patch speaks only when `orion_session` is present, `status` is `live`, and now is before `expires_at`. `None`, `ended`, a freshness of `stale`, `unreachable`, or `never_published` all mean do not speak. A `session_ended` change (`physical_body.py`) latches the clock off when it arrives. The clock does not wait for the next cached state.

One quiet setting, `HUB_EXPLORE_TALK_QUIET_SEC`, default 300. Hub holds that timer inside the one Hub process (`uvicorn` with no `--workers` in `services/orion-hub/Dockerfile`). A Hub restart clears it. A dropped Pi socket clears it. A wifi blip does not keep the old quiet running. The next quiet starts only after the next playback on a connected car socket, and only while the lease is `live`. It is not a Pi duty, so a Pi restart does not keep a half-finished quiet either. The quiet starts when the speaker has finished the reply, not when the turn starts. A slow turn can take five minutes, so the time from one line to the next is about ten minutes. A shorter quiet starts the next line sooner after she hears him. Zero means he only answers her. A 180 second gap is rejected. It is shorter than a slow turn, so it would fire before the line exists. The setting is not clamped to `IDLE_S_CAP` (600 seconds in `services/orion-body-runtime/app/session.py`). She locked 300. The lease check is the guard: if the lease is gone, the clock does not speak.

The next line does not start while a turn is still running. If she holds talk during the quiet, her turn wins and the clock waits until she has heard the reply.

Each clock line is one normal chat turn. The frame router accepts only `drive_window` and `inspect_look` for the body stream (`services/orion-vision-frame-router/app/policy.py`). This design adds no third tag. `drive_window` is written around a drive. `inspect_look` is written by Retina `POST /look` (`services/orion-vision-retina/app/body_ring.py`). This design calls neither. Issue #4768 says `body.inspect look=true` cannot fetch a fresh frame. Until some other path has already selected a frame, the clock has no look, and the line is one short question. It does not pretend he noticed something. A line that does cite a frame cites that frame id. The line does not write `motion_observed`. That bar stays the labeled pairs (issue #4744). An empty line is a failed tick. A tick that does not speak is a Hub log line until issue #5034 lands. That log dies with the Hub process. Issue #4799 covers a body leaf that flips with no durable row. It does not cover this clock. This design does not add the table. The audio patch does not merge until issue #5034 stores each tick decision, and until each spoken turn row says whether it was the clock, her voice at the car, or text she typed. The document test in this pull request only pins this text. It does not enforce the socket registries or the lease check. The audio patch adds those runtime tests: a car socket is absent from the outreach, room, and notification registries, and a tick with no lease, an ended lease, or a stale state makes no speak call. Acceptance check 2 waits on issue #5031. The speaker is unmeasured, and the probe cannot see a playback-only card. The clock does not open the camera after the session has ended.

If the lease ends while a turn is already in flight, that turn finishes as chat and may still play on the Pi socket. It does not start a motor, and it does not start the next clock line.

A spoken reply stamps `world:chat`. A move stamps the car session. Neither starts the other. Speech resets neither `last_activity_mono` nor `last_rc_mono`. Talking does not keep the lease alive, and it does not refresh the stick gate that allows the next move.

A slow turn plus five minutes of quiet is about the same ten minutes as the idle cap. The clock speaks only when the lease is still `live` at the end of the quiet. If the lease has ended, the clock does not speak. She keeps the lease alive the way she already does: an `rc` telemetry line, or an Orion move request. The arm expiry still ends the lease on its own clock.

This design does not decide issue #4966. That issue asks whether stick freshness stays at 600 seconds or goes back to 300. This design reads the idle clock and leaves that choice alone.

The wiring note keeps the speaker as no playback device measured. Juniper's 2026-12-11 plug-in is an operator note, playback **UNVERIFIED**, until a person reads `/proc/asound` and it shows a playback section. That reading is not the runtime probe. `audio_leaf` in `services/orion-body-runtime/app/senses.py` keeps only cards whose `stream0` has a `Capture:` line, then writes `"playback": False`. A playback-only card, including the Pi headphone jack, has no `stream0` and is never seen. The declared mic fact pins `speaker_fitted` to `"false"` (`orion/body_atlas/physical_body_declared.py`), and a test pins that value. This change does not flip either one. There is no measurement yet. The later patch changes the probe and the declared fact together, after the playback section is measured. The mic line stays the camera mic, card 1, capture only. The note does not say the bridge is live until acceptance check 2 has happened on the car.

## Files likely to touch

This change touches only:

- `docs/superpowers/specs/2026-12-11-body-car-explore-talk-spec.md` (this spec)
- `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` §8.2 (a pointer)
- `docs/superpowers/specs/2026-12-08-body-car-phase3-perception-spec.md` (D1 points here)
- `docs/hardware/orion-body-wiring.md` (speaker line)
- `tests/test_body_explore_talk_spec.py` (the written rules stay put)

A later patch, after Juniper says to build it, would touch:

- the Pi body runtime, for hold-to-talk capture, speaker playback, and a `/ws` client
- Hub, so that socket's `audio` message is the turn it already runs, and `audio_response` goes back to the Pi
- `services/orion-body-runtime/app/senses.py`, so a playback device can be observed
- `orion/body_atlas/physical_body_declared.py`, so `speaker_fitted` can change after a measurement, and the test that pins `"false"` today
- the switch and the quiet setting, still defaulting off and to 300 seconds
- tests that a live session can speak once, and that ending the session stops the clock

## Non-goals

- A second conversation stack, a wake word, or a clock that runs with no session.
- A 180 second gap.
- A path from attention, or from speech, into the motors.
- The roaming loop. Nothing measures a place.
- Unattended drive.
- A battery reading, or watt-hours guessed from motor speed.
- Sending mail, reading, or the game to the car speaker.
- Starting the hold code in PR #4986.
- Claiming the speaker works before `/proc/asound` shows a playback device.
- Closing issue #4932, issue #4767, issue #4744, issue #4449, issue #4966, issue #5004, issue #4945, issue #4948, issue #4963, or issue #4970. Issue #4966 stays a separate choice about stick freshness.

## Acceptance checks

These are for the later build. This pull request only writes them down.

1. Switch off. She arms a session and holds talk. The car records nothing and the speaker stays quiet.
2. Switch on, session live. She holds talk, speaks, and lets go. The words show up as a normal chat turn, and she hears the reply from the speaker.
3. She hears a reply, then stays quiet for five minutes, and the lease is still `live` at the end of that quiet. He speaks once. He does not start that line while the earlier turn is still running. The line is a real sentence about the current look, or one short question. A 180 second clock does not exist. If the lease ended during the quiet, he does not speak.
4. She ends the session. The clock stops, the mic stops, and a later tick does not speak.
5. A spoken turn sends nothing to the motors. The session does not stay alive because he talked.
6. The wiring note names the measured speaker, or it says the playback device is not verified. It does not say the bridge is live before check 2 has happened.

## Recommended next patch

None until this design is merged, Juniper asks for the bridge, and issue #5031, issue #5034, and issue #5035 are done. The speaker has to be measured, a tick has to be stored, and the car socket has to have a host check. The bridge is one patch, switch off: the Pi records while talk is held and hands the clip to Hub, Hub calls the transcribe and speak paths it already has, the Pi plays the audio Hub returns, and the five-minute quiet starts after playback. Turn the switch on only after one attended session passes checks 2, 3, and 4.
