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
- Privacy: the room is not recorded between turns. Other Hub speech (mail, reading, the game) stays on the browser.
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

No new chat service and no new bus channel. The Pi does not publish to `orion:stt:intake` or `orion:tts:intake`. While she holds talk, the Pi records a clip and hands it to Hub the same way the browser socket hands Hub a clip. Hub calls the transcribe path it already has. The transcript enters the same chat turn, marked as the car session. Hub calls the speak path it already has. The Pi plays the audio Hub returns.

One switch, `EXPLORE_TALK_ENABLED`, default off. It is not added to env files in this change. Off means the Pi does not record and does not play, even if a speaker is plugged in. On means the clock may run only while `orion_session.status` is `live`.

One quiet setting, `EXPLORE_TALK_QUIET_SEC`, default 300. The quiet starts when the speaker has finished the reply, not when the turn starts. A slow turn can take five minutes, so the time from one line to the next is about ten minutes. A shorter quiet starts the next line sooner after she hears him. Zero means he only answers her. A 180 second gap is rejected. It is shorter than a slow turn, so it would fire before the line exists.

The next line does not start while a turn is still running. If she holds talk during the quiet, her turn wins and the clock waits until she has heard the reply.

Each clock line is one normal chat turn. If the camera has a new look from this session, he talks about that. If it does not, he asks one short question. An empty line is a failed tick. The clock does not open the camera when the session has ended. The camera still runs only in a drive window or on request (Phase 3 D2). An explore session she armed is that request.

A spoken reply stamps `world:chat`. A move stamps the car session. Neither starts the other. Speech resets neither `last_activity_mono` nor `last_rc_mono`. Talking does not keep the lease alive, and it does not refresh the stick gate that allows the next move.

A slow turn plus five minutes of quiet is about the same ten minutes as the idle cap. The clock speaks only when the lease is still `live` at the end of the quiet. If the lease has ended, the clock does not speak. She keeps the lease alive the way she already does: an `rc` telemetry line, or an Orion move request. The arm expiry still ends the lease on its own clock.

This design does not decide issue #4966. That issue asks whether stick freshness stays at 600 seconds or goes back to 300. This design reads the idle clock and leaves that choice alone.

The wiring note keeps the speaker as no playback device measured. Juniper's 2026-12-11 plug-in is an operator note, playback **UNVERIFIED**, until `/proc/asound` names the card. The mic line stays the camera mic, card 1, capture only. The note does not say the bridge is live until acceptance check 2 has happened on the car.

## Files likely to touch

This change touches only:

- `docs/superpowers/specs/2026-12-11-body-car-explore-talk-spec.md` (this spec)
- `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` §8.2 (a pointer)
- `docs/superpowers/specs/2026-12-08-body-car-phase3-perception-spec.md` (D1 points here)
- `docs/hardware/orion-body-wiring.md` (speaker line)
- `tests/test_body_explore_talk_spec.py` (the written rules stay put)

A later patch, after Juniper says to build it, would touch:

- the Pi body runtime, for hold-to-talk capture and speaker playback
- Hub, so a car clip enters the turn it already runs, and the spoken audio goes back to the Pi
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

None until this design is merged and Juniper asks for the bridge. The bridge is one patch, switch off: the Pi records while talk is held and hands the clip to Hub, Hub calls the transcribe and speak paths it already has, the Pi plays the audio Hub returns, and the five-minute quiet starts after playback. Turn the switch on only after one attended session passes checks 2, 3, and 4.
