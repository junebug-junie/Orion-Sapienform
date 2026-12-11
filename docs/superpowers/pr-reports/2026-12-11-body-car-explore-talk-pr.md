## Why this exists

Orion can sit at the car with Juniper, but he cannot talk through the car. The mic is on the camera. A speaker was reported plugged in on 2026-12-11, and that report is not a measurement yet. There was no written mode for looking and talking in the same session.

## The broader arc

The body car arc: Orion has a car body and can ask for one small move while Juniper is there. The parent plan is `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. Section 8.2 keeps conversation on the Hub speech path. Phase 7 is the car in attention beside the conversation, then one low-risk look. This pull request is the explore-and-talk design for that session. It is not the attention hold.

## What came before

- PR #4683 put the car runtime and the body session on the bus.
- PR #4737 wrote the Phase 3 senses spec. The camera mic is fitted. Capture and the speech bridge were left for later.
- PR #4964 made Orion hear the car's real answer to a move, and set the session idle and the stick-freshness windows to 600 seconds.
- PR #4967 let a chat turn ask for a move and write the ask down.
- PR #4986, still open, is the attention hold so talk and a live session both stay. This design does not start that code.

## Related tickets

- Stick freshness and the session idle window are different clocks, both 600 seconds on the car today, and this design does not choose whether stick freshness stays at 600 or goes back to 300 (issue #4966).

## What this changes

A person can read how explore and talk fit in one session she starts. After this merges, the parent plan, the Phase 3 note, and the wiring note point at that design. Nothing on the running system changes. UNVERIFIED as behavior, because this pull request is documents only.

## What this does not do

- It does not record from the mic, play a speaker, or start a clock.
- It does not add a second conversation path or a wake word.
- It does not let speech or attention start a motor.
- It does not let Orion drive while Juniper is away.
- It does not build "go closer." The car cannot measure a place.
- It does not measure the speaker. Playback stays unverified until `/proc/asound` shows a playback device.
- It does not close issue #4932 or decide issue #4966.

## Summary

- New design: `docs/superpowers/specs/2026-12-11-body-car-explore-talk-spec.md`.
- One session Juniper arms. She holds talk. The Pi records only while she holds it and hands the clip to Hub. Hub calls the speech paths it already has. The Pi plays the audio Hub returns.
- The next spoken line waits until she has heard the reply, then five minutes of quiet. A 180 second gap is rejected, because a turn can take five minutes.
- The clock speaks only if the lease is still live. Speech does not reset the idle clock or the stick gate.
- The speaker line in the wiring note is an operator report, not a measurement.

## Outcome moved

The plan now has one place that says how Orion talks during an explore session. Before this, section 8.2 said to use Hub, and Phase 3 said the bridge was later, and neither said when he may speak.

## Current architecture

Hub publishes speech-to-text and text-to-speech requests. `orion-whisper-tts` consumes them. A turn starts when the browser socket hands Hub a clip. The Pi cannot push audio into that turn. The camera mic is ALSA card 1, capture only. No playback device has been measured. A car session ends after 600 seconds with no remote-control telemetry and no Orion move request.

## Architecture touched

Documents only. No service, bus channel, schema, or config.

## Files changed

- `docs/superpowers/specs/2026-12-11-body-car-explore-talk-spec.md`: the design.
- `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`: section 8.2 points at it.
- `docs/superpowers/specs/2026-12-08-body-car-phase3-perception-spec.md`: the deferred bridge points at it.
- `docs/hardware/orion-body-wiring.md`: the speaker report is unverified.
- `tests/test_body_explore_talk_spec.py`: the locked gap, the Hub path, and the unverified speaker stay written.
- `docs/superpowers/pr-reports/2026-12-11-body-car-explore-talk-pr.md`: this report.

## Schema / bus / API changes

- Added: none in this pull request. The spec proposes `EXPLORE_TALK_ENABLED` (default off) and `EXPLORE_TALK_QUIET_SEC` (default 300) for a later patch.
- Removed: none
- Renamed: none
- Behavior changed: none on the running system
- Compatibility notes: the later patch must not have the Pi publish on `orion:stt:intake`. Hub already publishes there.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not applicable
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest tests/test_body_explore_talk_spec.py -q
2 passed in 0.13s
git diff --check (clean)
```

## Evals run

```text
No eval. This change is a design document. It does not change a runtime behavior an eval could score.
```

## Docker/build/smoke checks

```text
Not applicable. No service, image, or compose file changed.
```

## Review findings fixed

- Finding: the spec said Hub listens on the speech intakes, and the Pi would publish a speech-to-text request. Hub publishes those requests. `orion-whisper-tts` consumes them. A Pi publish does not start a chat turn.
  - Fix: the Pi hands the clip to Hub the way the browser does. Hub calls transcribe and speak.
  - Evidence: `services/orion-hub/scripts/bus_clients/tts_client.py` `transcribe` and `speak`; `services/orion-whisper-tts/app/stt_worker.py`.
- Finding: the spec said remote-control proof keeps the session alive. The lease ends after 600 seconds with no `rc` telemetry and no Orion move request. A five-minute turn plus five minutes of quiet can land on that end.
  - Fix: speech resets neither clock. The clock speaks only if the lease is still live. Issue #4966 is left open.
  - Evidence: `last_activity_mono` in `services/orion-body-runtime/app/session.py`; resets in `services/orion-body-runtime/app/runtime.py`.
- Finding: the wiring table said the speaker was plugged in. That table is for measured devices, and nothing has read `/proc/asound` for playback.
  - Fix: the table says no playback device measured. Juniper's report stays an unverified note.
  - Evidence: `docs/hardware/orion-body-wiring.md` opens by saying anything not measured is `UNVERIFIED` or `not_fitted`.
- Finding: Orion's first review. "The same way the browser does" did not say which socket plays audio, and `client_audio_meta` drops unknown keys. The audio leaf forces playback false. The declared mic fact pins `speaker_fitted` false. The frame router only accepts `drive_window` and `inspect_look`. The doc test was not named in a workflow.
  - Fix: the spec names the `/ws` client, `audio_origin=car`, the probe gap, the two frame tags, and Hub as the owner of the quiet timer. The test is named in `orion-static-gates.yml` and `orion-body-runtime-tests.yml`. The probe and the declared fact stay for a follow-up, because there is still no measurement.
  - Evidence: `websocket_handler.py` transcribes `audio`; `voice_stt_errors.py` allowlist; `senses.py` `audio_leaf`; `policy.py` selection tags.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: PR #4986 also edits the wiring note and the parent plan. This branch edits the speaker lines and section 8.2. That pull request edits the battery section and section 18.2.
- Mitigation: the hunks do not overlap. Merge order can be either one first.
- Severity: low
- Concern: a slow turn plus the five-minute quiet is about as long as the session idle cap, so the clock line may not happen unless Juniper keeps the session alive with the sticks or a move.
- Mitigation: the spec says the clock stays quiet if the lease has ended. Speech is not allowed to extend the lease.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5022
