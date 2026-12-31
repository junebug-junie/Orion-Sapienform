# Orion's voice: no more minutes of silence, and a sound while it is on its way

## Why this exists

When Juniper talked with Orion by voice on 2026-12-23, Orion stopped for up to a minute at a time in the middle of a reply, and nothing said whether a reply was still coming. She asked for a gentle pulse while something is happening, a gentle sound just before Orion speaks, and for the long stops to go away.

The stops had three causes, all in the logs. The voice model loaded on the first request of the day (100 seconds). The seven recordings Orion's voice is built from were read again for every sentence. And athena's CPU was full, so each part of the reply took 1.5 to 3.5 times as long to make as to play, while the page started playing the first part at once.

## The broader arc

No broader arc found. Searched `docs/superpowers/specs/` and the open issues for voice, speech and TTS. The voice-mirror design is about how Orion writes, not about sound.

## What came before

- PR #2043 cut a reply into parts, so the voice starts before the whole reply is made. This change decides when the first part may start.
- PR #2045 stopped one stuck clip from blocking every later one. That guard stays.
- PR #2021 built Orion's voice from several recordings. This change reads them once.
- PR #2697 moved speech to the small P4 card. The part sizes were measured on a faster one.

## Related tickets

None. Searched the open issues for voice, speech and TTS; the ones there are about other things. This came from Juniper directly.

## What this changes

With the TTS switch on, in Hub chat:

- Juniper hears three soft notes every four seconds from when she sends until the voice starts.
- She hears a gentle two-note chime about a second before Orion's first word.
- Orion starts once the page works out that the rest will be ready in time. A slow reply has one wait at the front, with the pulse playing, and not a stop between every part.
- Turning TTS off stops the voice at once, also for replies still on their way.
- The first spoken reply after a restart no longer waits for the voice to load.

## What this does not do

- It does not make Orion think faster. One of those turns took 441 seconds before any voice was made. The pulse covers that wait; it does not shorten it.
- It does not move the voice to a faster card or free athena's CPU. It raises the speech service's share of a full CPU.
- It is not deployed. How it sounds, and how fast it is on the P4 under load, are `UNVERIFIED` until then.
- The Kia client ignores the new messages and plays as before. It gets the faster speech service.

## Summary

- Page: `voice-cues.js` holds the pulse, the chime and the start rule. `app.js` wires them in.
- Hub: sends `tts_pending` when speech is dispatched, `tts_finished` when no more clips will come (also after a failure), and `chunk_chars` on each clip.
- Speech service: both models load at boot, the reference recordings are read once, and one clip is made at a time.
- Speech service container: `cpu_shares: 8192` and `OMP_NUM_THREADS=4`.

## Outcome moved

The real slow reply of 2026-12-23, replayed through the start rule with its logged timings: longest stop under 1 second. As played that day the stops were about 21, 52 and 42 seconds.

## Current architecture

Hub cut the reply into parts and sent each clip as it was made. The page played each clip the moment it landed. The speech service loaded its model on first use and ran requests in a shared thread pool.

## Architecture touched

`orion-hub` (chat websocket frames, chat page) and `orion-whisper-tts` (boot, synthesis, compose). No bus channel or bus schema changed.

## Files changed

- `services/orion-hub/static/js/voice-cues.js`: the pulse, the chime, the start rule, and dropping hushed replies
- `services/orion-hub/static/js/app.js`: wiring, and TTS off stops the voice
- `services/orion-hub/templates/index.html`: loads the new script
- `services/orion-hub/scripts/websocket_handler.py`: the two frames and `chunk_chars`
- `services/orion-whisper-tts/app/tts.py`: reference recordings read once
- `services/orion-whisper-tts/app/tts_worker.py`, `stt_worker.py`, `main.py`: load at boot, one clip at a time, a fair time limit
- `services/orion-whisper-tts/Dockerfile`, `docker-compose.yml`: thread cap and CPU priority
- Tests, the browser eval, both READMEs, and a comment in `.env_example`

## Schema / bus / API changes

- Added: websocket frames `{"kind": "tts_pending"}` and `{"kind": "tts_finished"}` with `correlation_id`; `chunk_chars` on clip frames
- Removed: none
- Renamed: none
- Behavior changed: `WHISPER_TTS_SYNTH_TIMEOUT_SEC` now starts when a clip's turn comes; the wait before it has a limit of the same length
- Compatibility notes: a new page with an old Hub plays clips at once, as today. An old page ignores the new frames.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: comment only
- local `.env` synced: not needed, no key changed
- skipped keys requiring operator action: none

## Tests run

```text
node --test voice-cues.test.js turn-tracker.test.js     21 passed
pytest services/orion-whisper-tts/tests                 115 passed
pytest, the Hub tests that touch voice or the page      2915 passed, 83 skipped, 2 failed
  test_handle_tts_fields_frontend   read only the first 800 characters of the function; fixed, passes
  test_energy_bill_routes (one PDF test)   fails the same way on main here; not from this change
```

## Evals run

```text
services/orion-hub/evals/turn_lanes_browser.py (real page, headless Chromium)   0 failed
  new checks: the pulse and its rhythm, the held start, no stop between parts, the chime's timing,
  no pulse over the voice, TTS off drops a held reply, no pulse with TTS off
```

## Docker/build/smoke checks

```text
Old and new speech path on the real XTTS model with Orion's real voice, same random seed,
in a throwaway CPU-only container: three texts, same length to the sample, largest difference
1 step of 32768 (rounding). "Yes.": 3.1 s before, 0.9 s once the recordings are cached (CPU times).
The image has not been rebuilt, and the GPU path has not been run.
```

## Review findings fixed

- Finding: a clip's time limit included its wait behind another page's clip.
  - Fix: the limit starts when its turn comes; a timed-out clip keeps its place until its thread ends.
  - Evidence: three tests in `test_tts_worker_replies.py`.
- Finding: turning TTS off while a reply was held did not stop it from speaking later.
  - Fix: off drops the replies on their way and stops the playing clip.
  - Evidence: browser eval, "turning TTS off drops a reply that was held".
- Finding (second pass, in the fix above): a turn silenced earlier also silenced a later reply, sent with TTS back on.
  - Fix: silencing one turn touches that turn only.
  - Evidence: a unit test and a browser check, both seen to fail with the bug put back.
- Finding: a held reply only started when the next clip landed.
  - Fix: a timer starts it when the wait is over.
  - Evidence: `voice-cues.test.js`, "a held reply starts when enough has been waited".
- Finding: a normal-speed host also held the first clip.
  - Fix: the plan counts the chime's lead.
  - Evidence: `voice-cues.test.js`, "a fast voice starts on its first clip".
- Finding: the page could not see time spent waiting behind another page's reply.
  - Fix: it uses the gap between clips when that is longer.
  - Evidence: `voice-cues.test.js`, "time spent waiting behind another page counts as slow".

## Restart required

After the merge, and only with Juniper's yes. Speech and voice input stop while the speech container is rebuilt and its models load. Hub restarts too.

```bash
docker compose --env-file .env --env-file services/orion-whisper-tts/.env -f services/orion-whisper-tts/docker-compose.yml up -d --build
docker compose --env-file .env --env-file services/orion-hub/.env -f services/orion-hub/docker-compose.yml up -d --build
```

Then: look for `stt_warm_done` and `tts_warm_done`, run the speed check below, and have Juniper listen.

**Speed check, with a pass mark.** Ratio = `synthesis_ms` / 1000 / `duration_sec`, from Hub's `voice.tts.done` lines. Read at least 10 clips made while athena's 1-minute load is 130 or more, the low end of the load on 2026-12-23. A quiet hour does not count.

| Median ratio | Extra wait after the first clip (one-minute reply) | Verdict |
|---|---|---|
| 0.6 or less, no clip over 0.8 | under 10 s, usually under 5 s | pass |
| up to 1 | up to about 20 s | keep it, not done: find what is left |
| over 1 | over 20 s | the CPU share was not enough: move the voice to a faster card or host |

On 2026-12-23, 20:16 to 21:00 UTC, 22 clips had ratios from 0.54 to 3.88. A failed check is no reason to roll back: the old code is no faster, and puts the same waiting inside the reply.

## Risks / concerns

- Severity: medium
- Concern: on a very busy athena the voice may still be made slower than it plays. Then there is one long wait at the front.
- Mitigation: the pulse plays during the wait, and the check after the deploy measures it.

- Severity: medium
- Concern: the CPU priority was only checked on one core with three busy loops. That shows the weight works (532 against the default 100 on this host). It does not predict a host with 96 busy cores, and it does not count against work outside containers, which has its own equal half.
- Mitigation: the speed check above is only valid at real load.

- Severity: low
- Concern: between the pull and the Hub restart, the new page talks to the old Hub. Clips play at once as today, so stops inside a reply are still possible, with the chime again after each long one. The pulse ends with the turn, before the first clip.
- Mitigation: restart Hub right after the pull. The browser eval covers this state.

- Severity: low
- Concern: the pulse and chime are quiet by design, and nobody has heard them yet.
- Mitigation: the levels are two constants at the top of `voice-cues.js`.
