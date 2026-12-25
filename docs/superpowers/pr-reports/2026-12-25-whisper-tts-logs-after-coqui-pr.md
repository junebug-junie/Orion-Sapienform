# The speech service's log goes quiet once Orion's voice loads

## Why this exists

When Orion's voice is slow or fails, the speech service's own log cannot say why, because most of it goes missing as soon as the voice has loaded. This was found on 2026-12-24, right after PR #5849 went live: the line that says the voice is ready (`tts_warm_done`) never appeared, although the voice worked.

Loading the voice library (Coqui) sets the whole service's log to warnings only. The cause is `numpy.distutils`, which Coqui pulls in through scipy.

## The broader arc

No broader arc found. Searched `docs/superpowers/specs/` for Coqui and whisper-tts, and the issues for whisper-tts, TTS log, Coqui and log level.

## What came before

- PR #5849 made the voice load at boot and stopped the long silences in a spoken reply. Its check after the deploy looks for `tts_warm_done`, and that is how this showed up.

## Related tickets

None. The searches above found no issue about this.

## What this changes

Whoever looks into a slow or failed reply can see the speech service's normal log lines again: when the voice was ready, and each reply sent. Orion's voice itself does not change.

## What this does not do

- It does not make speech faster or change how it sounds.
- Normal log lines are still missing while the library is loading (about 21 seconds in a cold container). Warnings and errors show throughout.
- It is not deployed. The effect on the running service is `UNVERIFIED`.

## Summary

- `_import_coqui()` imports Coqui and then sets the log to INFO, also when the import fails or something silenced the log earlier.
- `CoquiBackend` uses it. It is the only place in the running service that imports Coqui.
- The image build now runs a check with the real library, and fails if INFO lines would be hidden.
- Also here: the overdue review of the `rpt_lamme_recurrence` note, which turned CI red on every open branch. The text is the same as in PR #5898, PR #5909 and PR #5911.

## Outcome moved

INFO lines after the voice loads: hidden before, shown after, in the service's real image.

## Current architecture

The service sets its log to INFO at boot, then loads the voice in the background. That load moved the root logger from INFO to WARNING for the rest of the process.

## Architecture touched

`orion-whisper-tts` only, plus the reviewed note in the sentience instruments list. No contract changed.

## Files changed

- `services/orion-whisper-tts/app/tts.py`: the import helper and its one caller
- `services/orion-whisper-tts/tests/test_tts_import_keeps_log_level.py`: the test
- `services/orion-whisper-tts/scripts/check_log_after_coqui.py`: the check with the real library
- `services/orion-whisper-tts/Dockerfile`: runs that check
- `orion/sentience_striving_program/instruments.yaml`: the overdue note review

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: more log lines from this service
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed, no key changed
- skipped keys requiring operator action: none

## Tests run

```text
pytest services/orion-whisper-tts/tests     117 passed
```

## Evals run

None. This changes logging only, and this service has no eval for its log.

## Docker/build/smoke checks

```text
docker build under a throwaway tag: passes, the new step prints
  log_after_coqui ok=True root_level=20 handlers=1
CPU-only containers from the service's image (numpy 1.22.0, scipy 1.11.4, TTS 0.22.0):
  check_log_after_coqui.py           ok=True, root_level=20
  the same with the fix taken out    ok=False, root_level=30, exit 1
  with --speak (real voice, one clip) ok=True, root_level=20, INFO lines show
  app/main.py's own logging, warm_tts() and process_tts_request() with a stand-in bus, real voice on CPU:
    with the fix     tts_warm_done and "Sent TTS reply" both show
    before the fix   the reply is published, and not one [WHISPER-TTS] line shows
  a trace of the change: numpy/distutils/log.py line 89, through setuptools/_distutils/log.py
```

## Review findings fixed

- Finding: the comment blamed Coqui itself. The change comes from `numpy.distutils`, and importing that earlier would bring the bug back.
  - Fix: the comment names the real cause. The later fix below removes the trap.
  - Evidence: `_import_coqui()` in `app/tts.py`.
- Finding (Orion): putting back the level found on entry does nothing if the log was already silenced.
  - Fix: INFO is set, whatever was there.
  - Evidence: the test runs from INFO and from WARNING.
- Finding (Orion): the test uses a stand-in library, so a new library could silence the log unseen.
  - Fix: the image build checks the real one.
  - Evidence: the check fails with the fix taken out.
- Finding (low, not changed): INFO lines are missing while the import runs.
  - Reason: it happens once per boot, and warnings and errors still show.

## Restart required

After the merge, and only with Juniper's yes. Orion's voice and voice input stop while the container is rebuilt and its models load.

```bash
docker compose --env-file .env --env-file services/orion-whisper-tts/.env -f services/orion-whisper-tts/docker-compose.yml up -d --build
```

Proof after the deploy: `tts_warm_done` after the boot, and `Sent TTS reply` after a spoken reply. Both lines get pasted on the pull request.

## Risks / concerns

- Severity: low
- Concern: other libraries' INFO lines come back too, so this log gets longer.
- Mitigation: INFO is the level the service already asks for.

- Severity: low
- Concern: the build check covers what the import does. A library that silences the log only while a clip is made would pass it.
- Mitigation: `check_log_after_coqui.py --speak` covers that by hand; it needs the model files, which the build does not have.
