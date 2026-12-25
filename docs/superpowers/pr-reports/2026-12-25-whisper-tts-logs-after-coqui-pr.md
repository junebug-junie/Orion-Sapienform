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

- `_import_coqui()` remembers the log level, imports Coqui, and puts the level back, also when the import fails.
- `CoquiBackend` uses it. It is the only place in the running service that imports Coqui.
- One new test.

## Outcome moved

INFO lines after the voice loads: hidden before, shown after, in the service's real image.

## Current architecture

The service sets its log to INFO at boot, then loads the voice in the background. That load moved the root logger from INFO to WARNING for the rest of the process.

## Architecture touched

`orion-whisper-tts` only. No contract changed.

## Files changed

- `services/orion-whisper-tts/app/tts.py`: the import helper and its one caller
- `services/orion-whisper-tts/tests/test_tts_import_keeps_log_level.py`: the test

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
pytest services/orion-whisper-tts/tests     116 passed
The new test fails with the fix taken out (assert 30 == 20).
```

## Evals run

None. This changes logging only, and this service has no eval for its log.

## Docker/build/smoke checks

```text
In throwaway CPU-only containers from the service's image:
  without the fix, importing Coqui moves the root level from 20 (INFO) to 30 (WARNING)
  with the fix, INFO lines show after the voice loads
  a forced import failure: the error is raised and the level is back at 20
```

## Review findings fixed

- Finding: the comment blamed Coqui itself. The change comes from `numpy.distutils`, and importing that earlier would bring the bug back.
  - Fix: the comment names the real cause and the trap.
  - Evidence: `_import_coqui()` in `app/tts.py`.
- Finding (low, not changed): INFO lines are missing while the import runs.
  - Reason: it happens once per boot, and warnings and errors still show.

## Restart required

After the merge, and only with Juniper's yes. Orion's voice and voice input stop while the container is rebuilt and its models load.

```bash
docker compose --env-file .env --env-file services/orion-whisper-tts/.env -f services/orion-whisper-tts/docker-compose.yml up -d --build
```

Then look for `tts_warm_done` after the boot, and `Sent TTS reply` after a spoken reply.

## Risks / concerns

- Severity: low
- Concern: other libraries' INFO lines come back too, so this log gets longer.
- Mitigation: INFO is the level the service already asks for.
