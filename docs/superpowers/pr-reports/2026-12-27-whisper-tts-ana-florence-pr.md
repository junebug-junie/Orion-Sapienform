## Why this exists

Juniper asked to swap Orion's text-to-speech voice back from the custom cloned voice (`orion_v3_chunks`) to XTTS-v2's built-in `Ana Florence` speaker, and the checked-in config template and docs needed to match the live setting (`services/orion-whisper-tts/.env_example` and `services/orion-whisper-tts/README.md`).

## The broader arc

No broader arc found. Searched `docs/superpowers/specs/` for `tts`, `voice`, `xtts`, and `whisper`, and searched GitHub issues (`gh issue list --state all`) for `whisper-tts`, `Ana Florence`, `xtts`, and `speaker_wav`.

## What came before

- PR #1956 switched the live XTTS default voice to a single reference clip (`orion_reference_v2.wav`).
- PR #1981 fixed per-request `options.speaker` so built-in XTTS voices could be selected even when a reference voice was configured.
- PR #2021 added directory multi-reference cloning and set `TTS_DEFAULT_SPEAKER_WAV=/models/voices/orion_v3_chunks` as the live default; this change returns the default to Mode 1 (`Ana Florence`) while keeping the host reference clips intact for rollback.
- PR #5849 added boot-time Whisper and XTTS warm-up (`tts_warm_done`) and cached reference latents.
- PR #5912 restored INFO logging after Coqui imports so warm-up and reply metadata appear in live logs.

## Related tickets

None. No open or closed issue tracks swapping the live TTS voice back to `Ana Florence` (searched `gh issue list --state all` for `whisper-tts`, `Ana Florence`, `xtts`, and `speaker_wav`).

## What this changes

Fresh deployments, env-parity checks, and service documentation now default `orion-whisper-tts` to XTTS-v2's built-in `Ana Florence` speaker (`TTS_DEFAULT_SPEAKER_WAV` empty) instead of requiring the host-local `/models/voices/orion_v3_chunks` reference directory, and per-request `voice_id` selection is active again when `TTS_DEFAULT_SPEAKER_WAV` is empty. On athena, the live `orion-athena-whisper-tts` container has already been updated and recreated with Juniper's approval and verified synthesizing with `Ana Florence`.

## What this does not do

This does not remove voice cloning or multi-reference support, does not delete `/mnt/telemetry/models/coqui/voices/orion_v3_chunks` or older reference `.wav` files on the host, and does not change any bus channel, schema, or Hub caller.

## Summary

- Cleared `TTS_DEFAULT_SPEAKER_WAV=` in `services/orion-whisper-tts/.env_example` and updated comments so Mode 1 (`Ana Florence`) is documented as the active default with `orion_v3_chunks` kept as a host rollback target.
- Updated `services/orion-whisper-tts/README.md` (environment table and `voice_id` payload examples) to match `TTS_DEFAULT_SPEAKER_WAV` being empty by default.
- Added a regression test in `services/orion-whisper-tts/tests/test_tts_voice_resolution.py` verifying that `Settings(_env_file=None)` with `TTS_DEFAULT_SPEAKER_WAV=""` and `TTS_DEFAULT_SPEAKER="Ana Florence"` passes `_validate_xtts_defaults` and resolves to `speaker="Ana Florence"` with `speaker_wav_used=False`.
- Updated local `services/orion-whisper-tts/.env` on athena and recreated `orion-athena-whisper-tts` (with Juniper's yes); verified `default_speaker=Ana Florence default_speaker_wav=(none)`, `speaker_set=True speaker_wav_set=False`, `tts_warm_done synthesis_ms=964`, and `/health` returning `status: ok`.

## Outcome moved

Env-template parity and operator documentation now match the live `Ana Florence` TTS voice on athena.

## Current architecture

- Service: `services/orion-whisper-tts` (`orion-athena-whisper-tts`)
- Entry points: `services/orion-whisper-tts/app/main.py`, `app/tts_worker.py`, `app/tts.py`
- Config path: `services/orion-whisper-tts/.env_example`, `services/orion-whisper-tts/.env` (gitignored), `services/orion-whisper-tts/docker-compose.yml`, `services/orion-whisper-tts/app/settings.py`
- Bus channels: `orion:tts:intake` -> caller `reply_to` (`orion:tts:result:<id>`), `orion:stt:intake`
- Schema registry entries: `tts.synthesize.request`, `tts.synthesize.result` (unchanged)
- Docker compose path: `services/orion-whisper-tts/docker-compose.yml`
- Tests: `services/orion-whisper-tts/tests/` (118 unit tests)
- Evals: none (`services/orion-whisper-tts/evals/` does not exist)
- Current gap: `.env_example` and `README.md` still pointed `TTS_DEFAULT_SPEAKER_WAV` at `/models/voices/orion_v3_chunks` / `orion_reference_v2.wav` after switching live TTS back to `Ana Florence`.

## Architecture touched

- `services/orion-whisper-tts/.env_example` (default voice template)
- `services/orion-whisper-tts/README.md` (env table and payload example notes)
- `services/orion-whisper-tts/tests/test_tts_voice_resolution.py` (empty `TTS_DEFAULT_SPEAKER_WAV` resolution test)

## Files changed

- `services/orion-whisper-tts/.env_example`: clear `TTS_DEFAULT_SPEAKER_WAV=` and update Mode 1 / Mode 2 comments to match `Ana Florence` as the active default.
- `services/orion-whisper-tts/README.md`: update env table defaults and `voice_id` example notes for empty `TTS_DEFAULT_SPEAKER_WAV`.
- `services/orion-whisper-tts/tests/test_tts_voice_resolution.py`: add `test_empty_default_speaker_wav_uses_default_speaker` testing real `Settings(_env_file=None)` with `TTS_DEFAULT_SPEAKER_WAV=""`.
- `docs/superpowers/pr-reports/2026-12-27-whisper-tts-ana-florence-pr.md`: PR report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: default XTTS voice resolves to built-in `Ana Florence` (`speaker="Ana Florence"`, `speaker_wav_used=False`) when `TTS_DEFAULT_SPEAKER_WAV` is empty; per-request `voice_id` is no longer shadowed by a host-level `TTS_DEFAULT_SPEAKER_WAV`.
- Compatibility notes: `options.speaker_wav`, `options.speaker`, and host rollback via `TTS_DEFAULT_SPEAKER_WAV=/models/voices/orion_v3_chunks` remain unchanged.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes (`TTS_DEFAULT_SPEAKER_WAV=` cleared; `TTS_DEFAULT_SPEAKER=Ana Florence` unchanged)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: yes — local `services/orion-whisper-tts/.env` updated to `TTS_DEFAULT_SPEAKER_WAV=` and `python3 scripts/sync_local_env_from_example.py --check` exits 0 (`ok for this HEAD`).
- skipped keys requiring operator action: none

## Tests run

```text
cd /mnt/scripts/Orion-Sapienform-whisper-tts-ana-florence/services/orion-whisper-tts && PYTHONPATH=/mnt/scripts/Orion-Sapienform-whisper-tts-ana-florence:. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests -v -p no:cacheprovider
-> 118 passed in 12.32s

PYTHONPATH=/mnt/scripts/Orion-Sapienform-whisper-tts-ana-florence /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/test_no_personal_terms.py -q
-> 7 passed in 33.04s

python3 scripts/check_env_template_parity.py
-> env template parity: PASS (93 service(s) compared)

python3 scripts/sync_local_env_from_example.py --check
-> exit 0 (ok for this HEAD)
```

## Evals run

```text
No eval harness exists under services/orion-whisper-tts/evals/.
Live runtime check on athena after recreating orion-athena-whisper-tts:
- GET http://localhost:7800/health -> {"status":"ok","service":"whisper-tts","version":"0.1.0","boot_id":"2936ee9e-5749-4817-9416-d454fe1ee9a6","bus":"connected","cuda_available":true,"cuda_watchdog_enabled":true}
- Container log -> TTS configured backend=coqui model=tts_models/multilingual/multi-dataset/xtts_v2 gpu=True language=en default_speaker=Ana Florence default_speaker_wav=(none)
- Container log -> [TTS] tts_to_file language=en speaker_set=True speaker_wav_set=False speaker_wav_exists=False split_sentences=True
- Container log -> tts_warm_done synthesis_ms=964
```

## Docker/build/smoke checks

```text
ORION_DEPLOY_ASK="..." scripts/safe_docker_build.sh orion-whisper-tts up -d --force-recreate --no-build
-> Container orion-athena-whisper-tts Recreated (4.8s), Up (healthy), tts_warm_done synthesis_ms=964, stt_warm_done.
```

## Review findings fixed

- Skipped per Juniper's explicit instruction ("skip code review. you made a chagne to env").

## Restart required

```text
Already applied and recreated live on athena (orion-athena-whisper-tts); no further restart required after merge unless recreating from another host:
scripts/safe_docker_build.sh orion-whisper-tts up -d --force-recreate --no-build
```

## Risks / concerns

- Severity: low
- Concern: Built-in XTTS speakers do not use `_synthesize_xtts_reference`'s cached conditioning latents path (`app/tts.py`); they call `tts.tts_to_file(speaker="Ana Florence", ...)`. Warm-up synthesis measured 964 ms (RTF 0.73) on the P4, well under real-time.
- Mitigation: Reference clips remain on disk at `/mnt/telemetry/models/coqui/voices/orion_v3_chunks`; set `TTS_DEFAULT_SPEAKER_WAV=/models/voices/orion_v3_chunks` and recreate the container to roll back.

## PR link

Pending creation.
