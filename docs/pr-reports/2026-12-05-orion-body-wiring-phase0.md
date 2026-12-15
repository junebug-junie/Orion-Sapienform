## Summary

- Phase 0 measured Hermes + ELEGOO wiring inventory at `docs/hardware/orion-body-wiring.md`.
- Snapshot observe-era firmware and ship v1.1 RC+Pi TTL firmware under `firmware/orion-body-uno/`.
- Add Hermes-only `services/orion-body-runtime` serial protocol + CLI + unit tests + CI workflow.
- Keep body-runtime off athena/circe auto-rebuild (`exclude_services.txt` + circe allowlist) with CI tests that run.
- Mark E_STOP / battery / bus body-state / Docker serial as open; attended lab `m` only.

## Outcome moved

Embodiment Phase 0 has an in-repo wiring doc, firmware home, and a tested serial contract. Pi→motor lab path exists on Hermes under TTL; Phase 2 / `ORION_COMMAND` / bus body state are **not** claimed.

## Current architecture

Physical embodiment architecture v2 (PR #4445) required `docs/hardware/orion-body-wiring.md` and in-repo firmware/runtime homes. This PR supplies those plus a first runtime slice.

## Architecture touched

- Hardware wiring doc (measured inventory + v1.1 arbitration truth).
- Firmware tree (observe snapshot + v1.1 RC/Pi arbitration).
- New service `orion-body-runtime` (protocol, CLI, Dockerfile, compose **without** host device, `.env_example`).
- Mesh exclude / circe allowlist so athena/circe do not auto-rebuild body-runtime.
- CI: `orion-body-runtime-tests.yml` (pytest + exclude-guard tests).

## Files changed

- `docs/hardware/orion-body-wiring.md`
- `docs/hardware/udev/` (CH340 ModemManager ignore)
- `firmware/orion-body-uno/` (observe + v1.1 + lab probe helper)
- `services/orion-body-runtime/` (app, tests, compose, Dockerfile, `.env_example`, README)
- `.github/workflows/orion-body-runtime-tests.yml`
- `mesh-utilities/common/exclude_services.txt`
- `tests/scripts/test_rebuild_affected_services.py` (athena/circe never rebuild body-runtime)
- `docs/pr-reports/2026-12-05-orion-body-wiring-phase0.md`
- Ambient CI: `orion/sentience_striving_program/instruments.yaml` last_reviewed refresh (static gates)

## Schema / bus / API changes

- Added: none (no bus publish yet; `ORION_BUS_URL` placeholder empty)
- Removed: none
- Renamed: none
- Behavior changed: none on Athena services
- Compatibility notes: Hermes host CLI only until `host_reach` decides `/dev/ttyUSB0`

## Env/config changes

- Added keys (`services/orion-body-runtime/.env_example`): `ORION_BODY_SERIAL_PORT`, `ORION_BODY_SERIAL_BAUD`, `ORION_BUS_URL` (empty; never-sync style for bus URL)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes (check ok on push)
- skipped keys requiring operator action: `ORION_BUS_URL` (set by hand on Hermes when bus publish ships)

## Tests run

```text
pytest services/orion-body-runtime/tests -q
pytest tests/scripts/test_rebuild_affected_services.py::test_athena_pull_never_rebuilds_body_runtime \
       tests/scripts/test_rebuild_affected_services.py::test_circe_pull_never_rebuilds_body_runtime -q
scripts/check_sentience_instruments.py --static-only  (after last_reviewed refresh)
Live Hermes (session): CH340+C920; serial telemetry; RC-unplug PASS on observe-era firmware;
  v1.1 flash; attended nudge mode=pi (motor noise). Mid-TTL Pi-kill / TX-off on v1.1: NOT RUN.
```

## Evals run

```text
None (no body-runtime eval harness yet).
```

## Docker/build/smoke checks

```text
compose config present; no devices: (host_reach gate). Default command is idle, not listen.
docker compose up with serial on Hermes: not run this session (host CLI is the live path).
```

## Review findings fixed

- Finding: PR report described docs-only while head shipped runtime/firmware/CI
  - Fix: this report rewritten to match head
  - Evidence: file list above
- Finding: wiring doc said no Pi RX while §8 claimed v1.1 mode=pi
  - Fix: doc states v1.1 arbitration + Phase-gate honesty
  - Evidence: `docs/hardware/orion-body-wiring.md`
- Finding: athena/circe exclude tests existed but no workflow ran them
  - Fix: body-runtime CI workflow runs both tests
  - Evidence: `.github/workflows/orion-body-runtime-tests.yml`
- Finding: out-of-range motor values silently clamped; MIN_TTL below loop period
  - Fix: protocol rejects out-of-range; MIN_TTL_MS=100; firmware returns `err m range`
  - Evidence: `serial_protocol.py`, `orion_body_uno_rc_pi_v1.ino`, unit tests

## Restart required

```text
No Athena/Circe restart. Hermes: optional reflash if firmware range/TTL changes land after prior flash.
```

## Risks / concerns

- Severity: high
- Concern: Pi drive path open while E_STOP not_fitted; unattended `m` must not happen.
- Mitigation: wiring doc attended-only rule; issue #4449.
- Severity: medium
- Concern: no bus/`embodied_body_event` — Orion cannot read this as body state yet (UNVERIFIED for Phase 2 build-on).
- Mitigation: Phase 2 remainder called out; empty `ORION_BUS_URL`.
- Severity: medium
- Concern: RC-unplug PASS not re-run on v1.1 with mid-TTL Pi kill.
- Mitigation: open item in wiring doc §8.
- Severity: low
- Concern: Hermes not in `host_reach.yaml`; udev host↔repo drift unchecked.
- Mitigation: needs-Juniper host decision; follow-up check.

## Issues

- Opened earlier: #4448 battery telemetry, #4449 E_STOP.
- Closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4447
