## Summary

- Add Phase 0 measured body wiring inventory at `docs/hardware/orion-body-wiring.md` from live Hermes + ELEGOO Uno work on 2026-12-05.
- Record RC-without-Pi PASS, USB serial observe path, C920 camera path, and TB6612/FlySky pin map from the live sketch.
- Snapshot the live Uno firmware into `firmware/orion-body-uno/` so the repo can see what is on the car (observe/RC only; no Pi command RX yet).
- Mark E_STOP and battery telemetry as `not_fitted` / open Juniper decisions; do not claim full Phase 0 exit.

## Outcome moved

Embodiment Phase 0 no longer treats ELEGOO/Hermes wiring as UNVERIFIED-in-repo: rails, serial device, firmware home, and RC independence are written down with session evidence.

## Current architecture

Physical embodiment architecture v2 (PR #4445) required `docs/hardware/orion-body-wiring.md` and in-repo firmware/runtime homes before Phase 2 safety claims. No hardware doc or `firmware/orion-body-uno/` existed on main.

## Architecture touched

- Docs only for wiring inventory.
- Firmware tree snapshot (documentation of live flash; no flash automation in this PR).
- No runtime services, bus, schema, or Docker changes.

## Files changed

- `docs/hardware/orion-body-wiring.md`: measured Phase 0 inventory and rail diagram.
- `firmware/orion-body-uno/orion_body_uno_rc_observe.ino`: live RC-observe sketch snapshot.
- `firmware/orion-body-uno/README.md`: points at wiring doc and Phase 2 gap.
- `docs/pr-reports/2026-12-05-orion-body-wiring-phase0.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: n/a

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: n/a
- skipped keys requiring operator action: none

## Tests run

```text
Live Hermes: lsusb CH340+C920; open /dev/ttyUSB0 @ 115200; telemetry parse; RC stick non-zero frames; operator RC-with-Pi-unplugged PASS; GStreamer JPEG from /dev/video0.
No new unit tests (docs + firmware snapshot only).
```

## Evals run

```text
None (docs/firmware snapshot; no eval harness for hardware inventory).
```

## Docker/build/smoke checks

```text
No Docker changes.
```

## Review findings fixed

- Finding: n/a pre-push
  - Fix: n/a
  - Evidence: n/a

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: Phase 0 exit is still incomplete without physical E_STOP and battery telemetry fit-or-allowance.
- Mitigation: wiring doc marks those open; follow-up issues for Juniper decisions.
- Severity: low
- Concern: firmware snapshot may drift from what is flashed if the Uno is reprogrammed outside the repo.
- Mitigation: README states snapshot date/source; Phase 2 must treat in-repo firmware as the flash source of truth.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4447
