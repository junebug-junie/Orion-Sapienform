# orion-body-uno

Firmware for the ELEGOO Uno R3 car body attached to Hermes over USB serial.

See `docs/hardware/orion-body-wiring.md` for measured rails and host devices.

## Sketches

| File | Role |
|---|---|
| `orion_body_uno_rc_observe.ino` | Historical Phase 0 snapshot (RC only; telemetry out; no Pi RX) |
| `orion_body_uno_rc_pi_v1.ino` | **Live target:** RC priority + Pi `m`/`stop` + TTL watchdog (boot `v1.2`) |

## Serial contract (v1.2)

- Baud: **115200 8N1**
- Boot: `boot orion-body-uno v1.2`
- Telemetry each loop (~21 Hz): `mode=<rc|pi|stop> steer=.. throttle=.. left=.. right=..`
- Commands (newline-terminated):
  - `stop`
  - `m <left> <right> <ttl_ms>` with left/right in `[-120, 120]`, ttl in `[100, 1000]` (default 200)
  - Out of range → `err m range` (no silent clamp)
- Arbitration:
  1. RC sticks outside deadzone → RC wins, Pi command cleared
  2. Else, live Pi TTL → Pi drives (TX off or sticks centered OK)
  3. Else stop

## Host clients

**Canonical (tested):** `services/orion-body-runtime` (`python -m app.cli` on Hermes).

**Lab helper only (untested duplicate):** `host_serial_probe.py` — flash/smoke aid; do not use from acts.

```bash
# Canonical
cd services/orion-body-runtime && PYTHONPATH=. python -m app.cli nudge --left 40 --right 40 --ttl-ms 200
```

## Flash note

Not auto-flashed. Flash with `arduino-cli` / IDE when Juniper directs. After protocol changes (e.g. v1.1 → v1.2), reflash Hermes before relying on `err m range`. **Attended only** until E_STOP (issue #4449). Keep clear of wheels or expect floor motion on `nudge`.
