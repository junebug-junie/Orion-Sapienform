# orion-body-uno

Firmware for the ELEGOO Uno R3 car body attached to Hermes over USB serial.

See `docs/hardware/orion-body-wiring.md` for measured rails and host devices.

## Sketches

| File | Role |
|---|---|
| `orion_body_uno_rc_observe.ino` | Phase 0 snapshot of what was live on 2026-12-05 (RC only; telemetry out; no Pi RX) |
| `orion_body_uno_rc_pi_v1.ino` | Next flash candidate: RC priority + Pi `m`/`stop` commands + watchdog TTL |

## Serial contract (v1)

- Baud: **115200 8N1**
- Boot: `boot orion-body-uno v1`
- Telemetry each ~20 ms: `mode=<rc|pi|stop> steer=.. throttle=.. left=.. right=..`
- Commands (newline-terminated):
  - `stop`
  - `m <left> <right> <ttl_ms>` with left/right in `[-120, 120]`, ttl clamped to `[20, 1000]` (default 200)
- Arbitration:
  1. RC signal lost → stop (Pi cannot drive)
  2. RC sticks outside deadzone → RC wins, Pi command cleared
  3. RC centered + live Pi TTL → Pi drives
  4. Else stop

## Host helper

On Hermes (after v1 is flashed):

```bash
python3 firmware/orion-body-uno/host_serial_probe.py listen
python3 firmware/orion-body-uno/host_serial_probe.py nudge --left 40 --right 40 --ttl 200
```

## Flash note

v1 is **not** auto-flashed. Flash from Arduino IDE / `arduino-cli` when Juniper is ready, then re-run the host probe. Keep wheels clear or expect floor motion on `nudge`.
