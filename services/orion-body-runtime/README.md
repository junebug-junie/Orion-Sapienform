# orion-body-runtime

Pi-side runtime for Orion's physical ELEGOO body (Hermes).

This first slice is **serial protocol only**: parse Uno telemetry, format `m`/`stop` commands, and unit-test the contract. No bus publish, no Cortex authority, no Docker deploy yet.

Live host today: Hermes (`/dev/ttyUSB0`, firmware `orion-body-uno` v1.1). Wiring: `docs/hardware/orion-body-wiring.md`.

## Local CLI (on Hermes)

```bash
python3 -m app.cli listen --port /dev/ttyUSB0
python3 -m app.cli nudge --port /dev/ttyUSB0 --left 40 --right 40 --ttl-ms 200
```

Run from `services/orion-body-runtime/` with `PYTHONPATH=.`.

## Tests

```bash
pytest services/orion-body-runtime/tests -q
```
