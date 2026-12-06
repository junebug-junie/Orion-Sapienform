# orion-body-runtime

Pi-side runtime for Orion's physical ELEGOO body (**Hermes only**).

This first slice is **serial protocol only**: parse Uno telemetry, format `m`/`stop` commands, and unit-test the contract. No bus publish / Cortex authority yet.

**Do not deploy on athena or circe.** Athena post-pull rebuild and bring-up read `mesh-utilities/common/exclude_services.txt` (lists this service). Circe uses `include_services_circe.txt` and does not list it.

Live host today: Hermes (`/dev/ttyUSB0`, firmware `orion-body-uno` — reflash to **v1.2** for `err m range` / min TTL 100). Wiring: `docs/hardware/orion-body-wiring.md`.

Compose mounts `/dev/ttyUSB0` (`devices:`) and runs `app.cli listen --seconds 3600`. Decided `host_reach` entry: issue #4485 (Juniper 2026-12-06). **Hermes only** — do not `up` on athena/circe.

Dockerfile stays **idle** so a bare `docker run` without devices is not a fake listener.

## Local CLI (on Hermes)

```bash
python3 -m app.cli listen --port /dev/ttyUSB0
python3 -m app.cli nudge --port /dev/ttyUSB0 --left 40 --right 40 --ttl-ms 200 --i-am-present
```

`nudge` refuses without `--i-am-present`. Each nudge appends one line to `~/.orion/body_drive_log.jsonl` (or `ORION_BODY_DRIVE_LOG`). That file is host-local until Phase 2 publishes body drive events.

Run from `services/orion-body-runtime/` with `PYTHONPATH=.`. Host CLI remains valid for attended `nudge`; container path is the long-lived `listen`.

## Tests

```bash
pytest services/orion-body-runtime/tests -q
```
