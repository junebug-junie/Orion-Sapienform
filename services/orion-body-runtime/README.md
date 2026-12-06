# orion-body-runtime

Pi-side runtime for Orion's physical ELEGOO body (**Hermes only**).

This first slice is **serial protocol only**: parse Uno telemetry, format `m`/`stop` commands, and unit-test the contract. No bus publish / Cortex authority yet.

**Do not deploy on athena or circe.** Athena post-pull rebuild and bring-up read `mesh-utilities/common/exclude_services.txt` (lists this service). Circe uses `include_services_circe.txt` and does not list it.

Live host today: Hermes (`/dev/ttyUSB0`, firmware `orion-body-uno` — reflash to **v1.2** for `err m range` / min TTL 100). Wiring: `docs/hardware/orion-body-wiring.md`.

Compose defaults to an **idle** command with no `devices:` until a decided `host_reach` entry exists. Live serial path is the host CLI.

## Local CLI (on Hermes)

```bash
python3 -m app.cli listen --port /dev/ttyUSB0
python3 -m app.cli nudge --port /dev/ttyUSB0 --left 40 --right 40 --ttl-ms 200 --i-am-present
```

`nudge` refuses without `--i-am-present`. Each nudge appends one line to `~/.orion/body_drive_log.jsonl` (or `ORION_BODY_DRIVE_LOG`). That file is host-local until Phase 2 publishes body drive events.

Run from `services/orion-body-runtime/` with `PYTHONPATH=.`.

Dockerfile and compose default to **idle** (no serial listen) until a decided `host_reach` entry mounts `/dev/ttyUSB0`.

## Tests

```bash
pytest services/orion-body-runtime/tests -q
```
