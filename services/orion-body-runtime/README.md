# orion-body-runtime

Pi-side runtime for Orion's physical ELEGOO body (**Hermes only**).

This first slice is **serial protocol only**: parse Uno telemetry, format `m`/`stop` commands, and unit-test the contract. No bus publish / Cortex authority yet.

**Do not deploy on athena or circe.** Athena post-pull rebuild and bring-up read `mesh-utilities/common/exclude_services.txt` (lists this service). Circe uses `include_services_circe.txt` and does not list it.

Live host today: Hermes (`/dev/ttyUSB0`, firmware `orion-body-uno` — reflash to **v1.2** for `err m range` / min TTL 100). Wiring: `docs/hardware/orion-body-wiring.md`.

Compose mounts `/dev/ttyUSB0` (`devices:`, literal) and runs `app.cli listen --seconds 0` (streams lines until killed). Decided `host_reach` entry: issue #4485 (Juniper 2026-12-06). **Hermes only** — do not `up` on athena/circe. Nothing in compose refuses another hostname yet (follow-up).

Dockerfile stays **idle** so a bare `docker run` without devices is not a fake listener.

**Single owner of the serial port.** `open_port` takes `TIOCEXCL`. `listen`/`nudge` refuse any port other than decided `/dev/ttyUSB0`. Path is pinned three ways (cli `DECIDED_SERIAL_PORT`, compose devices/env, host_reach) — change all three + a new decided entry together. Compose listen is long-lived (`--seconds 0`); after open it prints `body-runtime listen opened …` then streams `mode=` lines.

One operator command while compose is deployed:

```bash
cd services/orion-body-runtime
./attended_nudge.sh --left 40 --right 40 --ttl-ms 200 --i-am-present
```

(That script stops the service, runs nudge, starts it again.)

## Local CLI (on Hermes; container stopped)

```bash
python3 -m app.cli listen --port /dev/ttyUSB0
python3 -m app.cli nudge --port /dev/ttyUSB0 --left 40 --right 40 --ttl-ms 200 --i-am-present
```

`nudge` refuses without `--i-am-present`. Each nudge appends one line to `~/.orion/body_drive_log.jsonl` (or `ORION_BODY_DRIVE_LOG`). That file is host-local until Phase 2 publishes body drive events.

Run from `services/orion-body-runtime/` with `PYTHONPATH=.`.

**Orion perception:** this listener only prints to journald. No bus publish. Body state Orion can read remains **UNVERIFIED** until Phase 2 (`embodied_body_event` or chosen body state). Live proof after deploy is operator-side: Hermes `docker logs` / journald show `mode=` lines — not a Hub check Orion can run from their turn.

## Tests

```bash
pytest services/orion-body-runtime/tests -q
```
