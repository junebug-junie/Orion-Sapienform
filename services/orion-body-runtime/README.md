# orion-body-runtime

Pi-side runtime for Orion's physical ELEGOO body (**Hermes only**).

This first slice parses Uno telemetry, formats attended `m`/`stop` commands, and publishes an honest `PhysicalBodyStateV1` (mirror file + Redis when `ORION_BUS_URL` is set). It does **not** let Orion drive. Attended `nudge` still needs `--i-am-present`. The E_STOP latch is **not fitted** (issue #4449). Battery sense is **not fitted**. `exploration_without_telemetry` stays false.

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

`nudge` refuses without `--i-am-present`. Each nudge appends one line to `~/.orion/body_drive_log.jsonl` (or `ORION_BODY_DRIVE_LOG`). That drive log stays on the host. The state mirror is the body snapshot Orion's runtime can re-read.

Run from `services/orion-body-runtime/` with `PYTHONPATH=.`.

**Orion perception:** listen writes `ORION_BODY_STATE_MIRROR` (compose: `/var/lib/orion-body-runtime/state.json`) and, when `ORION_BUS_URL` is set and `ORION_BODY_PUBLISH` is not `0`, PUBLISHes `orion:physical_body:state`. A down bus keeps the row in the local outbox and does not stop listen. Battery and E_STOP leaves stay `not_fitted`. A quiet serial port becomes `stale`, then `unreachable`. Silence is not calm.

Orion motor commands are refused until the latch is fitted. A repeated command id, an expired command, a dead serial link, RC on the wire, or a down bus cannot produce an `m` line. Local `stop` still can. Live bus delivery from Hermes is **UNVERIFIED** until the CH340 is plugged in and this container is healthy. Hub does not subscribe yet (issue #4569).

The wire format is still firmware v1.2 (`mode=` / `m` / `stop`). Command identity and replay memory live on the Pi. Do not treat an unflashed protocol change as live.

## Tests

```bash
pytest services/orion-body-runtime/tests -q
PYTHONPATH=services/orion-body-runtime:. python services/orion-body-runtime/evals/replay_safety_eval.py
```
