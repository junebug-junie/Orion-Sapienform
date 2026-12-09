# orion-body-runtime

Pi-side runtime for Orion's physical ELEGOO body. **Hermes only.** It is the single owner of the Uno serial port and the single place that may send a motion command.

Design: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` §4.2–4.3, §5, §7.2, §21 Phase 2. Wiring: `docs/hardware/orion-body-wiring.md`.

**Do not deploy on athena or circe.** Athena post-pull rebuild and bring-up read `mesh-utilities/common/exclude_services.txt` (lists this service). Circe uses `include_services_circe.txt` and does not list it.

## What it does

Compose runs `python -m app.cli run`, a daemon that:

1. Opens `/dev/ttyUSB0` exclusively (`TIOCEXCL`). If the Uno is unplugged it reports the serial leaf `unreachable` (or `unknown` if never opened) and retries every 2 s. It does not crash-loop.
2. Opens a firmware session. The Uno resets when the port opens and prints `boot … proto=2 session=<hex>`. The daemon sends `hello`, and motion is refused until the reply arrives. An Uno still on v1.x firmware (proto 1) is reported honestly, and all motion is refused (`firmware_proto_1_reflash_required`).
3. Publishes `PhysicalBodyStateV1` on `orion:physical_body:state` on every change of mode, owner, fault, session or leaf availability. Otherwise it sends a heartbeat: every 1 s when not `SAFE_IDLE`, every 5 s when idle. Battery and E_STOP leaves are `not_fitted` (issues #4448 and #4449).
4. Gates every motion request (`app/motion_gate.py`). A request needs all of these: an open session, Uno telemetry younger than 0.5 s, no RC, no E_STOP, no fault, no command in flight, an in-range speed and TTL, and an `action_id` it has never seen. Orion-sourced motion also needs a dedupe store that is not blank (a blank store and no network means refuse) and a Cortex lease. No Cortex lease exists before Phase 6, so Orion motion is always refused today (`no_orion_lease`).
5. Follows each command to one terminal outcome on `orion:physical_body:outcome`. Possible outcomes are `accepted` → `applied` (Uno telemetry shows the command running) → `completed`, or `rejected` / `timeout` / `interrupted_manual_takeover` / `stopped_by_safety` / `failed`. It then sends `stop` and records the `action_id` for 24 h.
6. Writes every event to a SQLite outbox (`/data/body.sqlite`, named volume) before the bus. If Redis or the network is down, events wait and replay in order later. Old heartbeats (>10 s) are dropped instead of replayed. Change events and outcomes are never dropped.
7. Waits for a durable ack (Phase 4). orion-sql-writer stores each outcome in `embodied_action` and each change state in `embodied_body_event`, then publishes `PhysicalBodyStoredV1` on `orion:physical_body:stored` (also when the row already existed). A background thread listens for it; the control loop never waits on it. An outcome or change row is done only when its ack arrives. Until then it is republished after 60 s, then 120 s, doubling up to 1 h, and it is never pruned by age. When the bus comes back after a gap, every unacked row is republished once at once. Done rows are pruned 24 h after their ack. Heartbeats and changes without a `change_kind` are done when PUBLISH returns. Change kinds: `link_lost`, `link_restored`, `session_opened`, `control_changed`, `fault` (the first in `CHANGE_KIND_PRIORITY` is primary, the rest go in `change_detail.also`). `ORION_BODY_REQUIRE_DURABLE_ACK=0` turns the wait off (Phase 2 publish-only marking). `app.cli status` shows `durable_lag_s` (age of the oldest unacked row) and `outbox_unacked`; the `pi` leaf carries `durable_lag_s` too. With an empty bus URL the lag grows, so "unconfigured" is visible (issue #4695).
8. On `docker stop` (SIGTERM) it fails any in-flight command, sends `stop`, and closes the port.

Nothing retries motion. A lost link fails the in-flight command. The firmware session check also refuses any command formed before a reboot or E_STOP.


## Camera and mic (Phase 3)

Spec: `docs/superpowers/specs/2026-12-08-body-car-phase3-perception-spec.md` §3.1, §3.3, D1.

- **Camera leaf.** A background thread polls `orion-body-retina`'s `GET /health` every 2 s (`app/retina_link.py`). The control loop only reads the cached answer, so a hung Retina cannot stall it. `app/senses.py camera_leaf` turns the newest ring frame age, as Retina reported it at poll time, into `observed` (< 2 s), `stale` (2-30 s) or `unreachable` (30 s, or Retina does not answer). The poll's own age is judged apart: an answer more than 5 s old reads `unreachable` (issue #4790: adding the 2 s poll age to the frame age made a live ring flip to `stale`). A camera flip republishes the state at once (it is in the state signature) but never writes a change row. `ORION_BODY_CAMERA_ENABLED=0` gives `expected_offline` and Retina is never called.
- **Mic leaf.** `senses.audio_leaf` reads `/proc/asound` every 5 s (never `arecord`). Docker masks the container's own `/proc/asound`, so compose binds the host's copy read-only at `/host/proc/asound`.
- **Motion witness.** After a drive reaches its terminal outcome, a worker thread calls `POST /witness {action_id, applied_at, ended_at}` (timeout 2 s) and attaches `witness_reason`, `motion_observed` and the `witness` dict to that outcome. The terminal outcome is enqueued in the thread's `finally`, so it is always emitted. The call is local HTTP: never a bus message and never an outbox row.
  - `gate_refused`: the gate or the Uno refused the command; no call.
  - `policy_off`: camera off by policy; no call.
  - `device_down`: Retina did not answer, the ring is empty or stale, or the thread crashed.
  - `late_pair` / `uncalibrated` / `witnessed`: what Retina answered. `motion_observed` is set only with `witnessed`; every other reason keeps it null, never false.
  - `applied_at` is the time telemetry first showed the command applied. Without it (a `timeout`), the send time is used; `witness.anchor` says which.
- **Network.** Both containers join the `orion-body-net` bridge network, created by this compose file. Deploy this service first; then `orion-body-retina` can join. No port is published.
- Until `ORION_BODY_WITNESS_MIN_STRENGTH` is set from the labeled attended pairs (issue #4744), every witnessed drive reads `uncalibrated` with `motion_observed` null.

## Firmware

`firmware/orion-body-uno/orion_body_uno_v2/` (protocol v2). Reflash after merging: the daemon refuses motion on v1.x.

## Attended nudge (operator present, wheels clear)

```bash
cd services/orion-body-runtime
./attended_nudge.sh --left 40 --right 40 --ttl-ms 200 --i-am-present
```

This runs `docker exec … app.cli nudge`. It talks to the daemon over `/run/orion-body/control.sock`, so the daemon keeps the port. The nudge prints the terminal outcome as JSON and appends one line to `/data/body_drive_log.jsonl`. On the bus the drive shows as `HUB_MANUAL` / `hub_lease` with lease id `attended:<who>:<correlation_id>`. That is the human manual lease until the Hub lease ships. Attended only until the E_STOP latch is fitted (issue #4449).

Status of the running daemon: `docker exec orion-orion-body-runtime python -m app.cli status`.

## Readers

orion-hub subscribes to both channels and serves `GET /api/physical-body/state`. That route applies the freshness rule in `orion/embodiment/physical_body_freshness.py`: `never_published` / `live` (≤12 s) / `stale` (≤60 s) / `unreachable`. Old values are kept and never zeroed.

## Tests

```bash
cd services/orion-body-runtime && PYTHONPATH=. pytest tests -q
```

`tests/test_runtime_safety.py` compiles `firmware/orion-body-uno/tests/obp_sim.cpp` with g++. That file includes the same `orion_body_proto.h` the Uno runs. The runtime is then driven against the real firmware rules: no motion before hello, replay refused, reboot kills old commands, reconnect never resends, RC takeover, TTL expiry, E_STOP rotation and RC re-arm, and a bus outage does not block a local stop. CI also compiles the sketch with `arduino-cli` for `arduino:avr:uno`.
