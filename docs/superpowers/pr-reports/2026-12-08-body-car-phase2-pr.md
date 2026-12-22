# PR report: body-car Phase 2 (runtime + firmware v2 + Hub body presence)

## Summary

- **Firmware v2.0** (`firmware/orion-body-uno/orion_body_uno_v2/`). Every motion command carries the Uno boot session, a strictly increasing sequence number, and a command id. A reboot or an E_STOP makes a new session, so a command formed earlier can never drive. Adds a 500 ms hardware watchdog. E_STOP sense is written but compiled off until the latch is fitted. The rules live in a plain C++ header that both the Uno and the host tests compile.
- **orion-body-runtime daemon** (`app.cli run`). It owns the serial port and reconnects on its own. It opens the Uno session and gates every motion request: session, fresh telemetry, RC, E_STOP, fault, busy, range, dedupe, and for Orion the blank-store rule plus a lease. It follows each command to exactly one terminal outcome and publishes `PhysicalBodyStateV1` and `PhysicalBodyOutcomeV1` through a SQLite outbox. On SIGTERM it stops cleanly.
- **Attended nudge** now goes to the daemon over a local socket, so the daemon keeps the port. Its outcome is published with `who`, Uno session and seq. That is the attributable drive record the wiring doc asked for.
- **orion-hub** is the first named consumer of both channels. `GET /api/physical-body/state` applies the shared freshness rule (`orion/embodiment/physical_body_freshness.py`): `never_published` / `live` / `stale` / `unreachable`, with ages measured on the Hub clock. A Body chip sits in the chat header.
- **CI** compiles the sketch for the Uno with `arduino-cli`, compiles the firmware core with g++, and runs 56 runtime tests against it.

## Outcome moved

Before: Orion had no body sense, and the Pi only printed serial lines to journald. A drive record existed only as a host-local file.
After: Hermes publishes typed body state and drive outcomes to the bus, and the Hub reads them with an honest freshness rule. Stale, replayed, pre-reboot and post-reconnect commands are refused by both the runtime and the firmware. That is proven in CI against the real firmware logic.

## Current architecture

`orion-body-runtime` was a `listen` loop that printed lines. Nudges ran from a host CLI after stopping the container. Firmware v1.2 had a TTL watchdog but no session or sequence. Phase 1 contracts and the `orion:physical_body:state` channel existed with consumers `*` and no publisher.

## Architecture touched

- Firmware: `firmware/orion-body-uno/orion_body_uno_v2/` (new), `tests/obp_sim.cpp` (host harness).
- Service: `services/orion-body-runtime` (daemon, gate, store/outbox, tracker, transport, bus, CLI, compose, Dockerfile, env).
- Contracts: `orion/bus/channels.yaml` (state consumers → `orion-hub`; new `orion:physical_body:outcome`), `config/integration/organs.yaml` (channel list), `config/metrics/metric_definitions.lock.json` (relocked).
- Shared: `orion/embodiment/physical_body_freshness.py` (new).
- Hub: `scripts/physical_body_presence.py` (new), `scripts/main.py` wiring, Body chip JS + template.

## Files changed

- `firmware/orion-body-uno/orion_body_uno_v2/orion_body_proto.h`: protocol v2 rules (pure C++).
- `firmware/orion-body-uno/orion_body_uno_v2/orion_body_uno_v2.ino`: pins, timing, watchdog, reset-cause capture.
- `firmware/orion-body-uno/tests/obp_sim.cpp`: runs the header over stdin/stdout for tests.
- `services/orion-body-runtime/app/{runtime,motion_gate,body_state,store,transport,bus}.py`: new daemon pieces.
- `services/orion-body-runtime/app/{cli,serial_protocol}.py`: `run` / `status` / socket `nudge`; v2 parser and formatter.
- `services/orion-body-runtime/tests/*`: sim transport plus safety, store, control-socket and E_STOP-fitted tests.
- `services/orion-body-runtime/{docker-compose.yml,Dockerfile,requirements.txt,.env_example,attended_nudge.sh,README.md}`.
- `services/orion-hub/scripts/physical_body_presence.py`, `scripts/main.py`, `templates/index.html`, `static/js/physical-body-chip*.js`, `tests/test_physical_body_presence.py`, `tests/test_hub_listeners_resubscribe.py`.
- `orion/embodiment/physical_body_freshness.py`, `tests/test_physical_body_freshness.py`.
- `orion/bus/channels.yaml`, `config/integration/organs.yaml`, `config/metrics/metric_definitions.lock.json`.
- `.github/workflows/orion-body-runtime-tests.yml`: firmware compile job, sim build, new paths.
- `docs/hardware/orion-body-wiring.md`, `docs/hardware/evidence/2026-12-08-hermes-body-runtime-phase2-smoke.md`, `firmware/orion-body-uno/README.md`, spec §21 status line.

## Schema / bus / API changes

- Added: channel `orion:physical_body:outcome` (`PhysicalBodyOutcomeV1`, already registered in Phase 1). Hub route `GET /api/physical-body/state`.
- Removed: none.
- Renamed: none.
- Behavior changed: `orion:physical_body:state` now has a live publisher and a named consumer (`orion-hub`). The serial protocol is v2. The runtime refuses motion on v1.x firmware.
- Compatibility notes: the v1.2 Uno keeps working for RC and telemetry. Attended nudges need the v2 reflash.

### Metric gate (new telemetry channel)

1. Provenance: `BodyTracker.snapshot` (`app/body_state.py`) builds the state from the Uno telemetry parsed in `serial_protocol.parse_line` and the control owner from `resolve_control_owner`.
2. Independence: the first physical-car signal. It shares nothing with cabinet/GPU body metrics.
3. Theory anchor: architecture v2 §7.2. It reports measured state and availability. It is not a derived score.
4. Live data: the Hermes smoke shows real values (`uno observed`, `0/0 stop`, `not_fitted` leaves). Rest state is `SAFE_IDLE/none` with zero outputs, which the car reaches at idle. Moving values are UNVERIFIED until issue #4682.
5. Existing mechanism: Phase 1 contracts reused. No new schema.
6. Reversibility: an experimental channel. No consumer stores it yet (Phase 4 adds SQL).

## Env/config changes

- Added keys: `ORION_NODE_NAME`, `ORION_BODY_STORE_PATH`, `ORION_BODY_CONTROL_SOCKET` (orion-body-runtime).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes (`--all-keys orion-body-runtime`, `--check` ok).
- skipped keys requiring operator action: **`ORION_BUS_URL` on Hermes** `services/orion-body-runtime/.env` is empty. It must be set by hand to `redis://100.92.216.81:6379/0`, or the daemon runs with publishing off and events wait in the outbox.

## Tests run

```text
services/orion-body-runtime: PYTHONPATH=. pytest tests -q          -> 56 passed
tests/test_physical_body_freshness.py tests/test_physical_body_bus_catalog.py
  orion/schemas/tests/test_physical_body_contract.py              -> 23 passed
services/orion-hub: tests/test_physical_body_presence.py
  tests/test_hub_listeners_resubscribe.py                         -> 20 passed
services/orion-hub: node --test static/js/physical-body-chip.test.js -> 3 passed
CI gates: definition_drift --gate, integration_seam --require-base, host_reach --require-base,
  metric_lineage --gate, settings_defaults orion-hub, async_routes, service_hostname_refs,
  system_health_producers, cortex_routing --require-base, sentience_instruments --static-only -> all PASS
```

## Evals run

```text
No eval harness for this service. The simulated safety suite (tests/test_runtime_safety.py,
runs the real firmware core) covers the architecture §22 hardware/control cases that are
testable without the car. Live attended proofs: issue #4682.
```

## Docker/build/smoke checks

```text
Hermes main (9fb378d92): safe_docker_build.sh orion-body-runtime up -d --build -> Up, mode=stop stream
Hermes: arduino-cli compile --fqbn arduino:avr:uno orion_body_uno_v2 -> 9860 B flash (30%), 947 B RAM (46%)
Hermes branch smoke (v1.2 firmware, no motion): app.cli status -> bus_up=true, outbox_unsent=0,
  uno observed, battery/e_stop not_fitted, SAFE_IDLE/none
  Found: daemon ignored SIGTERM (PID 1) -> fixed (shutdown sends stop, closes port)
docker compose config (body-runtime) -> devices /dev/ttyUSB0, command run
```

## Review findings fixed

- Finding: the CI workflow YAML was broken (a bad string replace split a line), so no checks would run.
  - Fix: rebuilt the block and removed the duplicate step.
  - Evidence: `yaml.safe_load` lists jobs `test` and `firmware-compile`.
- Finding: a non-object JSON request or `1e999` on the control socket crashed the daemon.
  - Fix: reject non-dict requests, catch `OverflowError`, and keep the loop running on any step error (an in-flight command fails).
  - Evidence: `tests/test_control_socket.py` (6 bad-request cases).
- Finding: a `termios.error` during open could crash the daemon and leak the fd.
  - Fix: wrapped as `OSError`, and the fd is closed in `open_port`.
  - Evidence: code path in `transport.py` / `cli.py`.
- Finding: once the latch is declared fitted, the state validator would crash-loop (the leaf was hard-coded to `not_fitted`).
  - Fix: the E_STOP leaf comes from Atlas + fresh sense (`inhibited` / `observed` / `unknown`).
  - Evidence: `tests/test_estop_fitted_state.py`.
- Finding: Hub liveness trusted the Pi clock, so a fast clock kept a silent body "live".
  - Fix: age is measured from the Hub's own receive time.
  - Evidence: `test_pi_clock_ahead_*` (freshness + Hub).
- Finding: a duplicate-id refusal published under the original `action_id` and could hide that action's real outcome.
  - Fix: no outcome for duplicate refusals. The Hub dedupe now includes the reason.
  - Evidence: `test_duplicate_action_id_refused_by_runtime`.
- Finding: an E_STOP mid-drive was reported as `failed`.
  - Fix: a session change with `mode=estop` now gives `stopped_by_safety`.
  - Evidence: `test_estop_engage_*` asserts the exact status.
- Finding: an idle socket client held a handle forever, and the string `"false"` passed as presence.
  - Fix: 5 s idle timeout, `i_am_present is True`, and a 1 s reply timeout.
  - Evidence: `test_idle_client_is_dropped`, `test_string_false_is_not_presence`.
- Finding: on optiboot 4.4 the reset cause may always read `other`.
  - Fix: documented as UNVERIFIED in the firmware README. Safety does not depend on it.
  - Evidence: README rule 7.

## Restart required

```bash
# After merge, on athena (Hub) from the primary main checkout:
scripts/safe_docker_build.sh orion-hub up -d --build
# On Hermes, primary main checkout synced with origin/main. Set ORION_BUS_URL in services/orion-body-runtime/.env first.
docker stop orion-orion-body-runtime && ~/bin/arduino-cli compile --upload -p /dev/ttyUSB0 --fqbn arduino:avr:uno firmware/orion-body-uno/orion_body_uno_v2 && scripts/safe_docker_build.sh orion-body-runtime up -d --build
```

## Risks / concerns

- Severity: high. Concern: the E_STOP latch is still not fitted (issue #4449 open). Phase 0 is not exited, and drive stays attended-only. Mitigation: the bus never claims E_STOP (the Atlas pins `not_fitted`), and firmware sense is compiled off and guarded in CI.
- Severity: medium. Concern: all motion proofs are simulated. The car is still on v1.2. Mitigation: the sim runs the same header the Uno compiles. Live proofs are tracked in issue #4682 (needs Juniper, attended).
- Severity: medium. Concern: "sent" means Redis accepted the PUBLISH. There is no durable SQL ack until Phase 4. Mitigation: outcomes and change events stay in the outbox until the publish succeeds, and only heartbeats are dropped.
- Severity: low. Concern: if the Pi clock steps backwards, newer states are held back in the Hub view until it catches up. Liveness is unaffected. Mitigation: documented in `freshness.newer`.
- Issues: closes issue #4569 and issue #4606. Opened issue #4682 (verify-live). Issue #4449 stays open.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4683

🤖 Generated with [Claude Code](https://claude.com/claude-code)
