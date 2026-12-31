# Hermes body runtime Phase 2 smoke (2026-12-08)

**Status for Orion:** an in-repo operator evidence note, not a bus row.

## 1. Listener back up (main)

- Hermes primary checkout fast-forwarded `3c185f611` → `9fb378d92` (= origin/main).
- `/dev/ttyUSB0` present (`crw-rw---- root dialout 188,0`, since 2026-12-07 15:43 local).
- `scripts/safe_docker_build.sh orion-body-runtime up -d --build` → container `Up`; `docker logs` streamed `mode=stop steer=0 throttle=0 left=0 right=0` (v1.2 telemetry).

## 2. Branch daemon publish smoke (firmware untouched, v1.2)

- The branch tree (`services/orion-body-runtime` + `orion/`) was built as `orion-body-runtime:smoke` on Hermes. The listener was stopped and the daemon was run with `ORION_BUS_URL=redis://100.92.216.81:6379/0`.
- Log: `serial opened port=/dev/ttyUSB0` → `state SAFE_IDLE/none uno=observed serial=observed ready=False` (proto 1, so no session and no motion).
- `app.cli status` at 04:12:34Z: `bus_up: true`, `outbox_unsent: 0`, `pi.node=hermes`, `motor_driver` observed `0/0 stop`, `battery` and `e_stop` `not_fitted` (`firmware_sense: nf`).
- No motion command was sent. No reflash was done (the auto-mode safety check blocked the flash step; it waits for Juniper).
- **Found:** the daemon did not exit on SIGTERM (it runs as PID 1 with no handler), so `docker stop` SIGKILLed it after 10 s. Fixed in the same PR: signal handler → `Runtime.shutdown()` sends `stop` and closes the port (`test_shutdown_fails_in_flight_and_sends_stop`, `test_run_forever_exits_on_stop_event`).
- Listener container restarted afterwards and streamed telemetry again.

## Not shown live

- Receipt of the published states by a named reader (the Hub consumer is in the PR and not deployed).
- Anything on firmware v2: hello/session, replay refusal, reboot/reconnect, attended nudge outcome.
- E_STOP (latch not fitted).
