# orion-body-uno

Firmware for the ELEGOO Uno R3 car body attached to Hermes over USB serial.

See `docs/hardware/orion-body-wiring.md` for measured rails and host devices.

## Sketches

| Path | Role |
|---|---|
| `orion_body_uno_v2/` | **Target (Phase 2):** protocol v2 with session + seq + cmd_id, hardware watchdog, E_STOP sense (compiled off until fitted). Core rules in `orion_body_proto.h`. |
| `orion_body_uno_rc_pi_v1.ino` | v1.2 (on the car until reflashed). No session or seq. The runtime refuses motion on it. |
| `orion_body_uno_rc_observe.ino` | Historical Phase 0 snapshot (RC only; telemetry out; no Pi RX) |

## Serial contract v2

Baud **115200 8N1**. Lines end with `\n`.

| Direction | Line |
|---|---|
| Uno boot | `boot orion-body-uno v2.0 proto=2 session=<hex8> reset=<por\|ext\|wdt\|bod\|other>` |
| Pi → Uno | `hello` → `hello proto=2 fw=v2.0 session=<hex8> last_seq=<n> fault=<n> estop=<nf\|ok\|latched>` (clears reported fault bits) |
| Pi → Uno | `stop` → `ok stop` |
| Pi → Uno | `m <session_hex8> <seq> <cmd_id> <left> <right> <ttl_ms>` → `ack m <seq> <cmd_id> <l> <r> <ttl>` or `nak m <seq> <cmd_id> <parse\|session\|no_session\|estop\|replay\|range>` |
| Uno telemetry (~14–21 Hz) | `t mode=<stop\|rc\|pi\|estop> steer=.. throttle=.. left=.. right=.. seq=<last> session=<hex8> fault=<n> estop=<nf\|ok\|latched> up=<ms>` |

Rules, in the order the firmware applies them:

1. The `m` session must equal the current boot session. A reboot (every USB port open resets the Uno) or an E_STOP engage makes a new session, so a command formed earlier can never drive.
2. `hello` must come first for that session.
3. E_STOP latched → refused.
4. `seq` must be strictly greater than the last accepted seq in this session (replay and duplicate refused).
5. Speeds in `[-120, 120]`, TTL in `[100, 1000]` ms, else `range` (no silent clamp).
6. Arbitration per loop: E_STOP → drive off (STBY low). After an E_STOP release, nothing drives until the RC sticks return to centre once. RC sticks outside the deadzone always win and clear the Pi command. Otherwise a live Pi TTL drives. Otherwise stop.
7. Hardware watchdog (500 ms). A hung loop resets the Uno into stop with a new session. The boot line reports the reset cause (`reset=wdt` etc.) only if the bootloader passes it on. Newer optiboot leaves it in r2, but optiboot 4.4 (common on clones) clears it, and then every reset reads `reset=other`. Which bootloader this ELEGOO board has is **UNVERIFIED**. Safety does not depend on it: every reset still comes up stopped with a new session.

## Tests

`tests/obp_sim.cpp` compiles `orion_body_uno_v2/orion_body_proto.h` on the host. `services/orion-body-runtime/tests` drives the runtime against it. CI compiles the sketch for the Uno with `arduino-cli`.

## E_STOP (decided Option A, issue #4449; **not fitted**)

The NC mushroom cuts TB6612 `STBY` electrically. Pi + USB serial stay powered, and a twist-release clears it locally. For firmware sense, wire a second NC contact from `A0` to GND, then set `#define ESTOP_SENSE_FITTED 1`. The pin reads HIGH when the button is pressed or the wire breaks, which is fail-safe. Until then telemetry says `estop=nf`, and the bus `e_stop` leaf stays `not_fitted` (the declared Atlas pins it). Soft `stop` / RC / TTL are **not** Phase 0 E_STOP exit.

## Flash

```bash
# On Hermes, after merge, from the primary main checkout:
docker stop orion-orion-body-runtime
~/bin/arduino-cli compile --upload -p /dev/ttyUSB0 --fqbn arduino:avr:uno firmware/orion-body-uno/orion_body_uno_v2
docker start orion-orion-body-runtime
```

**Attended only** until the E_STOP latch is fitted and live-proven (issue #4449).
