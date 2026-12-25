# orion-body-uno

Firmware for the ELEGOO Uno R3 car body attached to Hermes over USB serial.

See `docs/hardware/orion-body-wiring.md` for measured rails and host devices.

## Sketches

| Path | Role |
|---|---|
| `orion_body_uno_v2/` | **Target:** protocol v2 with session + seq + cmd_id, hardware watchdog, E_STOP sense (compiled off until fitted). Core rules in `orion_body_proto.h`. **v2.1** (2026-12-25) raises the Pi's speed cap from 120 to 255 and full RC stick from 120 to 180. Nothing else changed. |
| `orion_body_uno_rc_pi_v1.ino` | v1.2 (on the car until reflashed). No session or seq. The runtime refuses motion on it. |
| `orion_body_uno_rc_observe.ino` | Historical Phase 0 snapshot (RC only; telemetry out; no Pi RX) |

## Serial contract v2

Baud **115200 8N1**. Lines end with `\n`.

| Direction | Line |
|---|---|
| Uno boot | `boot orion-body-uno v2.1 proto=2 session=<hex8> reset=<por\|ext\|wdt\|bod\|other>` |
| Pi → Uno | `hello` → `hello proto=2 fw=v2.1 session=<hex8> last_seq=<n> fault=<n> estop=<nf\|ok\|latched>` (clears reported fault bits) |
| Pi → Uno | `stop` → `ok stop` |
| Pi → Uno | `m <session_hex8> <seq> <cmd_id> <left> <right> <ttl_ms>` → `ack m <seq> <cmd_id> <l> <r> <ttl>` or `nak m <seq> <cmd_id> <parse\|session\|no_session\|estop\|replay\|range>` |
| Uno telemetry (~14–21 Hz) | `t mode=<stop\|rc\|pi\|estop> steer=.. throttle=.. left=.. right=.. seq=<last> session=<hex8> fault=<n> estop=<nf\|ok\|latched> up=<ms>` |

Rules, in the order the firmware applies them:

1. The `m` session must equal the current boot session. A reboot (every USB port open resets the Uno) or an E_STOP engage makes a new session, so a command formed earlier can never drive.
2. `hello` must come first for that session.
3. E_STOP latched → refused.
4. `seq` must be strictly greater than the last accepted seq in this session (replay and duplicate refused).
5. Speeds in `[-255, 255]` (v2.1; v2.0 was `[-120, 120]`), TTL in `[100, 1000]` ms, else `range` (no silent clamp). The speed is the raw `analogWrite` value. The remote sticks have their own scale: full stick is 180 (`RC_MAX_SPEED`), not 255.
6. Arbitration per loop: E_STOP → drive off (STBY low). After an E_STOP release, nothing drives until the RC sticks return to centre once. RC sticks outside the deadzone always win and clear the Pi command. Otherwise a live Pi TTL drives. Otherwise stop.
7. Hardware watchdog (500 ms). A hung loop resets the Uno into stop with a new session. The boot line reports the reset cause (`reset=wdt` etc.) only if the bootloader passes it on. Newer optiboot leaves it in r2, but optiboot 4.4 (common on clones) clears it, and then every reset reads `reset=other`. Which bootloader this ELEGOO board has is **UNVERIFIED**. Safety does not depend on it: every reset still comes up stopped with a new session.

## Tests

`tests/obp_sim.cpp` compiles `orion_body_uno_v2/orion_body_proto.h` on the host. `services/orion-body-runtime/tests` drives the runtime against it. CI compiles the sketch for the Uno with `arduino-cli`.

## E_STOP (decided Option A, issue #4449; **not fitted**)

The NC mushroom cuts TB6612 `STBY` electrically. Pi + USB serial stay powered, and a twist-release clears it locally. For firmware sense, wire a second NC contact from `A0` to GND, then set `#define ESTOP_SENSE_FITTED 1`. The pin reads HIGH when the button is pressed or the wire breaks, which is fail-safe. Until then telemetry says `estop=nf`, and the bus `e_stop` leaf stays `not_fitted` (the declared Atlas pins it). Soft `stop` / RC / TTL are **not** Phase 0 E_STOP exit.

## The speed cap and the Pi (v2.1)

The Pi learns the cap from the `fw=` word in the hello reply. No new token was added, so an older runtime still parses the line.

- `fw=v2.1` or newer: the runtime allows speeds up to 255.
- `fw=v2.0`: the runtime allows 120, and refuses anything above it at its own gate (`gate:range`). So the new runtime is safe to deploy before the flash. Orion's `low` move (110) works on v2.0. `medium` (150), a roam ceiling above 120 and a jog above 120 are refused until the flash.

The numbers live in `services/orion-body-runtime/app/serial_protocol.py` (`speed_cap_for`).

The RC sticks have their own number, `RC_MAX_SPEED` in `orion_body_proto.h`, separate from the Pi's cap (`MAX_SPEED`). v2.0 gave 120 at full stick, and Juniper reported that full stick "barely moved" the car (2026-12-25). v2.1 gives 180. **180 is UNVERIFIED on the car**: it compiles and the host tests pass, but nobody has flashed it and driven with the remote yet. The deadzone did not change (35 of 255 before scaling, so the smallest stick output is now about 25 instead of about 16).

## Flash

```bash
# On Hermes, after merge, from the primary main checkout:
docker stop orion-orion-body-runtime
~/bin/arduino-cli compile --upload -p /dev/ttyUSB0 --fqbn arduino:avr:uno firmware/orion-body-uno/orion_body_uno_v2
docker start orion-orion-body-runtime
```

The flash is Juniper's to run, or an agent's with her yes for that step: it stops the body runtime for about a minute and resets the Uno. Close any roam window first. After the flash, check the new build is on the car:

```bash
docker exec orion-orion-body-runtime python -m app.cli status | grep -E '"firmware"|"firmware_expected"'
```

Both must read `v2.1`. Before the flash the uno leaf says `firmware v2.0 differs from expected v2.1`. That is the honest state, not a fault.

A flash needs someone at the car (the USB cable and the wheels). Driving after it does not, inside a roam window: see the waiver in `docs/hardware/orion-body-wiring.md` section 5. The E_STOP latch is still not fitted (issue #4449).
