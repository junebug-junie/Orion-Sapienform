# Orion body wiring (Hermes + ELEGOO Uno R3 car)

Status: Phase 0 measured inventory (2026-12-05).  
Host under test: `hermes` (Tailscale `100.124.50.72`).  
Spec gate: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` § Phase 0.

This file records **measured** rails and devices. Anything not measured is marked `UNVERIFIED` or `not_fitted`.

## 1. Inventory (measured)

| Part | Measured fact |
|---|---|
| Pi | Raspberry Pi 4 Model B Rev 1.5 |
| Pi OS | Ubuntu 24.04.5 LTS (`6.8.0-1064-raspi`, aarch64) |
| Uno link | USB CH340 (`1a86:7523`) → `/dev/ttyUSB0` (`usb-1a86_USB_Serial-if00-port0`) |
| Serial baud | **115200 8N1** (not stock ELEGOO 9600 JSON) |
| Firmware | Custom sketch on Carbon X1: `~/Arduino/sketch_may27a/sketch_may27a.ino` (“FlySky RC control for ELEGOO Smart Robot Car V4.0”) |
| Motor driver | TB6612 (pins in firmware below) |
| Chassis | ELEGOO Smart Robot Car V4.0 class (TB6612 shield path) |
| RC | FlySky receiver; CH1 steer → Uno pin **11**; CH2 throttle → Uno pin **10** |
| Camera | Logitech C920 PRO HD (`046d:08e5`) → `/dev/video0`; JPEG capture via GStreamer works |
| Mic / speaker | `arecord -l` empty on 2026-12-05 → treat as **not_fitted / not detected** until rechecked |
| Battery telemetry | **not_fitted** (no voltage/current sense path measured on Pi; sketch has no battery channel) |
| E_STOP latch | **not_fitted / UNVERIFIED** — no dedicated E_STOP button found in firmware; stop today = RC sticks to center / RC signal loss → motors stop |

## 2. Firmware pin map (from live sketch)

Source of truth for what is flashing the Uno today:

- `PIN_Motor_PWMA = 5` (right speed)
- `PIN_Motor_PWMB = 6` (left speed)
- `PIN_Motor_AIN_1 = 7` (right direction)
- `PIN_Motor_BIN_1 = 8` (left direction)
- `PIN_Motor_STBY = 3`
- `RC_STEER_PIN = 11`
- `RC_THROTTLE_PIN = 10`
- `MAX_SPEED = 120`, deadzone `35`
- Tank mix: `left = throttle + steering`, `right = throttle - steering`
- Telemetry out only, ~20 ms loop:

```text
steer=<n> throttle=<n> left=<n> right=<n>
```

**Critical:** this sketch does **not** read serial commands. Pi → motor authority is not present until firmware gains a bounded command path (Phase 2). Today Pi can **observe** RC/motor mix only.

## 3. Power / rail diagram (measured + operator-confirmed)

```text
                    +------------------+
   car pack /       |  ELEGOO shield   |
   drivetrain -----→|  + Uno + TB6612  |----→ motors
   battery          |  RC receiver in  |
                    +--------+---------+
                             ^
                             | signal wires only (pins 10/11)
                             |
                    +--------+---------+
                    | FlySky receiver  |
                    +--------+---------+
                             ^
                             | radio
                             |
                    +--------+---------+
                    | FlySky transmitter|
                    +------------------+

   Pi battery / USB -----→ Raspberry Pi 4 (hermes)
                             |
                             | USB data + 5 V (CH340)
                             v
                           Uno USB port
```

### Rail checks

| Check | Result | Evidence |
|---|---|---|
| RC reaches motors with Pi / Uno-USB unplugged | **PASS** | Operator 2026-12-05: unplugged Hermes path; sticks still drove the car |
| Uno/RC share Pi USB 5 V as sole power? | **No** (for drive) | Same test: drive survived Pi disconnect → drivetrain + RC stay on car-side power |
| Pi and drivetrain share one battery/rail? | **No for drive** | Separate Pi supply vs car pack (exact pack voltages **UNVERIFIED** with a meter) |
| Exact pack voltage / Pi battery Wh | **UNVERIFIED — no meter on hand** | Operator 2026-12-05: no voltmeter available; do not invent numbers. Revisit when a meter or battery-sense hardware exists. |
| Common ground Pi↔Uno beyond USB | USB ground only while plugged; **UNVERIFIED** whether any extra ground strap exists |

Locked electrical requirement from the embodiment spec is satisfied for RC: **RC + motor-drive path remain usable when the Pi is unpowered.**

## 4. Serial / host access (measured)

- Device: `/dev/ttyUSB0`
- Groups required on `hermes`: `dialout` (serial), `video` (C920)
- Observed idle/neutral telemetry: all zeros
- Observed stick motion ranges (sample window): steer/left/right about `[-120, 120]`, throttle about `[-67, 120]`
- ModemManager is installed and active on Hermes; it did not claim a modem this session, but CH340 should be ignored by MM before long-lived body runtime (udev/`ID_MM_DEVICE_IGNORE`)

## 5. Control ownership today

| Mode | Who owns motors | Notes |
|---|---|---|
| RC_CONTROL | FlySky / Uno firmware | Live and Pi-independent |
| Pi observe | Hermes reads USB serial | Works |
| ORION_COMMAND / HUB_MANUAL | **not available** | Firmware has no command RX |
| E_STOP hardware latch | **not_fitted** | Soft stop = RC center or RC timeout (`pulseIn` fail → `stopMotors`) |

### E_STOP / drive-cut bookkeeping (Phase 0)

- No Hub-independent physical E_STOP latch is fitted yet.
- Preferred future: latch that **cuts drive** and leaves Pi + outbox powered (spec round-3 lock).
- Until fitted: document RC-center / RC-loss as the only local stop; do not claim E_STOP Phase 0 exit complete.

## 6. Camera / audio

- Camera: C920 on `/dev/video0`. Capture command that worked:

```bash
gst-launch-1.0 -e v4l2src device=/dev/video0 num-buffers=1 ! jpegenc ! filesink location=/tmp/hermes_cam_snap.jpg
```

- Audio devices: not detected (`arecord -l` empty) → **not_fitted** until a mic/speaker is attached and rechecked.

## 7. Battery telemetry decision

- State: **`not_fitted`**
- Spec default: optional exploration without battery telemetry is **false** unless Juniper grants an allowance.
- This doc records `not_fitted`. Allowance decision: **needs Juniper** (open Phase 0 exit item).

## 8. Still open (do not pretend closed)

1. ~~Meter pack/Pi voltages~~ — **deferred** (no meter). Stay UNVERIFIED; do not block other Phase 0/2 work on invented voltages.
2. Fit or formally waive physical E_STOP latch + clear procedure (issue #4449).
3. Juniper battery-telemetry allowance **or** fit sense hardware (issue #4448). Without a meter, sensing hardware or an explicit allowance is required before battery-gated autonomy claims.
4. Confirm shield silk (TB6612 vs DRV8835; gyro present/absent) with a photo; firmware assumes TB6612.
5. ~~Flash v1 Pi-command firmware~~ — **done** on Hermes (`boot orion-body-uno v1.1`; Pi nudge `mode=pi` observed).
6. ~~ModemManager CH340 ignore udev~~ — **installed** on Hermes; keep rule file in sync if tightened.
7. Mic/speaker inventory if voice-on-body is in scope for early phases.
8. Grow `services/orion-body-runtime` beyond serial protocol (bus state, outbox, Hub) — Phase 2 remainder.

## 9. Session evidence log (2026-12-05)

- Hermes SSH + `lsusb` showed CH340 + C920.
- Serial listen at 115200 showed continuous `steer/throttle/left/right` lines (~21 Hz).
- Stick motion produced non-zero frames (Hermes capture).
- Operator confirmed RC still drove after Hermes unplug; serial returned after replug.
- Firmware source located on Carbon X1: `Arduino/sketch_may27a/sketch_may27a.ino`.
- Flashed `orion_body_uno_rc_pi_v1` via `arduino-cli` on Hermes; boot `orion-body-uno v1.1`.
- Pi nudge confirmed: `ok m` then `mode=pi left=… right=…` (operator heard motor noise).
- ModemManager ignore udev rule installed at `/etc/udev/rules.d/99-orion-body-ch340.rules` (re-apply after rule tighten if needed).
- Started in-repo `services/orion-body-runtime` serial-protocol slice + CI workflow.
