# Orion body wiring (Hermes + ELEGOO Uno R3 car)

Status: Phase 0 measured inventory (2026-12-05), plus **operator-lab** Pi command path on firmware **v1.2** (flashed Hermes 2026-12-06).  
Host under test: `hermes` (Tailscale `100.124.50.72`).  
Spec gate: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` § Phase 0 / Phase 2.

This file records **measured** rails and devices. Anything not measured is marked `UNVERIFIED` or `not_fitted`.

**Phase gate honesty:** flashing v1.1 opened a Pi→motor path for **attended operator/lab use**. That is **not** Phase 2 exit, **not** `ORION_COMMAND` / Hub lease, and **not** Orion self-authorization into a less-restricted mode. Juniper directed the session to keep measuring and flash; Orion did not decide the flash.

## 1. Inventory (measured)

| Part | Measured fact |
|---|---|
| Pi | Raspberry Pi 4 Model B Rev 1.5 |
| Pi OS | Ubuntu 24.04.5 LTS (`6.8.0-1064-raspi`, aarch64) |
| Uno link | USB CH340 (`1a86:7523`) → `/dev/ttyUSB0` (`usb-1a86_USB_Serial-if00-port0`) |
| Serial baud | **115200 8N1** (not stock ELEGOO 9600 JSON) |
| Firmware **on car now** | `orion_body_uno_v2` **v2.0** (proto 2). Live evidence: the Uno's hello reports `fw=v2.0`, stored as the `embodied_body_event` `session_opened` row of 2026-12-09 01:27Z (`detail.fw = v2.0`; read it with `python -P -m orion.dig body car`). The declared Atlas build is `firmware_expected: v2.0` (`orion/body_atlas/physical_body_declared.py`); the runtime names any mismatch on the uno leaf and on `session_opened`. History: v1.2 (`orion_body_uno_rc_pi_v1`, boot banner + idle telemetry only) was flashed 2026-12-06 (`docs/hardware/evidence/2026-12-06-hermes-body-uno-v1.2-flash.md`). Observe sketch kept as historical. |
| Prior source (Carbon X1) | `~/Arduino/sketch_may27a/sketch_may27a.ino` (“FlySky RC control…”) — pre-v1 baseline |
| Motor driver | TB6612 (pins in firmware below) |
| Chassis | ELEGOO Smart Robot Car V4.0 class (TB6612 shield path) |
| RC | FlySky receiver; CH1 steer → Uno pin **11**; CH2 throttle → Uno pin **10** |
| Camera | Logitech C920 PRO HD (`046d:08e5`) → `/dev/video0`; JPEG capture via GStreamer works |
| Mic / speaker | Mic: C920 built-in stereo mic, ALSA card 1, capture only (`/proc/asound/card1/stream0`, checked 2026-12-08 20:05 UTC). Speaker: Jieli Technology USB Composite Device, ALSA card 4, playback only (`/proc/asound/card4/stream0` has a `Playback:` section, `pcm0p`, read 2026-12-12). The 2026-12-11 plug-in report was not itself a measurement. This row is the measurement. The Pi headphone jack (card 0) and HDMI (cards 2 and 3) are not the speaker. The 2026-12-05 "`arecord -l` empty" was a bad probe: user hermes is not in the `audio` group. Use `/proc/asound` as the probe. The speech bridge is not built. |
| Battery telemetry | **not_fitted** (no voltage/current sense path measured on Pi; sketch has no battery channel) |
| E_STOP latch | **not_fitted** — design **decided Option A** (STBY drive-cut) 2026-12-06; relayed by coding session on PR #4543 from parent-agent instruction (not a Juniper chat-lane A/B reply) — issue #4449; soft stops below are **not** Phase 0 E_STOP exit until the latch is fitted and live-proven. |

## 2. Firmware pin map (v1.2 live on Hermes)

Source of truth for the contract: `firmware/orion-body-uno/orion_body_uno_rc_pi_v1.ino`.

- `PIN_Motor_PWMA = 5` (right speed)
- `PIN_Motor_PWMB = 6` (left speed)
- `PIN_Motor_AIN_1 = 7` (right direction)
- `PIN_Motor_BIN_1 = 8` (left direction)
- `PIN_Motor_STBY = 3`
- `RC_STEER_PIN = 11`
- `RC_THROTTLE_PIN = 10`
- `MAX_SPEED = 120`, deadzone `35`
- Tank mix: `left = throttle + steering`, `right = throttle - steering`
- Telemetry (~loop rate; two `pulseIn(..., 25000)` + `delay(20)` ≈ **~21 Hz / ~47–70+ ms**):

```text
mode=<rc|pi|stop> steer=<n> throttle=<n> left=<n> right=<n>
```

### The kit's own sensors (firmware v2.2, 2026-12-27)

Pins read from ELEGOO's stock V4.0 source and the kit's shield drawing. The front distance pins are proven on this car (below). The rest of the bench test is still owed.

| Sensor | Uno pins |
|---|---|
| Front distance (the two "eyes", on the head) | trigger 13, echo 12 |
| Line sensors under the nose: left, middle, right | A2, A1, A0 |
| Battery divider | A3 (raw reading only, not volts) |
| Motion chip | I2C (A4, A5), address 0x68 |

- **A0 has two claims.** The planned E_STOP sense wire uses A0 too. When it is fitted, the right line sensor must be unplugged.
- **The first front sensor was dead, or its cable was.** On 2026-12-30 its echo line stayed high for a whole minute, also when read the way ELEGOO's own code does. Juniper fitted a new HC-SR04 with four jumper wires on 2026-12-31, and it reads.

**Front distance, measured by Juniper on 2026-12-31** (firmware v2.2, sensor mounted on the car, car standing still, tape from the eyes to the thing):

| In front of the car | Real distance | Reads | What it read |
|---|---|---|---|
| Baseboard | 9.9 cm (3.9 in) | 30 | 8 cm (29 times), 9 cm (once) |
| Baseboard | 20.1 cm (7.9 in) | 30 | 20 to 21 cm |
| Baseboard | 50 cm (19.7 in) | 35 | 50 cm (34 times), 51 cm (once) |
| Door | 100 cm (39.4 in) | 35 | 100 to 102 cm |
| Chair leg, straight ahead | about 30 cm (12 in, not taped exactly) | 35 | 31 to 32 cm |

- No read was missed in these five. With a hand moving in front of it, 6 of 35 reads said "nothing within 2 m", so one such read does not prove an open way.
- The camera sits right under the eyes and sticks out 0.6 cm (1/4 in) ahead of them.
- Not measured: a thing to the side of the car's middle, a slanted wall, soft things, and how far the car rolls on after a stop.
- The board has two 4-pin sockets. ULTRASONIC (5V, 13, 12, GND) is for the eyes. UART (TXD, RXD, GND, 5V) shares the Pi's serial line to the Uno: never put a sensor's signal wires there.

- **The head turns.** Its left-right motor belongs on pin 10 and its up-down motor on pin 11 in the stock kit. The remote's receiver holds both today, so nothing drives the head and it can sit at any angle. Point it straight ahead by hand before trusting a distance.

### Arbitration (v1.1 truth)

1. RC sticks outside deadzone **and** RC link present → RC wins; any Pi command is cleared.
2. Else if a Pi `m` TTL is still live → **Pi drives**, including when the transmitter is **off** (`rcLost`) or sticks are centered.
3. Else motors stop (`mode=stop`).

**Stop today is therefore not “RC loss alone.”** With TX off, a fresh `m` can drive until that command’s TTL expires (max **1000 ms** per command). There is **no** cumulative drive-time / distance / commands-per-minute cap beyond per-command TTL. Reflash the observe sketch if you need the old “RC loss → stop, no Pi RX” behavior.

`mode=stop` conflates “RC link lost and no Pi TTL” with “RC centered and stopped.” Do not treat silence or `mode=stop` as a calm body sense without other evidence.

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
| RC reaches motors with Pi / Uno-USB unplugged | **PASS** (observe-era firmware, before v1.1 flash) | Operator 2026-12-05: unplugged Hermes path; sticks still drove the car |
| Same PASS re-run on v1.1 with live `m` + TX off + Pi killed mid-TTL | **NOT DONE — UNVERIFIED** | Evidence log lists unplug PASS and flash as separate items; no re-test between them |
| Uno/RC share Pi USB 5 V as sole power? | **No** (for drive) | Drive survived Pi disconnect on observe-era test → drivetrain + RC stay on car-side power |
| Pi and drivetrain share one battery/rail? | **No for drive** | Separate Pi supply vs car pack (exact pack voltages **UNVERIFIED** with a meter) |
| Exact pack voltage / Pi battery Wh | **UNVERIFIED — no meter on hand** | Do not invent numbers |
| Common ground Pi↔Uno beyond USB | USB ground only while plugged; **UNVERIFIED** whether any extra ground strap exists |

Locked electrical requirement from the embodiment spec is satisfied for RC on the **observe-era** unplug test: **RC + motor-drive path remain usable when the Pi is unpowered.** Re-verify after any future rail change; the mid-TTL Pi-kill case on v1.1 remains open.

## 4. Serial / host access (measured)

- Device: `/dev/ttyUSB0`
- Groups required on `hermes`: `dialout` (serial), `video` (C920)
- Observed stick motion ranges (sample window): steer/left/right about `[-120, 120]`, throttle about `[-67, 120]`
- ModemManager ignore udev installed: `/etc/udev/rules.d/99-orion-body-ch340.rules` from repo `docs/hardware/udev/` (install was manual on Hermes; **no CI checks host↔repo rule drift yet**)

**Canonical host client:** `services/orion-body-runtime` (`app/serial_protocol.py` + `app/cli.py`), tested in CI.  
`firmware/orion-body-uno/host_serial_probe.py` is a **lab flash helper only** (untested duplicate); do not call it from acts.

**Docker:** Juniper decided `host_reach` for Hermes `/dev/ttyUSB0` (issue #4485, 2026-12-06). Compose mounts literal `devices: [/dev/ttyUSB0:/dev/ttyUSB0]`, pins `ORION_BODY_SERIAL_PORT=/dev/ttyUSB0`, and runs `app.cli listen --seconds 0`. CLI refuses any other port. Bare Dockerfile stays idle. **Deploy only on Hermes** from clean primary `main` after merge (`scripts/safe_docker_build.sh`); athena/circe stay excluded. No mechanical hostname refuse yet (issue #4498). Live container listen proof is operator Hermes journal/`docker logs` — Orion cannot see it from their turn; Orion-readable body state stays **UNVERIFIED** until Phase 2 bus publish.

**Serial single-owner:** `open_port` uses `TIOCEXCL`. Use `services/orion-body-runtime/attended_nudge.sh` (stop → nudge → start). Concurrent container + host CLI is unsupported (second open fails busy). Live two-open refusal across container/host is **UNVERIFIED** until Hermes deploy (issue #4510).

## 5. Control ownership today

| Mode | Who owns motors | Notes |
|---|---|---|
| RC_CONTROL | FlySky / Uno firmware | Live and Pi-independent when sticks active |
| Pi observe | Hermes reads USB serial | Works |
| Pi lab command (attended nudge) | `orion-body-runtime` daemon → Uno (protocol v2 after reflash) | **Attended operator only**; gated (session, seq, freshness, RC/E_STOP, dedupe); TTL-bounded; published as `HUB_MANUAL` / `attended:<who>:<corr>` on the bus; **not** `ORION_COMMAND`. On v1.2 firmware the daemon refuses all motion. |
| ORION_COMMAND / Hub browser lease | **not available** | Gate refuses Orion motion (`no_orion_lease`) until Phase 6; no Hub drive UI. Body state + drive outcomes **are** on the bus (Phase 2). |
| E_STOP hardware latch | **not_fitted** | Soft stop = RC sticks win, or Pi TTL expiry, or `stop` |

### Attended-only rule (until E_STOP)

- **No unattended `m`.** Latch fitted **or** a written Juniper waiver in this doc / issue #4449 must exist before Hermes may leave a live Pi drive path without an operator present.
- **Waived 2026-12-25 (Juniper), for roam windows only.** Her words in the working session that built free roam: "I want them to roam around and don't have time to supervise everything." That is the written waiver the line above asks for. It takes effect only when she says yes to the deploy that puts roam windows on the car (`orion-body-runtime` on Hermes, PR #5943). Merging a pull request does not start it. Before that deploy no program can open a `window:...` lease, so nothing is waived. It covers motor commands inside a roam window she opens from the Hub embodiment panel (lease id `window:...`), with no operator at the car. The E_STOP latch is still **not_fitted**. What stops the car instead is listed under "Safety" in `docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`. A session armed at the car (`session:...`) keeps its stick proof. Closing the window takes the waiver out of use at once. So does `ORION_BODY_ROAM_ENABLED=0` in the `.env` of `orion-body-runtime` on Hermes, after a restart of it (PR #5943). `BODY_ROAM_PLANNER_ENABLED` of `orion-body-roam` on athena is not a stop: without the planner the car roams by reflex.
- **Locked 2026-12-05 (Juniper):** attended-only `m` until E_STOP; reflash in-repo firmware (v1.2+) when the serial contract changes.
- **Locked 2026-12-06 (Juniper):** decided Hermes `host_reach` for `/dev/ttyUSB0` (issue #4485); Docker serial bring-up allowed on Hermes only. Still no unattended `m`.
- **Code gate:** `python -m app.cli nudge` requires `--i-am-present` or it refuses, then asks the running daemon over its control socket. Each nudge appends one JSON line to the drive log (`/data/body_drive_log.jsonl` in the container), and the daemon publishes the attributable outcome (`PhysicalBodyOutcomeV1`, evidence `who:` / `source:` / Uno session / seq) on `orion:physical_body:outcome`. Durable SQL rows / `embodied_body_event` are Phase 4.

### E_STOP latch (decided Option A — issue #4449)

**Decided 2026-12-06 (relayed):** Option **A** — buy/fit an NC mushroom that cuts TB6612 `STBY` (drive only); Pi + outbox stay live; local twist-release clear. Soft RC/`stop`/TTL remain interim human stops until the latch is fitted. RC-local clear alone does **not** count as Phase 0 E_STOP exit. Options B/C rejected.

**Provenance (not a Juniper chat-lane A/B reply):** Parent-agent task to session on PR #4543 / worktree `Orion-Sapienform-body-phase0-exit` (Cursor transcript `2d9156fb-35c9-4481-b718-951a45422f47`, compaction `segment_000.md` around the 2026-12-06 20:08 UTC turn) quoted: “Juniper said: take your defaults, stop waiting on her.” / “Decisions (AUTHORITATIVE — apply now)” / “Issue #4449 E_STOP: A”. Session `gh` then posted the go-ahead on #4449 under `junebug-junie` (comment ~2026-12-07T03:11:54Z) and committed wiring `617fc3dcac`.

**Fitted today:** none. Soft stop ≠ Phase 0 E_STOP exit. Attended-only `m` stays until the latch is fitted and engage/clear is live-proven.

**Chosen circuit:** a normally-closed mushroom/button that, when pressed, **opens the TB6612 `STBY` (Uno pin 3) path to LOW / open** so the motor driver cannot energize PWM outputs, while:

| Rail | On E_STOP engage | Evidence |
|---|---|---|
| Car pack → shield/Uno/RC (drive side) | **Stays powered** (RC receiver + Uno logic stay up) | Observe-era unplug: RC+drive survived Pi loss; STBY cut is drive-only by TB6612 design — **circuit not fitted, UNVERIFIED live** |
| Pi + USB CH340 + outbox path | **Stays powered** (separate Pi supply) | Wiring §3: Pi supply ≠ car pack for drive |
| Motors | **Disabled** via STBY | Firmware holds `PIN_Motor_STBY` HIGH today; latch must override that electrically, not only in software |

**Local clear (no Hub):** twist-release (or dual-action) the physical button; motors stay off until an explicit operator re-enable (firmware must require a clear edge / `estop_clear` serial ack — Phase 2). Orion must not self-clear.

**Next hardware step (issue #4449 stays open):** buy NC mushroom + wire STBY cut; then live engage/clear demo and update this section from `not_fitted` to fitted with evidence.

### Drive-vs-Pi cut semantics (bookkeeping)

**Decided path (Option A):** E_STOP cuts **drive**, leaves **Pi + outbox** powered so an open act can still emit / settle.

| Case | What happens | Act settlement |
|---|---|---|
| Option A fitted | STBY/drive inhibited; Pi USB serial stays up | Runtime can publish state + close act (resolver or interrupted) — **UNVERIFIED until latch fitted + Phase 2** |
| Pi killed mid-TTL, TX off (v1.1/v1.2) | Car-side RC+drive still powered (observe-era PASS); Pi command TTL dies with host | **NOT DONE — UNVERIFIED** re-test on v1.2 (wiring §8 item 9) |
| Design that also drops Pi power | Rejected (Option C) | Would need hold-up / flush-before-cut or censored/`not_graded` recovery — not the chosen path |

### Soft-stop worst case (computed, not stopwatch-measured)

Firmware loop ≈ two `pulseIn(..., 25000)` (up to 25 ms each) + `delay(20)` ≈ **~70 ms** per iteration (matches ~21 Hz telemetry). Values below are **upper bounds from code**, not timed with a human stopwatch (`UNVERIFIED` as measured reaction times).

| Path | What the operator does | Worst case to motors stopped (code bound) |
|---|---|---|
| RC sticks win | Deflect stick out of deadzone while Pi TTL live | ≤ one loop (~70 ms) after RC sample shows non-zero — Pi command cleared |
| `stop` serial | Send `stop` on USB | ≤ one loop after line parsed (~70 ms) + USB/host scheduling (**UNVERIFIED** host lag) |
| TTL expiry | Wait | Remaining TTL (≤ 1000 ms) + ≤ one loop |
| TX on, sticks centered | — | **No** inhibit except stick out of deadzone, `stop`, or TTL expiry. Centered TX does **not** block Pi. |

Firmware v2.2 also listens for the distance echo, so its loop can be longer: about 90 to 100 ms worst case, from the code, not measured. Read that number where the table says ~70 ms.

RC-path human reaction time is outside this table (operator → stick).

### Phase 2 runtime + firmware v2 (2026-12-08, PR pending)

| Item | Status |
|---|---|
| Listener container on Hermes with CH340 present | **Live 2026-12-08 03:43Z** (main `9fb378d92`, `listen`, `mode=stop` stream) |
| Branch daemon publishes `PhysicalBodyStateV1` from Hermes to the bus | **Live smoke 2026-12-08 04:12Z** on v1.2 firmware: `status` showed `bus_up=true`, `outbox_unsent=0`, uno `observed`, battery/e_stop `not_fitted`, `SAFE_IDLE/none`. Receipt by a Hub reader **UNVERIFIED** (Hub consumer not deployed yet). |
| Firmware v2 compiles for `arduino:avr:uno` | **Done** on Hermes `~/bin/arduino-cli` (9860 B flash, 947 B RAM) |
| Firmware v2 flashed | **Done** (after PR #4683). The Uno reports `fw=v2.0`: `embodied_body_event` `session_opened` 2026-12-09 01:27Z, `detail.fw = v2.0`. |
| Session/seq/replay/reboot/reconnect/RC/TTL/E_STOP-rotation proofs | **Simulated**, against the real `orion_body_proto.h` compiled on the host (CI). Live on the car: **UNVERIFIED**. |
| E_STOP latch | **not_fitted** (issue #4449 open). Firmware sense compiled off. |

## 6. Camera / audio

- Camera: C920 on `/dev/video0`. Capture command that worked:

```bash
gst-launch-1.0 -e v4l2src device=/dev/video0 num-buffers=1 ! jpegenc ! filesink location=/tmp/hermes_cam_snap.jpg
```

- Audio devices: the C920's built-in stereo mic is ALSA card 1 with a capture device only (`/proc/asound/card1` lists `pcm0c`, no `pcm0p`; checked 2026-12-08 20:05 UTC). The speaker is ALSA card 4, a Jieli Technology USB Composite Device, playback only (`/proc/asound/card4/stream0` starts with `Playback:`, `pcm0p`, read 2026-12-12). Juniper said a speaker was plugged in on 2026-12-11. That report is not a measurement. The 2026-12-12 `/proc/asound` read is the measurement. The Pi headphone jack and HDMI playback devices are not this speaker. The earlier "not detected (`arecord -l` empty)" was wrong: `arecord` run as user hermes, which is not in the `audio` group, prints "no soundcards found". Probe with `/proc/asound`, not `arecord`. The speech bridge is not built. Design: `docs/superpowers/specs/2026-12-11-body-car-explore-talk-spec.md`.

## 7. Battery telemetry decision

- State: **`not_fitted`**
- Exact pack / Pi voltages: **UNVERIFIED — no meter** (do not invent numbers).
- Rails known without a meter: Pi supply is separate from car drivetrain pack for drive (observe-era RC-without-Pi PASS); shared-rail claim for drive is **false**.

### Allowance (2026-12-11 — **in force**)

**Decided 2026-12-11 07:47 UTC (Juniper, working session on the phase 7 spike):** "yup, and override the battery stuff because we dont have a way to measure it ever." That sentence is not in `chat_history_log`. There will never be a battery meter on this car. `not_fitted` stays. Optional exploration is allowed without a reading. Do not estimate watt-hours from motor commands. Soft-reserve and Wh learning are dropped, not deferred. This does not unlock unattended drive. Presence stays the armed session and the remote-control freshness rule. Spec: `docs/superpowers/specs/2026-12-11-body-car-phase7-attention-spike.md`.

The 2026-12-06 allowance below is history. It kept Phase 7 blocked. Juniper replaced it because the car has no way to measure the pack.

### Allowance (Option B — superseded 2026-12-11)

**Decided 2026-12-06 (relayed):** Option **B**. Issue #4448. This text is no longer in force.

**Provenance (not a Juniper chat-lane A/B reply):** Same parent-agent task as §5 (transcript `2d9156fb-35c9-4481-b718-951a45422f47`): “Issue #4448 battery: B” under “AUTHORITATIVE — apply now” / “take your defaults, stop waiting on her.” Session `gh` posted the go-ahead and closed #4448 (~2026-12-07T03:11:55Z / 03:11:56Z).

> Battery telemetry remains `not_fitted`. Optional exploration / situated curiosity (Phase 7) **stays blocked** without battery telemetry (architecture v2 §18.2 default). Observe, RC, and attended lab `m` / bounded Orion command phases may proceed under the existing attended-only and E_STOP rules. Wh learning and soft-reserve gating wait on fitted sensing. This allowance does **not** unlock unattended drive.

### Fit checklist (not scheduled)

A meter is not planned. Do not mark fitted until each row has a part + measured evidence in this doc:

1. Sense point named (car pack vs Pi pack vs both).
2. Sensor part (INA219 / voltage divider / etc.) + who owns the I2C/ADC path (Uno vs Pi).
3. Safe wiring sketch (no invented full-scale voltages — measure after fit).
4. Freshness field in `PhysicalBodyStateV1.battery` (`observed` vs `stale` vs `not_fitted`).
5. Cost recorded here.

## 8. Still open (do not pretend closed)

1. ~~Meter pack/Pi voltages~~ — **deferred** (no meter). Stay UNVERIFIED.
2. **Fit** physical E_STOP latch per decided Option A (issue #4449). Design decided; hardware **not_fitted**. **Blocks unattended `m`** until live engage/clear.
3. ~~Battery fit-or-allowance~~ — **closed** by Option B allowance in force (issue #4448, 2026-12-06). Telemetry still `not_fitted`; exploration without telemetry stays false.
4. Confirm shield silk (TB6612 vs DRV8835; gyro present/absent) with a photo; firmware assumes TB6612.
5. ~~Flash Pi-command firmware~~ — **done** (v1.1 lab smoke 2026-12-05; **v1.2** reflash 2026-12-06 with range reject / min TTL 100).
6. ~~ModemManager CH340 ignore udev~~ — **installed** on Hermes; add a check that host rule matches repo copy.
7. ~~Mic/speaker inventory~~ — **done**. Mic fitted 2026-12-08 (C920 capture, ALSA card 1, evidence `/proc/asound/card1/stream0`; Atlas `sensor:mic:hermes` `fitted=true`). Speaker measured 2026-12-12 (item 12). The state `audio` leaf reads both from `/proc/asound` (`services/orion-body-runtime/app/senses.py`), never from `arecord` (prints "no soundcards found" for user hermes, who is not in the `audio` group). No STT bridge yet (Phase 3 D1).
8. Grow `services/orion-body-runtime` to bus state / `embodied_body_event` / Hub — Phase 2. Until then, “it works” for Orion’s body sense is **UNVERIFIED** (stdout on Hermes is not a readable body state).
9. Re-run RC-without-Pi and **Pi-killed mid-TTL / TX off** on v1.2 with an operator present; record wheels-on-floor vs lifted.
10. ~~Juniper decides Hermes `/dev/ttyUSB0` `host_reach`~~ — **decided** issue #4485 (2026-12-06). Remaining: merge + Hermes-only Docker deploy + live listen proof.
11. Cumulative motion budget beyond per-command TTL (if Phase 2 needs one).
12. ~~Speaker playback~~ — **measured** 2026-12-12. `/proc/asound/card4/stream0` on hermes is `Jieli Technology USB Composite Device` with a `Playback:` section (`pcm0p`). Atlas `sensor:speaker:hermes`. The 2026-12-11 plug-in report was not itself a measurement. The speech bridge is not built. Design: `docs/superpowers/specs/2026-12-11-body-car-explore-talk-spec.md`.

## 9. Session evidence log (2026-12-05)

- Hermes SSH + `lsusb` showed CH340 + C920.
- Serial listen at 115200 showed continuous telemetry (~21 Hz).
- Stick motion produced non-zero frames (Hermes capture).
- Operator confirmed RC still drove after Hermes unplug (**observe-era firmware**); serial returned after replug.
- Firmware source located on Carbon X1: `Arduino/sketch_may27a/sketch_may27a.ino`.
- Flashed `orion_body_uno_rc_pi_v1` via `arduino-cli` on Hermes; boot `orion-body-uno v1.1` (operator-directed lab step 2026-12-05).
- Pi nudge confirmed on v1.1: `ok m` then `mode=pi left=… right=…` (operator present; **heard motor noise**; wheels **not** confirmed lifted — treat as **on-floor risk**).
- Reflashed **v1.2** on Hermes 2026-12-06; boot `orion-body-uno v1.2` + idle `mode=stop` telemetry confirmed (see `docs/hardware/evidence/2026-12-06-hermes-body-uno-v1.2-flash.md`). **No `m` drive on v1.2.**
- Juniper accepted attended-only / no Docker serial without `host_reach` / reflash-on-contract-change (2026-12-05); noted on issue #4449.
- Relayed authorized defaults 2026-12-06 (parent-agent task → session on PR #4543; transcript `2d9156fb-35c9-4481-b718-951a45422f47`): E_STOP **Option A** (STBY drive-cut latch; issue #4449 stays open until fitted); battery **Option B** allowance **in force** (issue #4448 closed). Quote: “take your defaults, stop waiting on her” / “AUTHORITATIVE — apply now”.
- Juniper decided Docker `/dev/ttyUSB0` `host_reach` (issue #4485, 2026-12-06); compose/devices land in the follow-up PR — live container listen on Hermes still **UNVERIFIED** until deploy.
- **Not evidenced:** any v1.2 motor drive; TX off + live `m` + Pi killed mid-TTL; wheels lifted vs floor on v1.2; Docker body-runtime listen on Hermes; bus/`embodied_body_event` row.
- ModemManager ignore udev rule installed at `/etc/udev/rules.d/99-orion-body-ch340.rules`.
- In-repo `services/orion-body-runtime` serial-protocol slice + CI workflow; athena/circe exclude tests wired into that workflow.
