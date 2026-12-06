# orion-body-uno

Phase 0 snapshot of the firmware currently on the ELEGOO Uno R3 car body (Hermes USB serial).

## Live sketch (2026-12-05)

- File: `orion_body_uno_rc_observe.ino`
- Origin on Carbon X1: `~/Arduino/sketch_may27a/sketch_may27a.ino`
- Baud: 115200
- Behavior: FlySky RC → TB6612 motors; prints `steer/throttle/left/right` on Serial
- Does **not** accept Pi serial motor commands yet (Phase 2)

See `docs/hardware/orion-body-wiring.md` for measured rails and host devices.
