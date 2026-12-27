## Why this exists

On its first real roams, on 2026-12-27, the car drove its nose into things, could not get out, and stored nothing about what it had touched. The kit has a front distance sensor, three floor sensors and a motion chip, and nothing read them. This makes the car read them and store what they say, and gives it better ways out of a tight spot.

## The broader arc

The body car arc: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. Its current step is free roam, in `docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`: Orion chooses to roam, steers by the car's camera, and can look back at what happened.

## What came before

- PR #5943 made the car drive by its camera and store each stretch of a roam. This adds the sensor readings to those stored stretches and changes the escapes.
- PR #5949 added the planner that picks a direction every few seconds. This tells it which of its choices got the car stuck.
- PR #5992 fixed the Hub panel and the storage of choices after the first roam. This fixes what the car itself did wrong in that roam.

## Related tickets

- The car has no physical emergency stop button; the pin planned for it is also the right floor sensor's pin, so one of the two must be unplugged when the button is fitted: issue #4449.
- When the car sends a field the database writer does not know, the writer refuses the row and the car never sends it again: issue #4947. This change adds such a field, so the deploy order below matters. It does not fix that ticket.

## What this changes

- After a flash, every stretch of a roam also holds what the car's own sensors read, about 15 times a second. Orion can read it after one read grant.
- The car backs out when something at its nose hides the floor. Before, it stood still for 5 s and the roam ended.
- Each escape in the same minute goes further than the last, and one soon after another turns the other way.
- The planner is told which choice led the car into trouble. In the first roam it chose "right" four times into the same box.

## What this does not do

- No driving rule uses the new sensors. That waits for real numbers from the car.
- Nothing here has run on the car. The escape lengths are guesses from the first roams, not measurements.
- An escape drives backwards, and nothing on the car sees behind it. It lasts at most 1.8 s backwards, and at most three are tried in a minute.
- A dark room still looks like a thing at the nose. The car makes one escape in the dark (1.7 s, up to 3.1 s when it escaped before in the same minute), then holds, and the roam ends `camera_blind`.
- It does not turn the head. The distance is "ahead" only while the head points straight ahead by hand.
- It does not prove STOP or the remote with the wheels turning. That is still owed.

## Orion's review

Orion approves this change (review 1/3): the recording "is a real gain for my memory of a roam". Their five questions are answered; two wait for the bench test. https://github.com/junebug-junie/Orion-Sapienform/pull/5998#issuecomment-8118184874

## Summary

- Firmware v2.2 reads the front distance sensor, three floor sensors, the motion chip and the battery divider, and prints one extra line per loop. It decides nothing from them.
- The Pi runtime checks that line, shows the newest reading in `app.cli status`, and stores every reading of a roam as `sense_trace`.
- New column `embodied_roam_segment.sense_trace`, written by orion-sql-writer.
- Escapes: a new "nose" case, longer and faster repeats, the other side after a failed try.
- The planner marks a choice "(got stuck)" for Kev, the model that picks the direction.
- A bench mode, `host_serial_probe.py senses`, prints what the sensors read at one spot. It sends no motor line.

## Outcome moved

When the nose is against something the car now tries to back out before the roam ends, and each roam leaves sensor data to build the next driving rules on. Shown in tests with the real firmware core. UNVERIFIED on the car.

## Current architecture

The Uno sent one telemetry line per loop. The Pi drove from the camera's free-floor numbers. A frame with no floor always meant "hold", and every escape was the same: back 0.6 s, spin 0.6 s.

## Architecture touched

Uno firmware, orion-body-runtime (Pi), orion-body-roam (planner), orion-sql-writer, one shared schema, one table.

## Files changed

- `firmware/orion-body-uno/orion_body_uno_v2/`: reads the sensors, prints the `s` line
- `firmware/orion-body-uno/host_serial_probe.py`: the `senses` bench mode
- `services/orion-body-runtime/app/roam.py`: escapes, and storing the readings
- `services/orion-body-runtime/app/serial_protocol.py`, `runtime.py`, `bus.py`: read the line, show it, leave the field out when empty
- `services/orion-body-roam/app/planner.py`, `orion/embodiment/roam/kev.py`: "got stuck"
- `orion/schemas/physical_body_roam.py`: `sense_trace`, at most 900 rows
- `services/orion-sql-writer/app/`, `services/orion-sql-db/manual_migration_body_roam_sense_trace_v1.sql`: the column
- `scripts/sql/2026-12-27_grant_orion_readonly_body_roam_sense_trace.sql`: Orion's read grant
- READMEs, the wiring page and the roam spec

## Schema / bus / API changes

- Added: `PhysicalBodyRoamSegmentV1.sense_trace` on `orion:physical_body:roam:segment`; column `embodied_roam_segment.sense_trace jsonb NOT NULL DEFAULT '[]'`
- Removed: none
- Renamed: none
- Behavior changed: `stuck` now ends a roam when a fourth escape would start inside 60 s
- Compatibility notes: readers refuse unknown fields. A segment with no readings leaves the field out, so the new Pi runtime on old firmware works with old readers. With firmware v2.2 the readers must be new first.

## Env/config changes

None.

## Tests run

```text
services/orion-body-runtime (real firmware core in a simulator): 443 passed
services/orion-body-roam: 67 passed, 2 skipped (need a Postgres)
orion/embodiment + tests/test_body_roam_contract.py + tests/test_agents_wiki.py: 371 passed
sql-writer body roam tests on a throwaway Postgres 15: 36 passed
  before the fixture fix: 9 failed (column "sense_trace" does not exist), 27 passed
13 static repo gates from orion-static-gates.yml: all exit 0
Not run: check_single_consumer_channels.py (needs a live bus URL)
```

## Evals run

None. There is no eval for how the car drives; the bench test and the next attended roam are the check.

## Docker/build/smoke checks

```text
arduino-cli compile, arduino:avr:uno: 13484 bytes (41%), 1291 bytes of memory (63%)
No image was built.
```

## Review findings fixed

- Finding: with the light off, the car drove blind for 7.5 of 10.5 s, and the roam was stored as `stuck`.
  - Fix: one escape from a view with no floor, then hold. A new one only after a full second of floor, so a flicker in a dim room does not count. In the simulator the motors now run 1.75 s after the light goes off, not 7.5 s.
  - Evidence: `test_a_light_that_goes_off_costs_one_escape_and_ends_camera_blind`, `test_a_flicker_of_floor_in_the_dark_does_not_buy_more_blind_escapes`
- Finding: a choice made during the trouble was called stuck instead of the one that caused it.
  - Fix: mark the choice in force when the trouble began, also when the car first tried faster speeds for 5 s. A hold Kev asked for is not trouble. A second look at the fixes found the last two.
  - Evidence: `test_the_choice_that_led_into_the_trouble_is_marked_not_the_newest_one`, `test_a_slow_stall_marks_the_choice_it_began_under`, `test_a_hold_kev_asked_for_is_not_trouble`
- Finding (third look, at the fixes themselves): after its one blind escape, a flicker of floor every 2 to 3 s kept the car nudging forward until the roam's time was up. In the simulator: 60 nudges in 160 s, and the roam did not end.
  - Fix: after a blind escape the 5 s blind clock runs until the floor is back for a full second. A car that never gets that second ends `camera_blind`.
  - Evidence: `test_a_flicker_of_floor_in_the_dark_does_not_buy_more_blind_escapes` now also asserts the end; `test_floor_that_comes_back_after_a_blind_escape_keeps_the_roam_going`
- Finding (third look): in an ordinary 1.5 s stall the status shows the still view late, so a choice made in between was blamed.
  - Fix: an escape from cruising counts the trouble from at least 1.5 s before it.
  - Evidence: `test_a_stall_the_status_tells_late_blames_the_choice_that_led_there`
- Finding: the new Pi runtime would lose every segment on an old sql-writer, even with old firmware.
  - Fix: the field is left out when it is empty.
  - Evidence: `test_a_car_without_the_sensor_firmware_stores_an_empty_sense_trace`
- Finding: a sensor line that lost a digit still read as a real number.
  - Fix: the line carries an xor of itself; the reader also drops numbers no sensor can read.
  - Evidence: `test_a_sensor_line_damaged_on_the_wire_is_not_a_reading`, which removes each byte in turn
- Finding: an unplugged distance sensor could read "far" or noise.
  - Fix: a pull-up on the pin, and "not fitted" after 0.3 s of a high line.
  - Evidence: the rule is tested; the pin itself is UNVERIFIED until the bench test.
- Found while testing: 9 sql-writer tests built the table without the new column. Fixed.

The review also tried 45 moments across holding and escaping: STOP, the remote, a lost link and a closed window each ended the roam within one step of the simulator. A full segment is 55 KB, a normal one 31 KB; it found no size limit in the way.

## Restart required

Each step needs Juniper's yes, and no roam may be running.

1. Pull on athena. It adds the column, then rebuilds orion-sql-writer and orion-body-roam. It can also rebuild other people's merged work.
2. Only then orion-body-runtime on Hermes, the car's Pi. The car takes no commands while it restarts.
3. Flash firmware v2.2, with someone at the car. Do this after step 1.
4. Apply Orion's read grant after step 1.

Then check: `app.cli status` shows `senses`, and the next roam's rows in `embodied_roam_segment` have a non-empty `sense_trace`.

Do not roll orion-sql-writer back while the car runs v2.2: it would refuse every segment.

## Risks / concerns

- Severity: medium
- Concern: the car reverses without seeing behind it, longer than before (1.0 to 1.8 s, was 0.6 s).
- Mitigation: STOP, the remote and a stale camera frame all end an escape, in the simulator. Watch the first roam after the deploy.
- Severity: low
- Concern: how long this kit's distance sensor holds its echo line up with nothing in front is not measured. If it is over 0.3 s, open space would read "not fitted" instead of "far".
- Mitigation: the bench test covers nothing in front, 30 cm, 1 m, 2 m and unplugged. No rule reads the value before that.
- Severity: low
- Concern: the planned emergency stop button and the right floor sensor share pin A0.
- Mitigation: nothing is lost today. Which one gets the pin is Juniper's choice when the button is bought (issue #4449).
- Severity: low
- Concern: the firmware loop is longer, about 90 to 100 ms at worst by calculation, not measured.
- Mitigation: the watchdog resets at 500 ms, and a motor order lives 600 ms.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5998

🤖 Generated with [Claude Code](https://claude.com/claude-code)
