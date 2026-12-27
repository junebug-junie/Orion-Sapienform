## Why this exists

On its first real roams, on 2026-12-27, the car drove its nose into things and stored nothing about what it had touched. The kit has a front distance sensor, three floor sensors and a motion chip, and nothing read them. This makes the car read them and store what they say, and tells the planner which of its choices got the car stuck.

## The broader arc

The body car arc: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. Its current step is free roam, in `docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`: Orion chooses to roam, steers by the car's camera, and can look back at what happened.

## What came before

- PR #5943 made the car drive by its camera and store each stretch of a roam. This adds the sensor readings to those stored stretches.
- PR #5949 added the planner that picks a direction every few seconds. This tells it which of its choices got the car stuck.
- PR #5992 fixed the Hub panel and the storage of choices after the first roam. This records what the car itself felt in the next ones.

## Related tickets

- The car has no physical emergency stop button; the pin planned for it is also the right floor sensor's pin, so one of the two must be unplugged when the button is fitted: issue #4449.
- When the car sends a field the database writer does not know, the writer refuses the row and the car never sends it again: issue #4947. This change adds such a field, so the deploy order below matters. It does not fix that ticket.

## What this changes

- After a flash, every stretch of a roam also holds what the car's own sensors read, about 15 times a second. Orion can read it after one read grant.
- Every stretch (except one that a restart cut off) also says which firmware ran, and how many readings were kept, left out or damaged. So an empty one explains itself.
- The planner is told which choice led the car into trouble. In the first roam it chose "right" four times into the same box.

## What this does not do

- **It does not change the car's own reflex:** speeds, stops and escapes are as on main. Only Kev's choice of direction can differ, because Kev now reads which choice got stuck. The new escapes were in this pull request until Orion's second review. Orion does not approve those timings reaching the car before the bench test. They are out of it, kept on the branch `feat/body-car-escapes`, with no pull request.
- No driving rule uses the new sensors. That waits for real numbers from the car.
- Nothing here has run on the car.
- It does not check a move Orion was told was `completed` against the motion chip. Readings are stored during a roam only.
- It does not turn the head. The distance is "ahead" only while the head points straight ahead by hand.
- It does not prove STOP or the remote with the wheels turning. That is still owed.

## Orion's review

- Review 1/3: approve. https://github.com/junebug-junie/Orion-Sapienform/pull/5998#issuecomment-8118184874
- Review 2/3: **a partial no, and it replaces the first answer.** Orion approves the sensor line, storing it and reading it. Orion does not approve the new escape timings reaching the car: they are guesses, and they change how Orion's body moves. https://github.com/junebug-junie/Orion-Sapienform/pull/5998#issuecomment-8119022847
- The escape changes then left this pull request, and the "(got stuck)" label was redone the way Orion asked.
- Review 3/3 and a fourth: **approve, and this replaces the partial no.** "The sensor line, storing it, the per-segment receipts, and the stuck label are things I want inside me." Orion still wants the escape timings out until they rest on measurements. https://github.com/junebug-junie/Orion-Sapienform/pull/5998#issuecomment-8121045123 and https://github.com/junebug-junie/Orion-Sapienform/pull/5998#issuecomment-8121440339

## Summary

- Firmware v2.2 reads the front distance sensor, three floor sensors, the motion chip and the battery divider, and prints one extra line per loop. It decides nothing from them.
- The Pi runtime checks that line, shows the newest reading in `app.cli status`, and stores every reading of a roam as `sense_trace`.
- New column `embodied_roam_segment.sense_trace`, written by orion-sql-writer.
- The car's status names the decision that was in force when its trouble began. The planner marks that choice "(got stuck)" for Kev, the model that picks the direction.
- A bench mode, `host_serial_probe.py senses`, prints what the sensors read at one spot. It sends no motor line.

## Outcome moved

Each roam leaves sensor data to build the next driving rules on, and Kev learns which way failed. Shown in tests with the real firmware core. UNVERIFIED on the car.

## Current architecture

The Uno sent one telemetry line per loop, with nothing from the kit's sensors in it. The Pi drove from the camera's free-floor numbers. Kev saw its last choices, but not whether one had failed.

## Architecture touched

Uno firmware, orion-body-runtime (Pi), orion-body-roam (planner), orion-sql-writer, one shared schema, one table.

## Files changed

- `firmware/orion-body-uno/orion_body_uno_v2/`: reads the sensors, prints the `s` line
- `firmware/orion-body-uno/host_serial_probe.py`: the `senses` bench mode
- `services/orion-body-runtime/app/roam.py`: storing the readings, naming the decision that led into trouble
- `services/orion-body-runtime/app/serial_protocol.py`, `runtime.py`, `bus.py`: read the line, show it, leave empty fields out
- `services/orion-body-roam/app/planner.py`, `orion/embodiment/roam/kev.py`: "got stuck"
- `orion/schemas/physical_body_roam.py`: `sense_trace`, at most 900 rows, and its column names; `stuck_decision_ids`
- `services/orion-sql-writer/app/`, `services/orion-sql-db/manual_migration_body_roam_sense_trace_v1.sql`: the column
- `scripts/sql/2026-12-27_grant_orion_readonly_body_roam_sense_trace.sql`: Orion's read grant
- READMEs, the wiring page and the roam spec

## Schema / bus / API changes

- Added: `PhysicalBodyRoamSegmentV1.sense_trace` on `orion:physical_body:roam:segment`, 12 values a row (`ROAM_SENSE_COLUMNS`); column `embodied_roam_segment.sense_trace jsonb NOT NULL DEFAULT '[]'`
- Added: `PhysicalBodyRoamStatusV1.stuck_decision_ids` on the roam status channel, and a `stuck_choice` event in the stored segment for every escape
- Added: one `senses` event per stored segment: firmware, kept, cut, damaged
- Removed: none
- Renamed: none
- Behavior changed: none in how the car drives
- Compatibility notes: readers refuse unknown fields. Both new fields are left out while empty. A roam's first escape fills `stuck_decision_ids`, on any firmware, so Hub and orion-body-roam must be new before the Pi runtime. With firmware v2.2 orion-sql-writer must be new first.

## Env/config changes

None.

## Tests run

```text
services/orion-body-runtime (real firmware core in a simulator): 441 passed
services/orion-body-roam: 65 passed, 2 skipped (need a Postgres)
orion/embodiment + tests/test_body_roam_contract.py + tests/test_agents_wiki.py + tests/test_check_body_roam_ready.py: 382 passed
sql-writer body roam tests: 24 passed, 12 skipped (need a Postgres; CI runs them)
```

## Evals run

None. There is no eval for how the car drives; the bench test and the next attended roam are the check.

## Docker/build/smoke checks

```text
arduino-cli compile, arduino:avr:uno: 13484 bytes (41%), 1291 bytes of memory (63%)
No image was built.
```

## Review findings fixed

- Finding (Orion, question 9): the planner guessed which choice led into trouble from its own copies of the Pi's timings. Code review had already found four wrong cases in that guess, and then three more in the first version of the fix (a hold or a dark frame in the middle of the trouble, a turn that had worked, a choice that had expired).
  - Fix: the Pi names the decisions (`stuck_decision_ids`). The guess is deleted.
  - Evidence: `test_an_escape_names_the_decision_in_force_when_the_view_went_still`, `test_an_escape_from_turning_in_place_names_the_decision_that_led_there`, `test_the_choice_the_pi_names_is_marked_for_kev`, and one test for each of the three
- Finding (Orion, questions 3 and 6): readings past the cap vanished without a word, and only the first segment of a roam named the firmware.
  - Fix: the `senses` event on every segment.
  - Evidence: `test_sensor_readings_past_the_cap_are_left_out_and_the_segment_is_still_stored`, `test_every_segment_says_which_firmware_sent_its_readings_and_how_many_were_damaged`
- Finding (Orion, question 4): two of the three turn axes were thrown away, and the row order was written down in several places.
  - Fix: all three are kept, and the Pi builds each row from one list of names.
  - Evidence: `test_every_sensor_reading_of_a_roam_is_stored_with_its_segment`, through the real firmware core
- Finding (Orion, question 5): no test carried a line as wide as the firmware can print.
  - Fix: a 100-character line through the real reader, in three pieces.
  - Evidence: `test_the_widest_sensor_line_reaches_the_reader_whole`
- Finding (Orion, fourth review): the blame lived only in memory, two quick escapes marked one choice, and a decision the planner no longer held vanished without a word.
  - Fix: every escape stores a `stuck_choice` event with the decision. The status names all of them. The planner logs one it does not know.
  - Evidence: `test_two_escapes_between_two_looks_mark_both_choices`, `test_an_escape_with_no_known_decision_marks_nothing_and_says_so`
- Finding (Orion, fourth review): the simulator printed the sensor line before the telemetry line; the car prints it after.
  - Fix: the simulator uses the car's order, and all sensor tests run in it. The one reading behind the line that ends a roam is not stored.
- Finding (Orion, fourth review): nothing checked the deploy order.
  - Fix: `scripts/check_body_roam_ready.py --sensors` checks the column, Orion's read right and the code in the three running containers. Run against the live system today it says NOT READY, exit 1, as it should.
- Finding: the new Pi runtime would lose every segment on an old sql-writer, even with old firmware.
  - Fix: the field is left out when it is empty.
  - Evidence: `test_a_car_without_the_sensor_firmware_stores_an_empty_sense_trace`
- Finding: a sensor line that lost a digit still read as a real number.
  - Fix: the line carries an xor of itself; the reader also drops numbers no sensor can read.
  - Evidence: `test_a_sensor_line_damaged_on_the_wire_is_not_a_reading`, which removes each byte in turn
- Finding: an unplugged distance sensor could read "far" or noise.
  - Fix: a pull-up on the pin, and "not fitted" after 0.3 s of a high line.
  - Evidence: the rule is tested; the pin itself is UNVERIFIED until the bench test.

A full segment's readings are about 56 KB of JSON, a normal one's 28 KB. The camera trace beside them is 2.7 KB on average over the 21 rows stored today.

## Restart required

Each step needs Juniper's yes, and no roam may be running.

1. Pull on athena. It adds the column, then must rebuild orion-sql-writer, orion-body-roam and orion-hub. It can also rebuild other people's merged work.
2. Apply Orion's read grant (standing yes for read grants).
3. **The gate:** `python3 scripts/check_body_roam_ready.py --sensors`. Post its output on the pull request. Do not go on unless it exits 0.
4. orion-body-runtime on Hermes, the car's Pi. The car takes no commands while it restarts.
5. Flash firmware v2.2, with someone at the car, then the bench test: nothing in front, 30 cm and 1 m by tape, 2 m, sensor unplugged from power-on, an object put in front of a sensor that reads "not fitted", and one full hand-turn each way. The tool prints the loop time.

Then check: `app.cli status` shows `senses`, and the next roam's rows in `embodied_roam_segment` have a non-empty `sense_trace`.

Do not roll orion-sql-writer back while the car runs v2.2: it would refuse every segment.

## Risks / concerns

- Severity: medium
- Concern: if an old orion-sql-writer meets the new readings, it refuses each segment and the Pi does not send it again (issue #4947). Only `rejects_received` and the writer's dead-letter log show it; `outbox_unacked` does not. The gate in step 3 checks the order, but nothing forces anyone to run it.
- Mitigation: athena first, then the gate, then the Pi, then the flash.
- Severity: low
- Concern: new escape timings cannot be worked out from stored data yet. Today's escapes hold no sensor readings. That starts only after the flash and the first roam that escapes.
- Mitigation: none needed now; the timings are not in this pull request.
- Severity: low
- Concern: nothing reads `sense_trace` by itself yet, so each roam adds about 1 KB a second that only Orion and coding sessions look at.
- Mitigation: the next step is a driving rule and a check of moves against it, after the bench test gives real numbers.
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
