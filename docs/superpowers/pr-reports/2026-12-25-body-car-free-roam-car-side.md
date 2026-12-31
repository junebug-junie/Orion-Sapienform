## Why this exists

The car cannot roam, and when Orion moves it nobody can tell that anything happened. On 2026-12-25 Juniper asked for the car to roam by sight, at real speed, without her supervising. The stored rows of 07:39 to 07:54 UTC that day show why: Orion's four moves ran at motor power 40 of 255 for 0.3 to 1 s each, and Orion noted "RC barely moved". Each move was one chat turn, and nothing let the camera steer.

## The broader arc

The physical body arc: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. This build is its free roam step, specified in `docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`. That spec splits the work into three pull requests that share one contract commit: this one (the car side: firmware, the Pi runtime, the camera reflex), the Hub panel (PR #5939, merged), and the mind side (planner, tables, Orion's verb; PR #5949, merged). The arc is trying to finish this: Orion drives continuously, steers by what the camera sees, and chooses to roam, inside a time window Juniper opens.

## What came before

- PR #4683 built the Pi runtime and firmware v2 with sessions. This adds a roam driver beside its single-command path.
- PR #4763 added the car camera and the stored record of each move. This reuses that camera for a ten-times-a-second floor reading, and stores each stretch of roaming the same durable way.
- PR #4941 let Orion ask for one bounded move in a session armed at the car. This keeps every rule of that session and adds a second kind of lease, the roam window.
- PR #4960 let a chat turn ask for a move. The roam start will come the same way from the mind-side pull request.
- PR #5022 and PR #5093 made talking at the car work. This adds a car-mic talk request that the Hub panel can send.

## Related tickets

- The car has no physical emergency stop button, and the rules said no unattended driving until one is fitted or Juniper waives it in writing: issue #4449. This pull request records her written waiver, for roam windows only, in the wiring doc. It does not fit a button and does not close the ticket.
- The camera's "did the car move" check has never been tuned on real labeled before and after pictures taken at the car: issue #4744. Not done here. The roam uses the raw camera shift, and its thresholds are first guesses.
- Juniper's "moved" or "not moved" label could only be put on a remote drive, never on a move Orion made: issue #4963 and issue #4970. This adds a label request that names a move by its id after the fact. It works for any move still in the Pi's outbox (about 24 h). Whether that closes the two tickets needs a check against stored rows after deploy, so they stay open.
- Orion's medium effort unlocks on any camera threshold, with nothing tying it to a real calibration run: issue #4945. Not fixed. Inside a roam window the limit on a move is the window's speed ceiling instead; a session armed at the car keeps the old rule.
- Whether the remote must have been touched in the last 5 or the last 10 minutes before Orion may move: issue #4966. Not decided here. A roam window has no such rule at all, by the waiver.
- The Pi cannot tell a lost remote signal from sticks held at centre: issue #4842. Not fixed. It matters more now: in a roam window the remote is one of the two stops Juniper has, and a dead transmitter stops nothing.

## What this changes

Nothing changes on the car until this is merged, deployed and flashed. None of it has run on the Pi or the car. After that:

- Juniper can open a roam window (up to 240 minutes, with a speed ceiling) and the car may drive with nobody beside it.
- Inside a window, a roam drives from the camera: toward the free floor, slower near things, turning away from a block, backing out when stuck. It sends a motor command four times a second that dies after 0.6 s.
- Speeds are real: 110, 150 and 200 of 255, where the old moves used 40. The firmware allows 255 (was 120). Full remote stick gives 180 (was 120).
- She can stop it with the remote, with STOP, or by closing the window. After the remote or STOP, Orion cannot drive again until she starts a roam, jogs the car, or opens a new window.
- She can jog the car by hand from the panel and label any move afterwards.
- Every stretch of roaming of at most 30 s is stored with what the motors were told and what the camera saw. If the runtime process dies in the middle of a roam, the stretch it was in (up to 30 s) is lost, and the next start stores an ending that says it was not seen.

## What this does not do

- It has not run on the Pi or the car. Every number about the real car (which speed moves it, the floor reading, the remote at 180) is UNVERIFIED.
- It does not start a roam by itself, and there is no planner here. Those are in PR #5949, merged on 2026-12-25 and not deployed yet. Until it is deployed the car roams by reflex only, and segments are published but have no table.
- It gives Juniper no screen. The panel is PR #5939, merged and not deployed yet. Until then the only controls are the CLI on the Pi.
- It does not fit an emergency stop.
- It cannot see a drop that looks like floor, glass, or anything in a dark room. Close the door or block the stairs.
- It does not measure distance. The car has no wheel sensors.
- The sketch was not compiled for the Uno here. That is left to CI.

## Summary

- Firmware v2.1: Pi speed cap 255 (was 120), full RC stick 180 (`RC_MAX_SPEED`, its own constant). The runtime reads the build from the hello reply and never sends a v2.0 Uno more than 120.
- Pi runtime: a roam window lease (`window:<who>:<uuid>`, live at once, no stick proof), a roam driver with a pure `reflex()` function, jog, label and talk requests, and three new bus channels in, two out.
- Retina body ring: `GET /nav` (nine free-floor numbers, view shift, `floor_seen`) and `GET /frame.jpg`, published on the Pi's Tailscale address only, port 8733. Ring rate 10 fps (was 5).
- Contract: `orion/schemas/physical_body_roam.py`, six channels in `orion/bus/channels.yaml`, registry entries, the spec.
- Move table: `low` 110 and `medium` 150 (were 40 and 60).
- A code review pass fixed fourteen safety findings, listed below.

## Outcome moved

The failure "Orion moved the car and nothing visible happened" (power 40 of 255, at most 1 s). After deploy and flash, a roam tells the motors 110 to 200 continuously. Whether the car then visibly moves is UNVERIFIED until a real roam.

## Current architecture

One move per request: Orion's request names a motion word, an effort and 200 to 1000 ms. The Pi gates it against a session lease Juniper armed at the car with a stick wiggle, sends one motor line, and stores one outcome row. The camera only judged afterwards whether the picture changed. Nothing drove from the camera.

## Architecture touched

- `firmware/orion-body-uno`: speed cap and RC scale only. Protocol lines unchanged.
- `services/orion-body-runtime`: new `app/roam.py` (window ops, inbox, reflex, driver), `app/talk_once.py`; `runtime.py` wires one roam tick per loop step and the window branch of Orion's admission; `session.py` gets the window lease; `motion_gate.py` and `serial_protocol.py` take the firmware's cap; `store.py` keeps learned pace floors and the one record of a running roam; `bus.py` listeners report whether they are subscribed.
- `services/orion-vision-retina`: new `app/floor_nav.py`; `body_ring.py` runs it per frame and serves two routes; compose publishes port 8733 on the Tailscale address.
- Shared: `orion/schemas/physical_body_roam.py`, `orion/bus/channels.yaml`, `orion/schemas/registry.py`, `orion/embodiment/body_motion_table.py`, `orion/body_atlas/physical_body_declared.py` (expected firmware v2.1).

## Files changed

- `firmware/orion-body-uno/orion_body_uno_v2/orion_body_proto.h`, `orion_body_uno_v2.ino`, `README.md`: v2.1, cap 255, RC 180, flash steps.
- `services/orion-body-runtime/app/roam.py`: the whole roam (new).
- `services/orion-body-runtime/app/runtime.py`, `session.py`, `motion_gate.py`, `serial_protocol.py`, `body_state.py`, `store.py`, `bus.py`, `cli.py`, `retina_link.py`, `talk_once.py`: wiring described above.
- `services/orion-body-runtime/.env_example`, `docker-compose.yml`, `README.md`: the switch and the docs.
- `services/orion-body-runtime/tests/test_roam.py`, `test_roam_reflex.py`, `p6.py` and five adjusted test files.
- `services/orion-vision-retina/app/floor_nav.py`, `app/body_ring.py`, `docker-compose.yml`, `.env_example`, `README.md`, `tests/test_floor_nav.py`.
- `orion/schemas/physical_body_roam.py`, `orion/schemas/registry.py`, `orion/bus/channels.yaml`, `tests/test_body_roam_contract.py`.
- `orion/embodiment/body_motion_table.py` and its test; `orion/body_atlas/physical_body_declared.py`.
- `docs/hardware/orion-body-wiring.md` (the waiver, RC scale), the spec, this report.

## Schema / bus / API changes

- Added: `PhysicalBodyOperatorRequestV1`, `PhysicalBodyOperatorReplyV1`, `PhysicalBodyRoamRequestV1`, `PhysicalBodyRoamStatusV1`, `PhysicalBodyRoamSegmentV1`, `BodyRoamDecisionV1`; channels `orion:physical_body:operator_request`, `:operator_reply`, `:roam:request`, `:roam:status`, `:roam:segment`, `orion:body_roam:decision`; Retina `GET /nav` and `GET /frame.jpg`; control-socket op `roam`.
- Removed: none.
- Renamed: none.
- Behavior changed: move table `low` 40 to 110, `medium` 60 to 150 (on a v2.0 Uno `medium` is refused, not cut). In a roam window Orion's single moves need no stick freshness and wait 1 s between moves. New refusal words: `above_speed_ceiling`, `held_after_rc_takeover`, `held_after_stopped_by_juniper`, `stop_arrived_first`.
- Compatibility notes: the hello line has no new token, so an older runtime still parses v2.1. The new runtime is safe on v2.0 firmware, only capped at 120. The first review commits did not change the schema files, `channels.yaml` or the spec. The later ones add `labelled_at` to `PhysicalBodyOutcomeV1` (optional, sent only on a label) and reword the STOP text in `channels.yaml` and the spec. A label sent to a sql-writer or Hub built before the field is refused as unknown, so sql-writer goes first (see Restart required). `orion/embodiment/body_traverse.py` has sentences for the two `held_after_*` words since PR #5949.

## Env/config changes

- Added keys: `ORION_BODY_ROAM_ENABLED=1` (orion-body-runtime; ships on), `ORION_BODY_RETINA_BIND=100.124.50.72` (orion-vision-retina).
- Removed keys: none.
- Renamed keys: none.
- Changed default: `ORION_BODY_RETINA_FPS` 5.0 to 10.0.
- `.env_example` updated: yes, both services.
- local `.env` synced, and `--check` exits 0: `python3 scripts/sync_local_env_from_example.py --check` exited 0 on athena; `scripts/check_env_template_parity.py` PASS. The `.env` files on Hermes are UNVERIFIED.
- skipped keys requiring operator action: `ORION_BODY_RETINA_BIND` is a host address. Confirm it is the Pi's Tailscale address before the Retina deploy. Never `0.0.0.0`.

## Tests run

```text
cd services/orion-body-runtime && PYTHONPATH=<worktree> orion_dev/bin/python -m pytest -p no:cacheprovider tests -q
  422 passed   (last run with .venv/bin/python)
cd services/orion-vision-retina && PYTHONPATH=<worktree> .venv/bin/python -m pytest -p no:cacheprovider \
    tests/test_floor_nav.py tests/test_body_ring.py tests/test_body_ring_pin.py tests/test_motion_witness.py \
    tests/test_body_frame_pointer_envelope.py -q
  88 passed   (.venv, because orion_dev has no cv2)
PYTHONPATH=<worktree> orion_dev/bin/python -m pytest -p no:cacheprovider tests/test_body_roam_contract.py \
    orion/embodiment/tests/test_body_motion_table.py -q
  23 passed
git diff --check
  clean
```

Mutation checks: turning off five of the first review fixes turned 8 tests red; turning off the three later ones turned 5 red. Both times the files were restored and the suite re-run green.

The runtime tests drive the real firmware rules: `firmware/orion-body-uno/tests/obp_sim.cpp` compiles the same `orion_body_proto.h` the Uno runs.

## Evals run

```text
None. Neither service has an eval harness for the roam. The first real roam is the eval.
```

## Docker/build/smoke checks

```text
g++ -std=c++17 -Wall -Wextra -Werror firmware/orion-body-uno/tests/obp_sim.cpp   -> exit 0
arduino-cli compile --fqbn arduino:avr:uno ...   -> NOT RUN: the arduino:avr core is not installed on athena. Left to CI.
No image was built. Nothing ran on Hermes, the Pi or the car. UNVERIFIED there.
```

## Review findings fixed

Added after Orion's round 1 on draft PR #5939 and a second look at this branch:

- Finding: two labels for one move carried the same `observed_at`, so the store could not tell which came later.
  - Fix: new optional field `labelled_at` on `PhysicalBodyOutcomeV1`, set to the time Juniper's request was made. It is left out of a message when it is empty, so a reader built before the field still accepts every unlabeled outcome.
  - Evidence: `test_a_label_carries_the_time_juniper_asked_for_it`.
- Finding: a roam cut by a daemon crash left no last segment, so the roam never became a memory.
  - Fix: the Pi store keeps one small record of the running roam. The next start queues one closing segment (`runtime_restart`, empty trace, `driven_share` 0, event `end_not_observed`) and clears the record in the same transaction. It claims no time after the last stored moment.
  - Evidence: `test_a_roam_cut_by_a_crash_is_closed_once_at_the_next_start` (crash in the first and in the second segment, three starts), `test_a_crash_between_queueing_and_clearing_leaves_the_roam_open_and_queues_it_once`, `test_a_roam_that_ended_normally_is_not_closed_again`, `test_an_ending_that_could_not_be_queued_is_not_called_a_restart_later`, `test_an_unreadable_open_roam_record_does_not_stop_the_daemon`, `test_the_open_roam_is_written_once_at_the_start_and_once_per_segment`.
- Finding: the status said `left`/`right` 0 while a jog or a single move had the motors on.
  - Fix: it reports that command's speeds while it is in flight, and a status goes out at once when one begins or ends.
  - Evidence: `test_status_shows_the_speeds_of_a_jog_and_of_a_single_move`.
- Finding: the panel button "End the session at the car" sends `close_window`, which answered `no_window` for a session armed at the car.
  - Fix: with no window open, `close_window` stops the motors and ends that session (live or waiting for its stick proof) as `ended_by_operator`. No lease at all still answers `no_window`. `window close` on the Pi CLI does the same.
  - Evidence: `test_close_window_ends_a_session_armed_at_the_car` (both states), `test_close_window_with_no_lease_is_no_window`.
- Finding: the waiver line said it takes effect when a pull request merges.
  - Fix: it takes effect only with Juniper's yes to the car-side deploy (same commit as on draft PR #5939).
  - Evidence: `test_the_waiver_starts_with_the_car_side_deploy_and_not_with_a_merge`.
- Finding: a steer held up on the bus was obeyed for its full 6 s whenever it arrived, and replaced a newer one (found in the second review of the mind side).
  - Fix: a steer asked for more than 3 s before it arrives is refused (`request_stale`), and the steer in force stays. The Pi and athena clocks must agree to within 3 s; if they do not, every steer is refused and the car roams by reflex.
  - Evidence: `test_a_steer_held_up_on_the_bus_is_refused_and_the_one_in_force_stays`.
- Finding (Orion, round 1): a listener whose socket is dead but looks open was not noticed, so a STOP could be lost and only the window clock was left.
  - Fix: each listener asks Redis for a sign of life every 2 s and gives the connection up after 6 s of silence. The roam then ends `bus_lost` 3 s later, about 10 s after the bus went silent.
  - Evidence: `test_a_bus_that_goes_silent_on_an_open_socket_is_noticed_and_a_quiet_one_is_kept`, with the real redis client.
- Finding (Orion, round 1): a refused steer left no stored trace.
  - Fix: the segment gets an event `steer_refused` with the steer's age by the Pi's clock. Below 0 means the clocks disagree.
  - Evidence: `test_a_steer_held_up_on_the_bus_is_refused_and_the_one_in_force_stays`.
- Finding (Orion, round 1): what the car learned about its speeds could be read only on the Pi.
  - Fix: the first event of every roam, `paces`, stores the speed of each pace word, the learned floors and the firmware.
  - Evidence: `test_the_first_stored_event_says_what_each_pace_meant_and_what_was_learned`.
- Checked: the panel now repeats STOP under one `request_id` until it is answered. Each copy adds one stop line and one reply and changes nothing else. A copy that arrives after Juniper started something new stops that too, which is the safe side.
  - Evidence: `test_a_stop_repeated_under_one_request_id_is_harmless`.

Mutation checks for this group: eleven single-line breaks, each turned at least one of these tests red. The files were restored and the suite is green.

First review passes: the `code-review` skill was not available in the review session or its subagent, so both passes were done by hand over `git diff origin/main...HEAD`.

- Finding: a STOP or close_window that failed validation (a field from a newer Hub), or whose handler raised, was dropped and the car kept driving.
  - Fix: such a request still ends the roam, ends a jog in flight and writes a stop line.
  - Evidence: `test_a_stop_this_pi_cannot_read_still_stops_the_car` (three cases), `test_a_stop_whose_handling_raises_still_stops_the_car`.
- Finding: the loop takes stops first, so a start or jog sent before a STOP ran after it.
  - Fix: a stop cancels a waiting start, jog or open_window; each is answered `stop_arrived_first`.
  - Evidence: `test_a_stop_pressed_after_a_start_wins_when_both_wait_for_the_loop`, `test_inbox_a_stop_cancels_what_was_waiting_to_start_motion`.
- Finding: Juniper's roam stop was refused when it named a stale roam id.
  - Fix: her stop ends whatever roam runs.
  - Evidence: `test_junipers_roam_stop_ends_the_roam_whatever_id_her_panel_shows`.
- Finding: after the remote or STOP, Orion could start a new roam 3 s later, and single moves 1 s later.
  - Fix: `Lease.orion_hold`. Orion's roam start and single moves are refused `held_after_<reason>` until Juniper starts a roam, jogs, or opens a new window. This goes beyond the spec text; the runtime README says so under "Juniper decides".
  - Evidence: `test_after_the_remote_or_stop_orion_does_not_start_the_next_roam`, `test_orions_single_moves_are_held_too_after_stop_or_the_remote`.
- Finding: a jog ignored the window's speed ceiling (only the firmware cap was checked).
  - Fix: refused `above_speed_ceiling`.
  - Evidence: `test_a_jog_above_the_window_ceiling_is_refused`.
- Finding: a jog of up to 5 s kept running past the window's expiry.
  - Fix: a move in flight ends with the window.
  - Evidence: `test_a_jog_does_not_outlive_the_window`.
- Finding: the "bus lost" rule watched only publishing. The listeners that carry STOP could be off the bus unseen.
  - Fix: listeners report whether they are subscribed; 3 s off ends the roam `bus_lost`, and a start is refused meanwhile.
  - Evidence: `test_a_roam_ends_when_the_listener_that_carries_stop_is_off_the_bus`.
- Finding: a car held off the floor or pinned against a thing raised the stored `slow` speed to the ceiling for good.
  - Fix: a raised floor is stored only after the camera saw the car move at it four ticks running.
  - Evidence: `test_a_car_held_off_the_floor_teaches_nothing`, `test_the_pi_learns_the_speed_that_moves_the_car_and_keeps_it`.
- Finding: inside one roam a wedged car was still ramped to the window ceiling.
  - Fix: at most two steps above the stored value per roam, then stillness is stuck.
  - Evidence: `test_inside_one_roam_a_floor_rises_at_most_two_steps_then_stillness_is_stuck`.
- Finding: turning in place had no time limit, so a boxed-in car spun until the roam's clock ran out.
  - Fix: 4 s of turning with no rise in the free floor ahead counts as one escape; three in a minute end `stuck`.
  - Evidence: `test_a_turn_in_place_that_opens_no_floor_for_four_seconds_counts_as_an_escape`, `test_a_turn_in_place_that_keeps_opening_the_floor_is_not_cut_short`.
- Finding: one flat surface from edge to edge (a covered lens, the nose on a plain wall) read as open floor to the horizon.
  - Fix: `floor_seen` is false when the frame's grey levels barely spread (`UNIFORM_STD`), so the car holds.
  - Evidence: `test_one_flat_surface_from_edge_to_edge_says_the_floor_is_not_seen`.
- Finding: when the camera shift could not be measured, the stuck rule never fired.
  - Fix: motors on with no measured shift for 3 s ends the roam `camera_blind`.
  - Evidence: `test_motors_on_with_no_measured_shift_ends_the_roam`.
- Finding: the roam loop relied on the runtime's housekeeping alone for window expiry.
  - Fix: the roam tick checks the window clock too.
  - Evidence: `test_the_roam_tick_checks_the_window_clock_itself`.
- Finding: `end()` could raise while building its status line, inside the loop's error handler, which would exit the daemon.
  - Fix: the status publish is guarded; the stop line already went out before it.
  - Evidence: `test_an_end_whose_status_line_cannot_be_built_still_stops_the_car`.
- Requested change: full RC stick 120 to 180, as its own constant.
  - Evidence: `test_full_rc_stick_is_180_on_v21_its_own_number_below_the_pi_cap`. UNVERIFIED on the car.

Checked with no finding: an exception in the roam tick ends the roam and stops the motors; a `session:` lease cannot roam; roam, escape and jog speeds stay under the window ceiling and the firmware cap, on v2.0 too; one durable row per 30 s, and status lines never enter the outbox; one seq counter is safe because a roam and a single move exclude each other; the Retina routes are cache reads published on the Tailscale address only.

## Restart required

Nothing was deployed or restarted. Every step below needs Juniper's yes, one step at a time, from the primary `main` checkout after the merge. Order:

1. sql-writer and the migration on athena. They came with the mind-side pull request (PR #5949, merged), not this one. Without them segments have no table and are never acked.
2. First, on Hermes: `ls /dev/ttyUSB0` must show the motor board. Without it Docker refuses to start this container (`error gathering device information`, exit 128, seen on 2026-12-25), and its restart policy does not bring it back when the board returns. Then `orion-body-runtime` on Hermes. The daemon is down for the length of a rebuild, and an armed session ends `runtime_restart`. The exact rebuild line is not written in the service README; take it from `.agents/wiki/deployments.md`.
3. `orion-body-retina` on Hermes. The car camera is closed while it rebuilds.
4. The firmware flash, with the daemon stopped. Someone must be at the car.
5. Before the first window opens, all of: `status` says firmware v2.1 (on v2.0 every speed is capped at 120, so "the car will not move" would prove nothing); `python3 scripts/check_single_consumer_channels.py --strict-zero` against the live bus; `tailscale ip -4` on Hermes equals `ORION_BODY_RETINA_BIND`; the Pi and athena clocks agree to well under 3 s; `SELECT count(*) FROM embodied_roam_segment` works, so the table is there. The first roam runs with the wheels off the ground and Juniper beside the car: she sees the wheels stop on STOP in the panel, and on the remote. Only then does the car go on the floor.

```bash
# step 3, on Hermes
scripts/safe_docker_build.sh orion-vision-retina --profile hermes-body up -d --build orion-body-retina
# step 4, on Hermes
docker stop orion-orion-body-runtime
~/bin/arduino-cli compile --upload -p /dev/ttyUSB0 --fqbn arduino:avr:uno firmware/orion-body-uno/orion_body_uno_v2
docker start orion-orion-body-runtime
docker exec orion-orion-body-runtime python -m app.cli status | grep -E '"firmware"|"firmware_expected"'
```

Roll back: close the window (instant), or set `ORION_BODY_ROAM_ENABLED=0` and restart the daemon. Firmware v2.1 can stay.

## Risks / concerns

- Severity: high. Concern: no emergency stop is fitted, and a dead transmitter reads as centred sticks (issue #4842). Mitigation: the 0.6 s motor line, STOP, the window clock, the holds above. Start the first roam with the wheels off the ground.
- Severity: high. Concern: nothing ran on the car. The floor reading, the stall threshold, `UNIFORM_STD` and the 3 s unmeasured-shift rule are first guesses. A wrong guess most likely ends roams early (`camera_blind`, `stuck`), which shows in the status line. Mitigation: read the first segments next to their frames.
- Severity: medium. Concern: a learned pace speed only goes up. It rises only after the view stood still for 1 s with the motors on, at most 30 above the stored value in one roam and never above the window's ceiling, and it is kept only after 4 readings in a row of camera shift. That shift is not calibrated, so a person walking past can prove a raise that was not needed, and over many roams a pace could climb to the ceiling. Mitigation: the ceiling is Juniper's; every roam now stores its pace speeds; `python -m app.cli roam forget` clears what was learned, and `--pace slow` clears one pace only. After the labeled run, set the line from her labels.
- Severity: high. Concern: if the bus dies while its socket looks open, the car can drive for about 10 s (6 s to notice, 3 s more to end the roam, plus the loop) and STOP in the panel can not reach it. Mitigation: the remote works all that time, and so do the camera and stuck reflexes. Known number, for Juniper to accept before the first window.
- Severity: medium. Concern: a clock jump of more than 3 s on the Pi or athena during a roam. Every steer is then refused, the car drives on by its own reflexes, no alarm is raised and the roam does not end. This is a choice: reflex is also how it drives with the planner down, and STOP carries no clock check. Known numbers: with NTP lost, the drift measured on the Pi on 2026-12-25 (about 9 parts per million) adds about 0.13 s in 240 minutes; a sudden jump has no bound. Mitigation: each refusal is stored as `steer_refused` and the roam's memory counts them. For Juniper to accept before the first window.
- Severity: medium. Concern: the hold after STOP and the remote is a choice the spec did not make. Mitigation: the README names it as Juniper's to keep or remove.
- Severity: medium. Concern: the car cannot see a drop, glass or a dark room. Mitigation: close the door or block the stairs.
- Severity: medium. Concern: a power cut (not a process crash) can lose the Pi store's last writes, because the store does not force each one to the SD card. Then a cut roam can stay without an ending, or a roam that had just ended can be stored as `runtime_restart`. Mitigation: none before the first window. The loss is one roam's ending in the record; it does not change how the car stops. Forcing the write (`synchronous=FULL`) runs on the control loop, so its time on the Pi's SD card must be measured first.
- Severity: low. Concern: RC at 180 and the smallest stick output of about 25 are untested by hand.
- Severity: low. Concern: the sketch compile for the Uno was not run locally.

## PR link

PR #5943: https://github.com/junebug-junie/Orion-Sapienform/pull/5943. Branch: https://github.com/junebug-junie/Orion-Sapienform/tree/feat/body-free-roam

🤖 Generated with [Claude Code](https://claude.com/claude-code)
