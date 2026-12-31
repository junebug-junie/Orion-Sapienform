## Why this exists

The car keeps driving its nose into walls, boxes, chair legs and baseboards. With the nose against something the camera is too close to focus, and the car read that blur as open floor and pushed on. This makes the car stop on its front distance sensor, and makes it treat a blurred close-up as a thing in the way.

## The broader arc

The body car arc: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. Its current step is free roam (`docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`): Orion chooses to roam, sees where the car went, and can remember the places. That only works if the car mostly looks at rooms and not at the side of a box.

## What came before

- PR #5943 made the car drive by its camera alone. This adds a second sense to the same rules.
- PR #5998 made the car read and store its own sensors, and left them out of the driving until there were real numbers from the car. Those numbers are below.
- PR #6030 made the car keep places it saw. Blurred close-ups end up in that map today; fewer of them should.

## Related tickets

- The car has no physical emergency stop button, so the remote and the STOP button in Hub are the only stops a person has: issue #4449. This does not change that.

## What this changes

- The car stops driving forward when its front sensor sees something nearer than 30 cm, even if the camera calls the floor open. It turns in place until there is more than 40 cm of room. From 80 cm on in it slows and leans to the more open side.
- A picture that is lit but has no sharp edge anywhere now means "something is at my nose". The car turns away. Before, it drove on.
- If the front sensor stops answering, the car goes at its slow pace and relies on the camera. The roam's record says when that happened.
- The record of a roam also says when the sensor, and not the camera, stopped the car, and at how many centimetres.
- Not verified on the running car. Nothing is deployed.

### Calibration of the new front sensor

The old sensor never answered. Juniper fitted a new one (HC-SR04, four jumper wires) and measured with a tape from the sensor, on 2026-12-31, with the car standing still:

| In front of the car | Real distance | Reads | What the car read |
|---|---|---|---|
| Baseboard | 9.9 cm (3.9 in) | 30 | 8 cm (29 times), 9 cm (once) |
| Baseboard | 20.1 cm (7.9 in) | 30 | 20 to 21 cm |
| Baseboard | 50 cm (19.7 in) | 35 | 50 cm (34 times), 51 cm (once) |
| Door | 100 cm (39.4 in) | 35 | 100 to 102 cm |
| Chair leg, straight ahead | about 30 cm (12 in, not taped exactly) | 35 | 31 to 32 cm |

No read was missed. So it is right to within 2 cm up to a metre, and it sees a thin chair leg straight ahead. Not tested: a leg off to the side, a slanted wall, soft things such as a curtain.

## What this does not do

- It does not cover the car's corners. The sensor looks straight ahead, so a corner can still touch something beside it. There is no rear sensor yet.
- It does not bring back the longer or blind backing-out that Orion declined on PR #5998. If the car is against something, the picture stays blurred and it cannot tell whether it is moving, the roam ends after about 3 seconds.
- It does not make "slow" much slower on this car. The car has 150 stored as its slow speed, which is also its normal speed. So a car with a dead sensor is no slower than before. That 150 came from a fault in the learning (fixed here), not from a need: at 125 the car moved in 33 of 35 forward samples. The stored value stays until someone clears it.
- It does not prove the stopping distance. 30, 40 and 80 cm are chosen. How far the car rolls after a stop has never been measured.
- It does not remove the blurred places already in the house map.

## Summary

- `reflex()` caps the three middle floor sectors with the sensor's distance. The sensor can close a way and can never open one the camera calls blocked.
- The nearest reading of the last 0.5 s counts, so one missed ping does not open the way. A near reading while driving forward is acted on at the next loop, not up to 0.25 s later.
- Retina's `/nav` has a new `close_up` flag: the sharpest 1% of the brightness steps in the frame are under 0.036, and under 0.12 of the picture's mean brightness.
- New event words in a roam's record: `near`, `close_up`, `eyes`.
- The planner is told "the way is shut" for a close-up, not "free floor not known". Its stored decision says the picture was blurred, so it does not read like a wall the camera saw.
- A speed raise learned while something holds the car is no longer stored for later roams.

## Outcome moved

On the 131 stored pictures of the 2026-12-30 roams, 7 are lit close-ups that the car read as open floor (72 to 100% free ahead). All 7 now read as blocked, and no room view does. 9 more were already too dark or flat to drive on. In the simulated car, a wall that the camera calls open is hit at 40 cm/s without the sensor and never with it at up to 60 cm/s.

## Current architecture

The Pi decides two motor speeds about four times a second from the camera's nine free-floor numbers. The sensor readings were stored and shown, and steered nothing.

## Architecture touched

`orion-body-retina` (camera reflex, `/nav`), `orion-body-runtime` (roam driver), `orion-body-roam` (reads `/nav`), and the shared roam schema's list of event words.

## Files changed

- `services/orion-body-runtime/app/roam.py`: the distance rules, the instant reaction, lost sensor, new events, no storing of a pinned raise
- `services/orion-body-runtime/app/retina_link.py`: carries `close_up`
- `services/orion-vision-retina/app/floor_nav.py`, `app/body_ring.py`: the close-up check and its description
- `services/orion-body-roam/app/clients.py`, `app/planner.py`, `orion/embodiment/roam/options.py`: a close-up is a shut way, and says it was blurred
- `services/orion-body-roam/evals/close_up_replay.py`: checks the blur line on stored pictures; prints numbers only
- `orion/schemas/physical_body_roam.py`: three event words
- `docs/hardware/orion-body-wiring.md`: the calibration, the new sensor, the two look-alike sockets
- `services/orion-body-roam/evals/stopping_distance.py`: reads the real roll-on from a stored roam, and counts the blurs the eyes disagree with
- READMEs and tests

## Schema / bus / API changes

- Added: `close_up` and `sharpest` on `GET /nav`; event words `near`, `close_up`, `eyes`
- Removed: none
- Renamed: none
- Behavior changed: `floor_seen` is false for a blurred close-up
- Compatibility notes: any order of deploy is safe. Old readers accept the new event words (checked against main's schema). New camera code with the old runtime holds the car still at a close-up, and the roam ends after 5 s. The other way round behaves as today.

## Env/config changes

None.

## Tests run

```text
orion-body-runtime: 521 passed
orion-body-roam: 185 passed, 6 skipped, 19 warnings in 6.07s
orion-vision-retina: 5 failed, 293 passed, 13 skipped in 21.60s
roam contract + pace policy: 125 passed in 5.86s
```

Four rules were broken on purpose, one at a time (instant reaction, half-second memory, slow pace on a lost sensor, nose offset). Each time at least one test failed. The full orion-vision-retina suite has 5 failures in the doorbell tests; the same 5 fail on a checkout without this change.

## Evals run

```text
close_up_replay.py on the 131 looks of the 2026-12-30 roams
looks 131, too dark or flat to judge 12, lit 119
line 0.036: close-ups 7, of them the car would have driven on before 7
sharpest close-up 0.0343, softest five of the rest [0.0382, 0.0395, 0.0525, 0.0527, 0.056]

least room left, simulated car driving at a wall the camera calls open (cm; below 0 = hit)
rolls on 0.0 s: 20 cm/s 29 | 40 cm/s 28 | 60 cm/s 27 | 80 cm/s 26 | 100 cm/s 25
rolls on 0.1 s: 20 cm/s 27 | 40 cm/s 24 | 60 cm/s 21 | 80 cm/s 18 | 100 cm/s 15
rolls on 0.3 s: 20 cm/s 23 | 40 cm/s 16 | 60 cm/s  9 | 80 cm/s  2 | 100 cm/s -5
```

The same pictures, darkened in software (rooms wrongly called close-ups, of 112): full light 0, x0.75 2, x0.5 2, x0.35 2, x0.25 1. Smeared sideways as if turning: 0 at 20 px, 2 at 40 and 80 px, 9 at 160 px. Close-ups still caught, of 7: 6 at x0.75, 4 at x0.5, 1 at x0.35 (the others read too dark, so the car holds). Real dim roams: none stored, unverified.

The blur line was chosen on these same pictures, so it is unverified on other roams. The two nearest room views (0.038, 0.040) are close to it. The car's real speed and roll-on are not known; the simulation only says what they may be.

## Docker/build/smoke checks

Not run. No dependency, port or compose change. The images build on the car at deploy time.

## Review findings fixed

- Finding: the planner was told "not known" for a close-up.
  - Fix: it now gets the nine zeros.
  - Evidence: `test_a_close_up_is_a_shut_way_and_not_an_unknown_one`
- Finding: a car held by a box could store a higher "slow" speed for good.
  - Fix: such a raise lasts for that roam only.
  - Evidence: `test_a_raise_made_against_a_thing_is_never_stored`
- Finding: on a tie the car curved left while slowing and then spun right.
  - Fix: both go left.
  - Evidence: `test_slowing_down_and_turning_in_place_go_to_the_same_side`
- Finding: two stale descriptions of `/nav`. Fixed.
- Finding (Orion, first round): the blur line had little margin and one lighting.
  - Fix: a second line, relative to the picture's brightness. At half light it cuts wrongly blocked rooms from 6 to 2 of 112.
  - Evidence: `test_a_dim_room_is_not_a_close_up`
- Finding (Orion, second round): in the stored decision a blurred close-up looked the same as a wall.
  - Fix: the option's words say "the picture is blurred, something is at the nose". No schema change.
  - Evidence: `test_a_blurred_close_up_reads_differently_from_a_wall_in_the_stored_decision`
- Finding (Orion, third round): where did the stored slow speed of 150 come from?
  - Fix: a pace already at its limit no longer "learns" from one tick that was told 1 less. On 2026-12-27 that stored 150 for a car that something was holding.
  - Evidence: `test_a_pace_already_at_its_limit_teaches_nothing_when_a_tick_was_told_one_less`
- Not taken: "back out when a close-up lasts and no motion can be measured". That is the blind back-out Orion declined on PR #5998.

## Question for Orion

The backing out you already have (0.6 s back, 0.6 s spin, three times at most) stays as it is. It may now happen more often, because the car stops before a wall and turns, and a turn that finds no way out for 4 seconds counts as stuck. There is still nothing that looks behind the car. Is that all right with you until a rear sensor is fitted?

## Restart required

Needs Juniper's yes for each. On the car (hermes), after a pull:

```bash
scripts/safe_docker_build.sh orion-vision-retina --profile hermes-body up -d --build orion-body-retina
scripts/safe_docker_build.sh orion-body-runtime up -d --build
```

On athena, for the planner:

```bash
scripts/safe_docker_build.sh orion-body-roam up -d --build
```

No firmware flash. Then a first roam with someone at the remote, and its sensor rows read for the real stopping distance.

## Risks / concerns

- Severity: medium
- Concern: the real stopping distance is unknown, so the car could still touch a wall at full pace.
- Mitigation: attended first roam; the sensor rows show the distance at the stop and after it.
- Severity: low
- Concern: on this car the slow pace for lost eyes changes nothing today, because slow and normal are both 150.
- Mitigation: clear the stored slow speed with `roam forget --pace slow` at the first attended roam (needs Juniper's yes). The `eyes` event shows it. Orion asked on 2026-12-31 that a roam should end when eyes that were answering go silent. Not built: Juniper agreed to "slow, on the camera", so the change waits on her yes.
- Severity: low
- Concern: a look taken at a close-up can still make or join a place in the house map.
- Mitigation: Orion can forget a place. Orion agreed on 2026-12-31 that a close-up should neither make nor join a place. Not built: it changes their map, so it waits on Juniper's yes. Of the 7 lit close-ups, 6 joined one place and 1 made its own.
- Severity: low
- Concern: motion blur in a dim room might look like a close-up and turn the car for no reason.
- Mitigation: `close_up` events are stored, and `close_up_replay.py` checks new roams while their pictures last (about 50 hours).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6098
