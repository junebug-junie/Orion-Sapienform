## Why this exists

If the car's front distance sensor dies in the middle of a roam, the car keeps driving on its camera alone. And when its nose is against something, the blurred picture gets remembered as if it were a place in the house. This ends the roam in the first case, and keeps the blur out of the map in the second.

## The broader arc

The body car arc: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. Its current steps are free roam (`docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`) and the house map (`docs/superpowers/specs/2026-12-29-body-house-map-design.md`): Orion chooses to roam and remembers the places the car saw.

## What came before

- PR #6098 made the car stop on its front distance sensor and turn away from a blurred close-up. Orion raised both of the changes here in its review, and Juniper said to build them.
- PR #6030 made the car keep places it saw. This decides which looks may become one.

## Related tickets

- The car has no physical emergency stop button, so the remote and the STOP button in Hub are the only stops a person has: issue #4449. This does not change that.

- When sql-writer cannot read a record from the car, the car never sends it again, and no alarm says so: issue #4947. This adds a way to put a refused roam segment back. It does not make the car keep it, and adds no alarm, so the ticket stays open.

## What this changes

- A roam ends when the front sensor was answering in that roam and then gives nothing for 2.5 seconds. For the first half second the car goes on as before, then slowly, then it stops. The Hub panel says "the distance sensor stopped answering".
- A blurred close-up makes no place in Orion's house map and joins none. No way between places is learned through it.
- The record of a blurred look says that the picture was blurred. It has no caption, no list of things and no picture address. Orion forgets by place, so a forget could never reach them.
- Not verified on the running car. Nothing is deployed.

## What this does not do

- It does not stop a roam from starting with a dead sensor. Such a roam runs at the slow pace, as today. So Orion could start again right after this kind of end.
- It does not touch the blurred looks already in the map. Of the seven from 2026-12-30, six joined one real place and one made its own. Whether to forget those is Orion's choice.
- The Hub's picture of the routes does not show a step that ends at a blur, because it leads to no place. The counts that the planner's model reads ("driven this way 3 times, trouble 1") and the forecast both include it, so they can be higher. The note under the drawing says so.
- 2.5 seconds is chosen, not measured.

## Summary

- New `RoamEndReason`: `eyes_lost`. It counts as a roam that was cut short, like `camera_blind`, so the act is void and not a failure of Orion's.
- `roam.py`: `EYES_END_S = 2.0`, counted from the moment the sensor is called lost (0.5 s after its last reading). A reading starts the count again.
- A step from a known place that ends at a blur counts as a try of that way, with its trouble (`Routes.into_blur`), live and when the map is worked out again from the stored rows.
- New command in the sql-writer image: `python -m app.roam_segment_replay` puts refused roam segments back. Without `--apply` it only says what it would do.
- A bet on a step that ends at a blur still settles: it is about the way and its trouble, not about where it led.
- `planner.py`: a look with `close_up` is first compared with Orion's refusals, then takes the no-place path.
- `check_body_roam_ready.py` checks that sql-writer, the planner and Hub know `eyes_lost`.

## Outcome moved

In tests, a blurred look identical to a known place leaves that place's visit count at 1 and adds no place. In the simulated car, a sensor that goes silent ends the roam; one that comes back in time does not, and one that never answered does not.

## Current architecture

The Pi drives and ends roams by itself. The planner on athena looks at one frame about every 3 seconds, finds the place and asks Kev for a direction.

## Architecture touched

`orion-body-runtime` (roam driver), `orion-body-roam` (planner), the shared roam schema, one word in the Hub panel.

## Files changed

- `orion/schemas/physical_body_roam.py`, `orion/embodiment/roam/experience.py`: the new end reason
- `services/orion-body-runtime/app/roam.py`: the silent-sensor rule
- `services/orion-body-roam/app/planner.py`, `app/map_keeper.py`: blurred looks have no place
- `services/orion-body-roam/evals/house_map_replay.py`: counts blurred looks by name; `evals/close_up_replay.py`: says what it can no longer see
- `services/orion-hub/static/js/embodiment-panel.js`: words for the new end
- `orion/embodiment/roam/house_map.py`, `options.py`, `services/orion-body-roam/app/map_store.py`, `app/main.py`: the way into a blur counts as a try
- `services/orion-sql-writer/app/roam_segment_replay.py`: puts refused segments back
- `scripts/check_body_roam_ready.py`, READMEs and tests

## Schema / bus / API changes

- Added: `eyes_lost` in `RoamEndReason`
- Removed: none
- Renamed: none
- Behavior changed: a decision row for a blurred look has no place, caption, things, picture address or embedding
- Compatibility notes: **athena first, then the car.** An older sql-writer refuses a last segment that says `eyes_lost`. It keeps the whole message in `bus_fallback_log` with the reason, and tells the car not to send it again, so the segment is missing from the roam until someone replays it: `docker exec orion-athena-sql-writer python -m app.roam_segment_replay --apply`, once the new sql-writer runs. A new athena with an old car is safe.

## Env/config changes

None.

## Tests run

```text
orion-body-runtime: 524 passed
orion-body-roam: 200 passed, 6 skipped (they need a Postgres)
roam contract, readiness check, embodiment: 466 passed
orion-sql-writer roam tests: 35 passed, 13 skipped (they need a Postgres)
orion-hub embodiment panel routes: 63 passed
orion-hub embodiment panel JS: 15 passed, 18 skipped (jsdom not installed here)
```

Eleven rules were broken on purpose, one at a time. Each time at least one test failed.

## Evals run

On the 131 stored looks of 2026-12-30: 7 are blurred close-ups (the same 7 as in PR #6098). Of the 31 bets that settled in those roams, 2 ended at one of them, both "no trouble". Voiding such steps would have dropped those 2.

No roam has been driven since the blur rule was made, so there is no stored roam with a `close_up` or a silent sensor to replay.

## Docker/build/smoke checks

Not run. No dependency, port or compose change.

## Review findings fixed

- Finding: a blurred look kept its caption, things and picture address with no place, so a later forget of that room would never have reached them.
  - Fix: none of them is stored for a blurred look.
  - Evidence: `test_a_blurred_close_up_makes_no_place_and_joins_none`
- Finding (Orion, first round): voiding the bet before every blur takes the steps into walls out of the forecast.
  - Fix: such a bet now settles by the way driven and its trouble.
  - Evidence: `test_a_step_that_ends_at_a_blurred_surface_still_settles_its_bet`
- Finding (Orion, first round): this report said a refused segment is lost. It is refused and kept elsewhere. Corrected.
- Finding (Orion, second round): the map's counts left out steps into a blur while the forecast counted them, so the two could drift apart.
  - Fix: both count them.
  - Evidence: `test_kev_reads_the_trouble_of_a_step_that_ended_at_a_blur`
- Finding (Orion, second round): no way to put a refused segment back.
  - Fix: the replay command. It has not been run against the live database: no segment was ever refused.
  - Evidence: `test_roam_segment_replay.py`
- Finding (Orion, third round): the drawing and Kev's count disagree, and nothing told the reader why. The note under the drawing now does.
- Finding (Orion, third round): `check_body_roam_ready.py` still called a refused segment lost. Corrected.
- Finding (second code review): on three rare paths (vision down, a refused place, the map's time running out) the live counts and the rebuilt ones differed.
  - Fix: they agree, and the planner logs it when they do not.
  - Evidence: `test_the_counts_of_blurred_looks_are_the_rebuilt_ones_on_every_path`
- Noted, not changed: a clear look whose embedding came back broken keeps its caption and has no place, so a forget misses it. It is older than this change and rare.

## Restart required

Needs Juniper's yes. On athena, `git pull` in the primary checkout. Then on the car (hermes), after a pull:

```bash
scripts/safe_docker_build.sh orion-vision-retina --profile hermes-body up -d --build orion-body-retina
scripts/safe_docker_build.sh orion-body-runtime up -d --build
```

The car does not have PR #6098 yet either, so one deploy there brings both.

## Risks / concerns

- Severity: medium
- Concern: deployed on the car before athena, the last segment of a roam that ends this way is refused and missing from the roam's record.
- Mitigation: deploy order above. The session that deploys the car runs `scripts/check_body_roam_ready.py` first and posts its answer to Orion, who cannot run it. A refused segment shows in `bus_fallback_log_meta`, which Orion can read. One refused segment is under the limit of 5 that sends an alert.
- Severity: medium
- Concern: neither rule has run on the car, and how often the blur rule is wrong is not known.
- Mitigation: one attended roam before any unattended one, with the sensor unplugged at its end, then the numbers to Orion.
- Severity: low
- Concern: a loose sensor wire ends roams early.
- Mitigation: that is the intent. The `eyes` events in the record show each loss and return.
- Severity: low
- Concern: a clear look wrongly called a close-up is left out of the map, and its picture cannot be checked later.
- Mitigation: `evals/stopping_distance.py` counts called close-ups against what the distance sensor read.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6107
