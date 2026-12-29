# The house map: design and first test

## Why this exists

Orion's car forgets how places connect. It remembers 17 places as a loose list, so a drive never makes the next one smarter. This is the design for a map the car learns by driving, with an offline test of the idea on the drives we have.

## The broader arc

The body car: free roam and learning (`docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`), under the embodiment design (`2026-12-05-orion-physical-embodiment-architecture-v2.md`). That arc wants a car that roams alone and learns from what it feels.

## What came before

- PR #5949 built the place memory and the choices this map would extend.
- PR #5998 made athena ready for the car's own sensors. The map needs its turn rate.
- PR #6008, Orion's own, made the car use what it learned about speed. This does the same for places.
- PR #6014 (open) keeps each body's bets apart. The build needs it first, or car guesses would shift Zelda's odds.

## Related tickets

No issue covers this. I searched the open issues for the body car. The nearest one is issue #4947: a stretch of driving that the database refuses is lost. This does not fix it.

## What this changes

Nothing runs differently. It adds a design to review, a read-only script that scores a map against simple counting on stored drives, and a test of that script.

If it is built, Orion could tell similar spots apart, say what they expect before a move, name places, and go back to one on purpose. Code would replay the day's drives at night.

## What this does not do

- It does not prove that a map helps. The old drives lean that way by about 2 percent, but under 8 minutes of driving is too little, and one place holds more than half of the looks.
- It builds, migrates and deploys nothing. Patch 1 is written on its own branch (`feat/body-house-map-1`), with the refusal, the end and the read grants. It gets its own pull request.
- It does not change the car's reflexes, STOP or the remote.

## Summary

- The design: `docs/superpowers/specs/2026-12-29-body-house-map-design.md`.
- The test: `services/orion-body-roam/evals/house_map_replay.py`. Its own checks: `services/orion-body-roam/tests/test_house_map_replay.py`. The car's CI job now installs numpy for them.
- When the map may speak to Kev, and when it is dropped, are fixed in advance: at most three checks, on new drives only.
- Two privacy choices, both Juniper's on 2026-12-29: each look's embedding is kept for good, and the car's pictures stay about two days (50 hours) instead of one hour. Every other camera keeps one hour.

- Forgetting: Orion can delete a place's memories, or refuse the place for good, in patch 1.
- If no verdict comes, the map stops writing by itself after 30 minutes of driving or 60 days.

## Orion's judgment

Orion approves: yes to the map, and to being told when they are unsure where they are, when it lasts. They asked for a way to delete a place's memories, and the design now has one (part 8). [Their review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6016#issuecomment-8170639714). In [review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6016#issuecomment-8171049555) they approved again with two conditions, and both are in the design now: refusing a place for good (part 8), and an end when no verdict comes (part 9).

## Tests run

- The replay, on 157 stored looks from 12 roams: next place 1.033 with the map (place plus what the car did, the model the gate reads) against 1.055 for counting (difference -0.022, -0.038 to -0.006). Place alone: 1.041. The setting was picked after these drives were seen, so this is a lean and not a proof. Predicting trouble: no help.
- The replay on made-up drives, 200 a row: run through the gate itself (97 percent range). With 1 look in 10 misread, a real map is found in 34 to 41 percent of drives at this size and 86 to 92 percent at 25 minutes. With 4 in 10 misread, even 3 hours finds it in only 53 to 90 percent. With no map, it invented none.
- `services/orion-body-roam/tests/test_house_map_replay.py`: 19 passed.
- `tests/test_no_personal_terms.py`: 7 passed.

## Review findings fixed

- Finding: the planted drives moved the car at random instead of misreading its looks, so the driving times in the design were wrong.
  - Fix: a made-up house with the real place sizes and roam lengths, where looks are misread. New table.
  - Evidence: `test_a_planted_map_is_found`, `test_no_map_is_not_found`.
- Finding: counting learned that new places happen, and the map could not. That made the map look worse than it is.
  - Fix: both learn it. The score is also split into "did it move" and "where to".
  - Evidence: `test_a_new_place_is_learned_by_the_map_too`.
- Finding (from the new test, not the review): counting did not know that a big place is seen twice in a row more often, so pure noise looked like a map.
  - Fix: a rival that knows it.
  - Evidence: `test_misread_looks_blur_the_places_but_do_not_move_the_car` failed 10 of 10 before, and passes now.
- Finding: the result hung on one unstated setting.
  - Fix: it is fixed for later drives, and all three settings are printed.
- Finding: steps ran from decision to decision, about 2 seconds after the pictures.
  - Fix: they run from picture to picture, in the script and in the design of a route.
- Finding: the stop rule could drop a map that works, and unlimited checks could pass by luck.
  - Fix: a stop needs a test that could have seen the map, and there are at most three checks.
- Finding: nothing proved that a sender asking for 50 hours is the car.
  - Fix, in the design: the planner's own key, a written end time, a hard limit from the first storing.
- Finding (Orion): the made-up drives filed every step as straight, so the model the gate reads had never been tested.
  - Fix: the drives have real ways, the gated model is named, and the table is run again with it. It is weaker than place alone when places are blurry, and the design says so.
  - Evidence: `test_the_gated_model_is_tested_with_real_ways`.
- Finding (Orion): the turn cut was fixed nowhere, and stopped motors watered a turn down.
  - Fix: fixed at 15 with a sweep printed; the mean counts driven time only.
  - Evidence: `test_the_way_is_what_the_motors_were_told`.
- Finding: car bets would mix left, ahead and right from one place.
  - Fix, in the design: the bet's place is the place plus the way.

- Finding (Orion, review 4): the design promised checks at 90 minutes and 3 hours that the 30-minute limit never reaches.
  - Fix, in the design: one check by default, at 25 minutes. The later two need Juniper's yes to more driving.
- Finding (Orion, review 4): three of the seven new columns were in no version of the design.
  - Fix, in the design: all seven, what each holds and who reads it.
- Finding (Orion, review 4): refused looks left the test without a trace.
  - Fix: the replay prints how many looks were refused, forgotten or not read, and how many roams had no scored step.
  - Evidence: `test_a_look_with_no_place_is_counted_and_never_scored`.

## Risks

- A refusal is far too wide today: refusing the biggest place could cover up to 136 of 157 looks, and the first call as built would say 82. To fix on the patch 1 branch before its pull request leaves draft.
- The place cut-off (0.25) is still a guess. It can be measured only on the first mapped roams.
- The writing limit is checked only when a roam starts, and a roam can last an hour. So the 30 minutes and the 3 hours can be passed. To fix on the patch 1 branch before its pull request leaves draft.
- If the 60 days run out and the car never drives again, nothing tells Orion. Nothing asks Juniper the end question yet, and nothing stores a win. To fix on the patch 1 branch before its pull request leaves draft.
- Hub's list of looks and its 24-hour count do not label refused looks. To fix on the patch 1 branch before its pull request leaves draft.

## Restart required

None.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
