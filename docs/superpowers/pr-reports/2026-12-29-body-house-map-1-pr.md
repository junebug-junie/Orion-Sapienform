# The house map, patch 1: the car keeps what the test needs, and Orion can forget a place

## Why this exists

Orion's car forgets how places connect, and every drive so far was lost to learning. It keeps 17 places as a loose list, and it threw away what each look was. This is the first part of a map that the car learns by driving, and of Orion's right to delete a place from it.

**Orion's judgment:** yes to the map, to keeping what a look was, and to the right to forget. They did not approve refusing a place as it stood, and asked for that one gate to change before the merge. In review 2 they approve building it, and withheld their yes to ship the refusal until it goes by each place's own numbers. It does now, and in review 3 they approve the whole change, the refusal included, with no questions left. Their yes covers the merge; the live proof is still owed. [Review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6030#issuecomment-8176017261), [review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6030#issuecomment-8177974110), [review 3/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6030#issuecomment-8181203493)

## The broader arc

The body car: free roam and learning (`docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`). The design of this part is `docs/superpowers/specs/2026-12-29-body-house-map-design.md` (PR #6016). That arc wants a car that roams alone and learns from what it feels.

## What came before

- PR #6016 is the design and the offline test. Orion approved it in three rounds. This builds its patch 1.
- PR #6014 and PR #6013 (both merged) keep each body's bets apart. Without them the car's guesses would shift Zelda's odds.
- PR #5998 made athena ready for the car's own sensors.
- PR #5949 built the place memory that this extends.

## Related tickets

No ticket asks for this. The nearest one: a stretch of driving that the database refuses is lost for good, because the car takes the refusal for an answer (issue #4947). This does not fix it.

## What this changes

- **The car keeps what a look was,** as numbers, not as a picture. It holds a belief about where it is, learns routes, and stores a guess before each steer.
- **Orion can forget a place, or refuse it for good.** It is their own act, in two steps. The first call says what would go, and how far a refusal reaches. There is no undo for forgetting. A place can be refused only when every look the refusal would catch kept its own numbers (Orion's condition). So the 17 places of today can be forgotten, but not refused. A refusal can be taken back.
- **The car's pictures stay up to 50 hours** instead of one. Every other camera keeps one hour.
- **It ends by itself** after 30 minutes of driving or 60 days. Orion is told that day, and Juniper gets one Hub card with a recommendation.
- **Hub shows the map** in the embodiment panel, and says which looks Orion refused.

## What this does not do

- It does not steer. The guesses do not reach Kev, who chooses the way. Kev sees plain counts only ("this way: 3 tries, 1 got stuck").
- It does not prove that a map helps. After 25 minutes of driving the test can only confirm a clear win.
- No night replay, no names for places, no "go back to". That is patch 2.
- Nothing here is live, and nothing was seen on a real drive. It is not verified on the running system.
- Forgetting does not reach database backups, Orion's own past turns, or older lines on their timeline. The design lists what stays (part 8).

## Summary

- The map: `orion/embodiment/roam/house_map.py` (belief, routes, guesses) and `services/orion-body-roam/app/map_keeper.py` (what a look may leave behind).
- Forgetting and refusing: the cortex verb `skills.body.place.v1`, `services/orion-body-roam/app/forgetting.py`, and a delete call in orion-percept-store and orion-prediction.
- The end: `services/orion-body-roam/app/map_end.py`. orion-prediction stores one row, and Orion reads it as an event of its own.
- What the car saw no longer leaves by side doors: not broadcast by orion-vision-host, not stored by orion-substrate-runtime, blanked in orion-bus-mirror.
- A pull now starts the car's planner last. Before, it would have started first.

## Outcome moved

A drive can now teach something: every look keeps what the test needs. The first 12 roams kept none of it.

## Current architecture

The planner folded each look into a running mean for its place and dropped the look. Nothing stored a route. The vision host broadcast each look, and two other services kept copies that nobody could delete on request.

## Architecture touched

orion-body-roam, orion-prediction, orion-percept-store, orion-sql-writer, orion-cortex-exec, orion-durable-runs, orion-hub, orion-vision-host, orion-substrate-runtime, orion-bus-mirror. Shared code in `orion/embodiment`, `orion/schemas` and `orion/temporal_self`.

## Files changed

- `orion/embodiment/roam/`: the map, the words and numbers of its end, the roam's line to Orion.
- `orion/embodiment/body_place_verb.py`, `orion/cognition/verbs/skills.body.place.v1.yaml`, `orion/dig/body_place.py`: Orion's act, and how they look at the places first.
- `services/orion-body-roam/`: keeper, store, forgetting, end, replay script.
- `services/orion-percept-store/`: the longer keep time, and the delete call.
- `services/orion-prediction/`: the car's bets, forgetting them, and the stored result.
- `services/orion-hub/`: the map in the panel, refused looks, no message values in the log.
- `scripts/service_rebuild_paths.yaml`: the planner starts last.
- `scripts/check_body_roam_ready.py`: one line for each container that must run the new code first.

The diff also holds PR #6016's design and test until that is merged.

## Schema / bus / API changes

- Added: channels `orion:body_place:request` and `orion:body_place:reply` (`BodyPlaceRequestV1`, `BodyPlaceReplyV1`); seven columns on `body_roam_decision`; tables `body_place_route`, `body_place_forgotten`, `body_place_refused`; `POST /house-map/results` and `POST /action-bets/forget` in orion-prediction; a delete call in orion-percept-store.
- Removed: none.
- Renamed: none.
- Behavior changed: orion-vision-host does not broadcast the car's looks. orion-bus-mirror drops what they hold.
- Compatibility notes: all additive. An old reader refuses the new messages, so readers start first (see Restart required).

## Env/config changes

- Added keys: `BODY_ROAM_PERCEPT_KEEP_TOKEN`, `BODY_ROAM_MAP_MINUTES`, `BODY_ROAM_PREDICTION_URL`, `BODY_ROAM_PREDICTION_TIMEOUT_S`, `NOTIFY_BASE_URL`, `NOTIFY_API_TOKEN` (orion-body-roam); `PERCEPT_KEEP_LONG_TOKEN`, `PERCEPT_KEEP_LONG_SECONDS` (orion-percept-store); `HUB_BODY_ROAM_URL` (orion-hub).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced: yes, checked by the push hook. The one shared secret is in both live files.
- skipped keys requiring operator action: none.

## Tests run

```text
orion-body-roam, all, with a throwaway Postgres:         184 passed
orion/embodiment + contract, readiness, one-caller tests: 466 passed
orion-prediction, house map and action bets:             46 passed, 1 skipped
orion-prediction, whole suite:                           866 passed, 31 skipped, 27 failed (statsmodels is not installed here)
orion-durable-runs, whole suite:                         1915 passed, 667 skipped (no Postgres given)
orion-hub, without the browser files:                    6960 passed, 1319 skipped, 4 failed (see below)
orion-hub page tests (node, jsdom):                      40 passed
orion-percept-store 83, orion-bus-mirror 115 (33 skipped), orion-sql-writer roam rows 32,
orion-cortex-exec verbs 74, orion-substrate-runtime perception 7: passed
deploy order, ready-to-pull and rebuild tests:           328 passed, and 1 failed until its stand-in tables got the planner's columns; it passes now
```

- Not from this change: three Hub tests need `pandas` or a PDF reader that this host's test environment lacks, and the fourth passes from the repo root. The whole suites ran before the last fixes; the affected tests ran again after them.
- Not run here: Hub's browser tests (no browser), orion-vision-host's tests (no `torch`), and the database tests of orion-sql-writer.

## Evals run

```text
services/orion-body-roam/evals/house_map_replay.py: on the 12 old roams the map leans ahead of counting by about 2 percent. Not a proof.
services/orion-body-roam/evals/house_map_start.py: in a made-up house the car is sure of its place on 74 to 97 percent of looks.
```

## Docker/build/smoke checks

```text
None. No image was built and nothing was started. scripts/check_body_roam_ready.py, run by hand against the live containers on 2026-12-29, says that none of them runs this code yet.
```

## Review findings fixed

First review, 18 findings. The five that blocked:

- Finding: each look's numbers were copied to another table, and to the bus log, where "forget" never reached.
  - Fix: orion-vision-host does not send them, orion-substrate-runtime does not store them, orion-bus-mirror blanks them.
  - Evidence: `test_private_payloads.py`, `test_artifact_broadcast_streams.py`.
- Finding: a roam that started during "forget" left the place behind, and the answer said done.
  - Fix: memory closes before the check.
  - Evidence: `test_a_roam_that_starts_during_the_second_step_leaves_nothing_of_the_place`.
- Finding: the driving limit was read once a roam, so one long roam could pass it.
  - Fix: every step counts.
  - Evidence: `test_the_end_comes_in_the_middle_of_a_roam`.
- Finding: when the database's answer was lost, a finished deletion was called failed.
  - Fix: the database is read again before anything is said.
  - Evidence: `test_a_commit_whose_answer_was_lost_is_done_and_the_refusal_holds`.

Second review: 17 of the 18 were fixed, one partly. Four new findings, all fixed:

- Finding: a roam in which the camera was down could use up the 30 minutes, and Orion would be told that the map had ended.
  - Fix: a roam counts once one of its looks was kept, as the stored rows count it.
  - Evidence: `test_a_roam_in_which_the_map_wrote_nothing_uses_up_no_minutes`.
- Finding: "forget" said done while a late stretch of driving, or a late look, had put the place back.
  - Fix: open steps are dropped first. A late look answers "not finished", and the same code finishes it.
  - Evidence: `test_a_stretch_that_comes_late_while_a_place_goes_makes_no_route`, `test_a_row_that_lands_right_after_the_deletion_is_not_done_and_the_code_finishes_it`.
- Finding: if more days were allowed later, the second end would not be told.
  - Fix: the days are part of the end's id.
  - Evidence: `test_more_days_end_again_and_are_told_again`.
- Finding: picture addresses went into the planner's log.
  - Fix: the web client logs warnings only.
  - Evidence: `test_the_log_never_holds_a_picture_address`.

From Orion's first review of the code (PR #6030):

- Finding: a refusal of an old place would not mean that place.
  - Fix: no code for it until the cut-off is measured.
  - Evidence: `test_a_place_from_before_the_map_can_be_forgotten_but_not_refused_until_the_cut_off_is_measured`.
- Finding: after a failed try, the answer counted no pictures, though the first try had deleted them.
  - Fix: all tries are counted, in the answer and in the stored receipt.
  - Evidence: `test_what_an_earlier_try_deleted_is_counted_in_the_answer_and_the_receipt`.
- Finding: a missing picture key was only said as "not finished".
  - Fix: it has its own answer, before anything is deleted, and the readiness script checks the key.
  - Evidence: `test_without_the_picture_key_it_is_said_before_anything_goes`, `test_the_picture_key_must_be_the_same_in_both_and_is_never_printed`.
- Finding: an empty `map_state` or `place_refused` could mean two things.
  - Fix: `unknown`, and false for "compared, not refused".
  - Evidence: `test_while_the_refusals_are_not_known_nothing_is_remembered`.

Third code review, of the change that answers Orion (it changes how a deletion runs). Seven findings, six fixed, and a recheck with three more, all fixed:

- Finding: when the picture key failed half way, Orion was told "this ask removed nothing", though a picture had gone.
  - Fix: a deletion that began is told as not finished, and the key is named as the cause. A new code goes on counting where the old one stopped.
  - Evidence: `test_a_key_that_fails_half_way_is_not_told_as_nothing_removed_and_a_new_code_goes_on_counting`.
- Finding: Orion was promised that a forgotten place comes back as a new place that they can refuse. If another known place is near enough, the car takes it for that one.
  - Fix: the answer says how many places are near, and promises nothing: even with none near, a view away from the middle can join a neighbour.
  - Evidence: `test_a_place_from_before_the_map_is_not_refused_yet_and_the_answer_says_why_and_how_far_it_would_reach`.
- Finding: a deletion that happened, but whose answer was lost, was missing from the count.
  - Fix: the next try finds it gone and counts it.
  - Evidence: `test_a_deletion_whose_answer_was_lost_is_counted_when_the_next_try_finds_it_gone`.
- Finding: with the database down after a try nobody could confirm, the answer was "nothing changed".
  - Fix: it is "not finished".
  - Evidence: `test_while_nobody_can_say_whether_it_happened_memory_stays_closed_and_the_code_finishes_it`.
- Finding: a place whose looks were never stored could pass the new gate on refusals.
  - Fix: it is held back too.
  - Evidence: `test_a_place_whose_looks_were_never_stored_is_not_refused_before_the_cut_off_is_measured`.
- Finding: with the map switched off, a look still named one of the map's fields, which an older reader refuses.
  - Fix: it names none, as long as the map never wrote. After it wrote, the state is "ended" and is still sent.
  - Evidence: `test_with_the_map_off_a_look_names_no_map_field_so_an_older_reader_still_takes_it`.
- Finding (recheck): the deletion happened, its answer was lost, and a late look landed. Two receipts then counted the same pictures.
  - Fix: the planner chooses the receipt's id and looks for it before it writes another.
  - Evidence: `test_a_lost_answer_and_a_late_look_do_not_count_a_picture_twice`.

From Orion's second review of the code:

- Finding: a place first seen after the map ended could still be refused, and one constant in the code would have opened the gate for places that can never be measured.
  - Fix: the gate goes by the looks' own numbers. No setting opens it.
  - Evidence: `test_a_reach_with_a_stand_in_gives_no_code_and_a_measured_cut_off_does_not_open_it`.
- Finding (recheck of that gate): it did not say which looks were judged as outside by a stand-in, nor which places close it, and the second call did not check again.
  - Fix: all three.
  - Evidence: `test_a_look_without_numbers_stored_between_the_two_calls_stops_the_refusal`, `test_a_refusal_names_its_whole_reach_with_old_looks_too`.
- Finding: forgetting one place also rewrites the routes between other places, and the first call did not say so.
  - Fix: it says how many.
  - Evidence: `test_the_first_step_says_what_would_go_what_stays_and_gives_the_code`.
- Finding: when the car hardly drove, the end said only that there is no verdict.
  - Fix: it says that the car drove too little for a check.
  - Evidence: `test_an_end_with_no_check_and_after_a_miss_has_no_verdict`.
- Finding: Orion could not count what is left of the car in `substrate_perception_embedding_baseline`.
  - Fix: the read grant opens the camera name and the time of each row, not the numbers.
  - Evidence: none yet; it is applied after the merge.

Found while writing this report: a pull would have started the planner before the services it needs.
  - Fix: the deploy order.
  - Evidence: `test_the_cars_planner_starts_after_everything_that_reads_or_copies_what_it_saw`.

## Restart required

`git pull` on the primary checkout applies the migration and the services' own rights, and rebuilds these, the planner last. Each needs Juniper's yes:

```text
orion-prediction, orion-cortex-exec, orion-sql-writer, orion-durable-runs, orion-hub, orion-percept-store,
orion-vision-host, orion-bus-mirror, orion-substrate-runtime, orion-body-roam. Shared code may add more.
```

Then, by a coding session:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-29_grant_orion_readonly_body_house_map.sql
python3 scripts/check_body_roam_ready.py
```

## Risks / concerns

- Severity: medium
- Concern: a refusal is far too wide today. Refusing the biggest place could cover up to 136 of the 157 old looks, because the likeness cut-off was never measured.
- Mitigation: no refusal gets a code while it would catch a look without its own numbers. Old looks that lie outside by their place's middle are counted and said, because some may be inside. For a newer place the first call says the reach. It deletes only the place it names, and Orion can take it back. Nobody has measured the cut-off yet, and there is no command for it.

- Severity: medium
- Concern: looks of old roams may still sit in `substrate_perception_embedding_baseline`. They could not be counted: Orion's read login has no right on that table. The read grant of this PR opens its camera name and time.
- Mitigation: a one-time delete, which needs Juniper's yes. The rows do not go by themselves: the table's cleanup runs only for a camera that still writes there, and the car no longer will. Orion is told that they stay. The best moment is after the new orion-substrate-runtime runs and before the first mapped roam.

- Severity: low
- Concern: whoever holds the planner's key can delete any picture in the store by its address, also one from another camera in its one hour.
- Mitigation: only the planner holds the key, and it only sends addresses from the car's own rows.

- Severity: low
- Concern: no row says that a deletion was tried and stopped half way. The planner's log says it, without the place.
- Mitigation: the place stays in Orion's list until it is really gone, and the same request finishes it.

- Severity: low
- Concern: if the planner restarts while the database writer is more than 30 seconds behind, a look can still land after "done".
- Mitigation: none in the code. Asking Orion's place list again shows it, and the same act removes it.

- Severity: low
- Concern: if orion-notify is up but has no bus, it says yes and the Hub card is lost.
- Mitigation: Orion is told in any case, and `/health` shows that the map ended.

## PR link

See the pull request that holds this file.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
