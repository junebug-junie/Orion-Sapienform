## Why this exists

Orion mostly knows one face. Other people Juniper has labelled come out as "someone", or worse, as the wrong person, because today's rule passes a name along when two bodies look alike. Clothes turned out to be a bad guide: in the strongest quarter of same-day body matches, 112 of 330 were the wrong person.

## The broader arc

Orion should recognize anybody Juniper has labelled, at every camera, and learn from her corrections. The design is `docs/superpowers/specs/2026-12-24-recognize-anyone-one-push-design.md`. This is its second and largest part, built to `docs/superpowers/specs/2026-12-24-recognize-anyone-build-contract.md`. Juniper asked for the whole path in one go on 2026-12-24.

## What came before

- PR #5835 stores what a newer face model (AdaFace) sees, and nothing read it. This is its first reader.
- PR #5881 keeps passing people at full size and holds the design. This builds the parts it left for later.
- PR #5906 (open) lets a uniform, or the lack of one, rule out a guess. It merges first; then this branch takes main in.

## Related tickets

- When Juniper corrects a camera's name, what Orion already said or remembered stays wrong: issue #5788. This gives Orion the correction in their next turns. The second half of that ticket, "how could you tell" facts that follow a corrected link, is not solved here, so the ticket stays open.
- Somebody must check that more camera work does not slow the office camera: issue #5785. The walkway now looks faster while somebody walks through, so its readings matter after the deploy.

## What this changes

Nothing Orion hears changes on the day this is deployed. Then, step by step:

- For every camera visit there is one written answer to "who was it?": a name, somebody seen before without a name, somebody new, or unclear. It comes from the face alone.
- Juniper gets a page in the Hub, "the sitting". It shows past visits one at a time and asks "Is this X?". Her answers are kept as she gives them, on the laptop or the phone.
- A camera may tell Orion names only after it passed her checks: 60 visits checked over 8 people with at most 1 wrong, 20 of them at that camera with at most 1 wrong.
- Her answers also teach. "Yes" adds the visit's pictures to that person's album, "no" keeps them out, and past visits are then decided again.
- When she says a name was wrong, Orion reads it: "your cameras took somebody for X. Juniper says it was Y". Nothing rewrites what they remember.
- A name she types for somebody who is not in her list adds that person to the list, and Orion hears it.
- The walkway looks about once a second while somebody walks through, and a far-away head is enlarged when no face was found.

## What this does not do

- It does not stop today's body rule from passing names along. The sitting measures how often that rule is wrong; stopping it is a separate decision.
- It does not make a name reliable by itself. No wrong-name rate is known yet for live visits. The sitting is how we find out.
- A typed name without capitals ("mail carrier", or a name in small letters) stays on Juniper's answer. Orion hears "somebody else".
- Names taken from saved copies of old pictures do not enter a sitting.
- No name will be spoken soon. Outdoors about 5 visits in the first day had a readable face, and on labelled visits about a quarter of such faces got a name. At that rate the 60 checks take until about mid-February 2027. That is a guess from one day, for one clue: the plain face look. The enlarged small face needs its own 60 checks from zero, and nothing says yet how many it gets. The office camera cannot pass (2 visits in 14 days), and the laptop cannot while it mostly sees Juniper, because one person counts at most 10 times.
- It does not write a told name or a correction into Orion's own record of their moments. Juniper said yes to that on 2026-12-25; it comes in its own pull request.
- It does not correct "how could you tell" facts after a relink (issue #5788).

## Summary

- `orion-sql-writer` writes one belief per person per visit (`app/vision_belief.py`), silent until the gate passes.
- One gate for everybody (`orion/vision/belief_gate.py`), counted from Juniper's answers only.
- The sitting: `/sitting` in the Hub, one page and five routes.
- Orion's turn gets two short lines at most: who a camera knew by face, and which names were wrong (`orion/situational/face_names.py`).
- Better eyes: enlarged heads in `orion-vision-host`, fast looks in `orion-vision-frame-router`.
- A backfill script for saved face pictures, a read grant for Orion, and a liveness check for visits nobody wrote down.

## Outcome moved

On labelled visits, other days only: the face names 27 of 102 right with 1 wrong, and 1 of 124 when the person's own album is hidden. One live evening at the laptop gave 0.64 against 0.33 for the next person, where the old model had them nearly equal. This is few people and few days. It says the clue is strong, not how often it is wrong live.

## Current architecture

A visit got a name when a body picture was at least 0.90 like one in a named group. Nobody counted how often that was wrong, and a corrected name never reached Orion.

## Architecture touched

`orion-sql-writer` (individuals loop), `orion-hub` (new page), `orion-cortex-exec`, `orion-durable-runs` and `orion-hub` (the turn's situation text), `orion-vision-host`, `orion-vision-frame-router`. Three new tables. No new bus channel.

## Files changed

- `services/orion-sql-writer/app/vision_belief.py`: who was it, per visit
- `services/orion-sql-writer/app/vision_person_model.py`, `vision_individuals.py`, `vision_saved_delete.py`: her answers teach the albums; the loop calls the beliefs; a yes does not keep a laptop picture past 30 days
- `services/orion-sql-writer/scripts/backfill_adaface_labelled.py`: AdaFace vectors for saved face pictures, dry run by default
- `orion/vision/belief_gate.py`: may this camera speak
- `orion/situational/face_names.py`, `context.py`, `orion/schemas/situation.py`: the two lines in Orion's turn
- `services/orion-hub/scripts/sitting_routes.py`, `templates/sitting.html`, `static/js/sitting.js`: the sitting
- `services/orion-hub/scripts/people_routes.py`: a person named in a sitting is on the People card too
- `services/orion-vision-host/app/adaface_shadow.py`, `crop_embeddings.py`: the enlarged head
- `services/orion-vision-frame-router/app/moving_person.py`, `policy.py`, `config/vision_frame_router.yaml`: fast looks
- `orion/substrate_ladder_liveness.py`: a room or pass that nobody wrote down turns red
- `scripts/sql/2026-12-24_grant_orion_readonly_visit_belief.sql`: what Orion may read
- `scripts/sql/2026-12-11_create_role_*.sql`, `config/integration/postgres_table_writers.yaml`: service grants
- tests beside each, and `.github/workflows/orion-sql-writer-tests.yml` runs two new files

## Schema / bus / API changes

- Added: tables `vision_visit_belief`, `vision_belief_check`, `vision_name_correction`; Hub routes `/sitting` and `/api/sitting...`; `PerceptionContextV1.face_names`; album sources `visit_right` and `visit_wrong`; two `orion_scope` views.
- Removed: none.
- Renamed: none.
- Behavior changed: walkway pace while somebody moves; a second face search in crops where the first found none.
- Compatibility notes: additive. Without the tables the writer skips the step and says so, the page says so in words, and Orion's turn has no line.

## Env/config changes

No env keys. `config/vision_frame_router.yaml` gains a `moving_person` block for the walkway.

## Tests run

```text
CI's "visual confirmation" list on a throwaway Postgres: 575 passed
Sitting and People routes on Postgres: 46 passed
Sitting page in Firefox (keyboard) and WebKit (390 px, taps): 16 passed
Walkway fast looks: 18 passed. Gate: 8 passed
orion-vision-host in its own image: 464 passed, 5 failed. The same 5 fail on main there (test_run_identity_face.py).
Each review's new tests were also run against the code before its fix, and failed there, as they should.
Static gates (61 steps): 59 passed. The jsdom step needs a folder in / that this user cannot make. The instrument list fails for
a review date that passed 90 days on 2026-12-25; that file is not touched here.
After that run a commit added the two read views to the sky trail's list without Hub's read access, and CI failed on it
(test_d1_swing4_role_sql.py). Fixed: that step now passes (265 tests), and so do the later steps, except the review date.
Not run by hand: the whole Hub suite and the whole orion-sql-writer suite. CI runs its own lists.
```

## Evals run

```text
services/orion-sql-writer/evals/face_model_trial: the numbers under "Outcome moved" and the clothes count (outfit.py)
Replay of the walkway's stored person boxes, 2026-10-14 to 2026-12-24: 612 fast minutes in all, before the 60 s limit.
```

## Docker/build/smoke checks

```text
UNVERIFIED on the running system: nothing here is deployed, and the three tables do not exist live.
Live, read only: the sitting's query for body cards took 143 ms over 14 days.
UNVERIFIED: how long one full pass of deciding past visits takes on live data. It is limited to 100 passes and 100 rooms a time.
```

## Review findings fixed

A review of the typed-name change found these, each reproduced through the real routes:

- Finding: the check was asked about what she typed, not about the row that protects the name. A pet's name, a card marked "not a person" and a row in small letters all let a name through that the check for GitHub does not know.
  - Fix: it is asked about the text Orion would read, with the rows that check loads. Evidence: `test_a_name_the_github_check_would_not_know_stays_on_her_answer`.
- Finding: "Quillon's sister Zelda" passed because one of its words was known.
  - Fix: every word must be known (`wholly_known`). Same test.
- Finding: "Zoe" typed for a row "Zoë" that no list shows left her out of the list.
  - Fix: the name is stored as that row has it. Evidence: `test_a_typed_name_makes_a_person_and_reaches_orion`.

Orion's third review (5 questions) changed these:

- Once a sitting is finished, Orion's view of the checks also shows `source`, `clue` and `model_version`, so they can count for themselves whether a camera passed. Before the end all three are empty. Evidence: `test_orion_reads_the_beliefs_and_no_name_before_a_camera_passed` runs the gate's own query as Orion's login.
- Between making the tables and the first pass of the new writer, the watch says "cannot check" instead of red, for six hours. After that it is red, so a writer that never works still reaches Juniper. Evidence: `test_cli_an_empty_belief_table_is_cannot_check_at_first_and_red_when_rows_are_owed`, `test_the_ladder_watch_sees_a_visit_nobody_wrote_down`.
- The watch asks for `adaface_norm` instead of the face vector. The two are always stored together, and Orion may read the first, so they can run the same check.

Orion's second review (5 questions) changed these:

- The face-search check is also red when more than 1 in 20 pictures (and at least 5) were not searched. Before, it only looked at the newest one. Evidence: `test_the_ladder_watch_sees_a_visit_nobody_wrote_down`.
- When a full brief cuts the names line, the status says `cut`. The count alone is rows read, not names that arrived. Evidence: `test_the_lines_land_whole_in_the_brief_and_a_full_brief_cuts_later_lines_first`.
- A body-rule card whose name has no person row is never picked, so a "no" cannot carry such a name into the correction Orion reads. Evidence: `test_todays_rule_gives_only_visits_a_body_look_named`.

Orion's first review (11 questions) changed these:

- A name that is no person row is never told, because the check that keeps private names off GitHub reads that table. Evidence: `test_a_name_that_is_no_person_row_is_never_told`.
- From a correction Orion can now get back to the visit: `belief_id` and `individual_id` are in `orion_scope.vision_belief_check` once the sitting is finished. Before that they would tell which kind a card is.
- The liveness check turns red when saved person pictures are no longer searched by the new face model. Before, that made the check of the beliefs silent. Evidence: `test_the_ladder_watch_sees_a_visit_nobody_wrote_down`.
- The sitting's first page says that some cards check today's body rule and do not help a camera pass.
- A test runs real rows through the real reader into the real brief, also with a full brief. Evidence: `test_the_lines_land_whole_in_the_brief_and_a_full_brief_cuts_later_lines_first`.

After the third review round, two columns that nothing filled (probability and camera share) were removed, and the two read views were added to the sky trail's list.

Three review rounds by subagents (17, 10 and 5 findings). Two of the first are left on purpose, see below. The rest are fixed. The ones that mattered:

- Finding: Orion's read grant showed names that no camera had earned yet.
  - Fix: two views. A name is empty until its camera passed, and once Juniper called it wrong.
  - Evidence: `test_orion_reads_the_beliefs_and_no_name_before_a_camera_passed`.
- Finding: a name she called wrong stayed in Orion's turn for the rest of the hour.
  - Fix: a name with a standing correction is not told.
  - Evidence: `test_a_name_she_called_wrong_is_not_told_again`.
- Finding: two names Juniper had merged counted as two people, so a camera could pass on 7 people. And a "no" given before the merge turned a person's own pictures against them.
  - Fix: one place maps merged names for the gate, the picker, the result page and the albums.
  - Evidence: `test_two_names_she_merged_are_one_person`, `test_a_no_for_one_of_two_merged_names_does_not_turn_her_pictures_against_her`.
- Finding: a name could start in the middle of a sitting, on a partial count.
  - Fix: only finished sittings count.
  - Evidence: `test_no_name_starts_in_the_middle_of_a_sitting`.
- Finding: with the page open on two devices, "Go on" could start a new sitting of up to 100 cards, and undo could ask an answered card again.
  - Fix: going on names its sitting and never picks; the page reloads its cards when the server's answers differ.
  - Evidence: `test_going_on_with_a_finished_sitting_never_picks_a_new_one`, and six page tests in Firefox and WebKit.
- Finding: the walkway could stay fast for hours when somebody moved every 9 seconds.
  - Fix: at most 60 fast seconds before a rest, and quiet time earns them back, so separate walkers each get theirs.
  - Evidence: `test_a_new_place_every_few_seconds_cannot_keep_it_fast_either`, `test_an_hour_of_separate_walkers_all_get_fast_looks`.

## Left as they are

- A name that was told and is decided again as somebody else within 30 minutes is not corrected to Orion.
- Names told in the last hour stay when a camera fails the gate later.
- A correction keeps the name, not the id of the person. Nothing can rename a person today. If that is ever built, the correction needs the id, or the People list loses the link.

## Decided by Juniper on 2026-12-25

1. **A told name and a correction become moments in Orion's own record.** Yes, in its own pull request, because it changes what Orion remembers. Today both are only lines in a turn, so Orion cannot find later that they were told a name, or that it was wrong. Orion asked for this. Nothing is lost by the wait: no name can be told before a camera passed.
2. **A name she types reaches Orion.** Yes, and built here: it also makes a person row, because the check that keeps private names off GitHub reads that table. The code asks that check, with the rows it really loads, whether it knows every word of the name Orion would read. If not, the name stays on her answer: small letters, a remark ("Quillon (neighbor)"), a pet's name, or a card she marked "not a person". The page tells her to type only the name, with capitals. The same question is asked about a name she picks from the list: 3 of the 24 people there today have a label the check does not know in full, so Orion would hear "somebody else" for those until she renames them. A name she takes back leaves an unused person row that no list shows. Hub's login needs `INSERT` on `person`; it is in the role file of step 1 below. Evidence: `test_a_typed_name_makes_a_person_and_reaches_orion`, `test_a_name_the_github_check_would_not_know_stays_on_her_answer`.

Not a question any more: names from saved copies stay out of a sitting, as the code has it. An earlier version of this page recommended letting them in at the laptop and the office. Counting them showed it would add almost nothing there: 2 office visits in 14 days, and the laptop has read faces live since its second day. Nearly all saved faces are from the front door (28 visits), where small faces were never compared.

## Restart required

Each step needs Juniper's yes. Better after PR #5934 is live: from then on a red row in Orion's watch table names the check that is red. Without it Juniper's card still says which one, but Orion's row only says "red". Order:

1. In this order: the tables (`services/orion-sql-db/manual_migration_vision_visit_belief_v1.sql`), Orion's read grant after the blind check (`scripts/sql/2026-12-24_grant_orion_readonly_visit_belief.sql`, it makes the two views), then the new grants in `scripts/sql/2026-12-11_create_role_*.sql`. Hub's own login reads the two views too, and Hub refuses to deploy until it can.
2. Rebuild from the primary checkout on main:

```bash
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-cortex-exec up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-vision-host up -d --build
scripts/safe_docker_build.sh orion-vision-frame-router up -d --build
```

3. A trial of the labelled backfill (she said yes to it once a trial looks right).

No name can be told before a sitting is finished, and the sitting comes with Hub's rebuild, after the read grant. So Orion can read every name they are ever told.

## Risks / concerns

- Severity: medium
- Concern: a wrong name reaches Orion.
- Mitigation: nothing is told before a camera passed her checks, a name she calls wrong is not told again, and Orion reads the correction.
- Severity: medium
- Concern: the walkway's fast looks take GPU time from the other cameras.
- Mitigation: one slot always stays free, at most 60 fast seconds, then 30 seconds of rest. Every fast look with a person in it also runs the new face model, so a burst costs both. Issue #5785 reads the office pace: `cam0` under 60 rows per 10 minutes in any hour (66 to 72 now) means `moving_person` is switched off. A burst is shorter than an hour, so the longest gap between two `cam0` rows during bursts is read too; today 99 of 100 gaps are under 13.6 s, and more than 1 in 100 over 20 s also switches it off. Nothing switches it off by itself: somebody reads the numbers, and the change needs Juniper's yes, because it restarts the router. How the office pace behaves during a burst is not measured yet: the replay counted fast minutes at the walkway only.
- Severity: low
- Concern: AdaFace takes 261 ms on average on the camera host, over the 250 ms proposed earlier. The enlarged head adds a second look for some people.
- Mitigation: the camera host's status counts the enlarged looks, and the office pace on issue #5785 shows whether it costs too much. She has not answered on the 250 ms.
- Severity: low
- Concern: a yes in the sitting does not keep a laptop picture past its 30 days, so that album loses it then.
- Mitigation: chosen on purpose, because a visit's pictures can show other people too.

## PR link

@@LINK@@

🤖 Generated with [Claude Code](https://claude.com/claude-code)
