## Why this exists

When someone walks past the walkway camera, Orion can be told the wrong person's name. In Juniper's first sitting, the walkway's names by body were right 0 times and wrong 18 times. The same sitting showed that one card can hold two people, and that too few different people get checked for any camera to pass.

## The broader arc

Orion should recognize anybody Juniper has labelled, and learn from her corrections. The design is `docs/superpowers/specs/2026-12-24-recognize-anyone-one-push-design.md`. This is meant as the last big building step. After it the arc needs her sittings, and different people passing the cameras.

## What came before

- PR #5913 (live since 2026-12-25) gave each camera visit a belief about who it was, and the sitting page where Juniper checks them.
- PR #5945 (live since 2026-12-25) keeps told names and her corrections as moments in Orion's own record. After her first sitting, 18 of 19 corrections became moments. The other name had never been told to Orion.

## Related tickets

- When Juniper corrects a camera's name, a "how could you tell" note about that visit stays with the wrong person: issue #5788. This is the last open part of that ticket. Fixes #5788

## What this changes

- **The walkway stops giving names by body.** Any camera does, once Juniper has checked at least 5 of its body names as wrong and those are more than 1 in 5. Today that is the walkway only. The front door had 6 right and 0 wrong, so it goes on.
- **A guess no longer teaches a face by itself.** A picture that joined a group after she named it counts only when its face looks like one of that person's other pictures.
- **She can say who is in each picture** when a card holds two people. The close-up of a face and the whole figure are now one picture.
- **"Who is this?" cards.** After the normal cards, a sitting shows up to 10 visits that no camera could name. Her answers teach faces, also of people nobody has checked yet.
- **Orion is told what she said on such a card.** The answer becomes one moment in Orion's own record (`who_told`). Orion asked for it in the review of this pull request, and Juniper said yes on 2026-12-29. It holds a name only when Orion may read it. An answer taken back rewrites the moment to say so.
- **"Look again"** on a finished sitting, for cards she could not tell. Those answers teach faces and correct Orion. They never change a camera's score, because she has seen the results by then.
- **"How could you tell" notes follow a correction** to the person the visit belongs to now.

## What this does not do

- It does not make a camera pass sooner by lowering the bar. That is still 60 checks, 8 people, 20 at that camera and at most 1 wrong.
- It does not change names the walkway gave before. Old visits keep them until she corrects them.
- A quiet camera does not start again by itself, also not after a new body model. That is on purpose: a new model has not shown it is better. Each check carries the name of the body rule it judged (`BODY_RULE`). Whoever changes the body model or its lines measures the new rule and gives it a new name and a start day (`BODY_RULE_SINCE`), and the count starts again. The sitting picks no visit from before that day. A test holds the name, the day and the lines together; a new body model has no such test.
- It does not change what Orion already remembers. It adds one new kind of moment (above). Orion reads the corrections and decides.
- It deploys nothing. UNVERIFIED on the running system.

## Summary

- `belief_gate.body_quiet` counts her answers. `vision_individuals.apply_batch` refuses the join where it happens, so no reader needed a patch.
- `vision_belief.build_album` finds her own pictures first and tests each late guess against those only. The order of rows does not matter.
- Three new tables: `vision_who_card`, `vision_picture_answer` and `vision_who_told`. All are additive, and the pull applies them.
- `vision_who_told` holds only what Orion may read. `orion-durable-runs` makes the moments from it.
- `person_record.follow_story_reasons` moves a story fact with its link, or takes it back when nobody is linked.

## Outcome moved

Measured on live data, read only, before any deploy:

| | Today | With this change |
|---|---|---|
| Walkway visits that get a name by the body, 15 days replayed | 133 | 0 |
| Walkway visits that get a name by a face, same days | 1 | 1 |
| New unnamed walkway groups, 15 days | 113 | 139 (about 2 more a day) |
| Usable album pictures | 1,354 | 1,327 (27 late guesses left out) |
| People with a usable album | 9 | 8 (one album was guesses only) |
| Past visits whose answer changes, 78 in 14 days | | 0 |

No extra "who is this?" questions in Hub's normal asks are expected: both daily caps were already full on every day of the last two weeks. The new "Who is this?" cards are something else. They have no daily cap: they come only inside a sitting Juniper starts, at most 10 each time. On 2026-12-29 at most 20 live visits fit them.

## Current architecture

A new visit that looked 0.90 alike by the body joined a named group and took its name. Every reader of that group then had the name. Every picture in the group was also a labelled picture of that person.

## Architecture touched

`orion/vision/belief_gate.py`, `services/orion-sql-writer` (matching, beliefs, albums, person record), `services/orion-hub` (sitting page, people page), `services/orion-durable-runs` and `orion/temporal_self` (the new moment), three database logins' rights, three CI jobs.

## Proposal-mode lines

- **What capability changes:** which names Orion hears from a camera, and what the face albums learn from.
- **Data touched:** writes `vision_who_card`, `vision_picture_answer`, `vision_belief_check`, `vision_name_correction`, `person` (typed names, as today), `person_fact` (moved or taken back, words unchanged), `vision_who_told`, and `temporal_self_event` (the new moment).
- **Privacy boundary:** `true_label` in `vision_who_card` and `vision_picture_answer` can hold a name Orion may not read. The logins Orion reads the database with (`orion_readonly`, `orion_durable_runs`, `orion_cortex_exec`) have no right on them. Two services do: `orion_hub` writes them, and `orion_sql_writer` reads them to build the albums. It puts a name in an album only when the check for public writes knows all of it (`wholly_known`).
- **Proving trace:** the writer's tick summary shows `body_quiet` with the walkway, `body_checks_read` with a number (24 or more; null means her checks could not be read) and `body_names_refused` above 0. A new walkway visit then has no name unless a face gave it one.
- **Dangerous failure:** Orion is told a wrong name, or that a right one was wrong. Tests cover both.
- **How to turn it off:** revert and deploy. The new tables can stay.

## Schema / bus / API changes

- Added: `vision_who_card`, `vision_picture_answer`, `vision_who_told`; the moment kind `who_told` in `TemporalSourceKind`; the answers `mixed` (with `pictures`) and `who` on `POST /api/sitting/checks/{check_id}/answer`; `body_quiet`, `body_checks_read`, `body_names_refused` and `beliefs_guesses_left_out` in the writer's tick summary.
- Removed: none. Renamed: none.
- Behavior changed: see "What this changes".
- Compatibility: the services work before the tables and before the rights are there. No bus channel and no env key changes.

## Env/config changes

None.

## Tests run

```text
Run by the lead on the combined branch, throwaway Postgres set up the way CI does it:
orion-sql-writer, the vision and person list of orion-sql-writer-tests.yml, plus test_vision_individuals.py: 653 passed, no skips
orion-hub: test_sitting_routes, test_people_routes, test_ask_names_pg, test_saved_pictures_routes: 84 passed; sitting.test.js: 7 passed
gate, blind registry, private names, role files, ladder watch: 153 passed; check_postgres_table_writers: ok
Run by the builder of the page, after its last change:
test_sitting_browser_smoke.py in Firefox and WebKit: 22 passed
Run by the reviewer: the real Hub routes write, the real writer code reads, every kind of answer: the right yes and no each time
The builders broke the code on purpose in 35 or more places; a test failed each time. One Hub case first failed on a type error only; broken again properly, it fails on the assertion.
```

The new moment, after the numbers above: Hub sitting and people 72 passed; all of orion-durable-runs 2,611 passed; the shared temporal self, understanding, situation and wants tests 1,573 passed; the browser test again 22 passed. The reviewer ran the real Hub routes into the real chronicle: no unreadable name got through, and one card never had two live moments.

No CI job ran `test_sitting_routes.py` or `test_sitting_browser_smoke.py` before. `orion-memory-episode-tests.yml` runs the first now, and `schedule-browser-smoke.yml` the second, in Firefox and WebKit.

Not run: the whole suites of Hub and orion-sql-writer. CI runs its own lists.

## Review findings fixed

A review by a subagent that wrote none of it, each finding reproduced, then checked again after the fixes:

- Finding: a "that was NOT them" note could move to a person it was never about.
  - Fix: such notes never move. Evidence: a test in `test_person_record_pg.py`.
- Finding: at a quiet camera, a refused picture could still get a second, different name by the body.
  - Fix: it can only join an unnamed group or start its own. Evidence: a test in `test_vision_body_match.py`.
- Finding: "Look again" came after the results, so an answer there could push a camera over the bar.
  - Fix: those answers teach faces and correct Orion, and the score stays. Evidence: a camera with 19 right and one late "yes" stays not passed.
- Finding: undoing one card made the walkway speak again.
  - Fix: body checks count without waiting for the sitting to end. Evidence: a test on `BODY_CHECKS_SQL`.
- Finding: tables without the read right stopped all beliefs and the person model.
  - Fix: the right is checked first. Evidence: a test with a login that lacks it.
- Finding: a note she removed during a pass could come back.
  - Fix: the write looks again. Evidence: a test that removes it in between.
- Found while the halves were joined: an answer for some pictures also labelled the ones she was not shown.
  - Fix: a card answered by picture teaches nothing about the others. Evidence: a test with a picture not shown.

## Restart required

Each step needs Juniper's yes. The pull applies the migration and the rights.

1. `orion-sql-writer`: the matching and the albums. Camera sightings wait while it restarts.
2. `orion-durable-runs`: the new moment. An earlier restart took about 17 minutes.
3. `orion-hub`: the sitting page.
4. `orion-thought` and `orion-mind`, last: they read the new kind.

The new kind sits in a shared schema, so the planner rebuilds 21 services for this pull request, not only these.

After the deploy:

- Unchecked visits of the last 14 days are decided again once, because the album version changes.
- The order of the services does not matter for Prime's catch-up. `orion-durable-runs` holds the new kind back from an `orion-mind` that does not say it knows it, and the moment stays unread until then.
- Juniper opens the last sitting, presses "Look again", and answers the front-door card that holds two people.

## Risks / concerns

- Severity: medium. Unnamed people on the walkway go up, and regulars there lose their name until a face shows. That is the honest state: the names were wrong.
- Severity: low. A late guess passes when it matches one of her pictures. Another person's picture did so 7 times in 1,372. The stricter rule took away two names she had marked right.
- Severity: low. The older album in `vision_person_model.py` still learns from late guesses. `visit_faces.py` reads it for the "who" text of office and laptop visits, which Orion reads. Not shown to have changed one. Not changed here.
- Severity: low. In a long visit, pictures she was not shown keep the group's name when she answers picture by picture.
- Severity: low. The album is read on every pass (about 0.5 s). Passes average 11 s.
- Severity: low. The ordinary "Undo my last answer" still works after the results are shown, as before this change, so that one card can be changed and counts.
- Severity: medium. On the walkway a face names almost nobody: 1 of the 598 pictures in the replay had the face vector the matcher uses. The albums use another one: all 69 pictures of the 20 visits that fit a "Who is this?" card have it, so those answers do teach. So the walkway will be nearly without names, not only without wrong ones.
- Severity: low. A "Who is this?" answer given while `orion-durable-runs` cannot read `vision_who_told` gets its moment once it can, up to 14 days later. After that it is lost for Orion's record.
- Severity: low. A told name does not reach Orion's standing picture of what is going on (`understanding/evidence.py`): a new kind stays out until a live row was read, as with `name_told` and `name_correction`. To allow all three is a later step.
- Severity: low. `chronology.experience_only.who_told` is a new exemption in `organs.yaml`: one point in time, no arc, like `name_correction`.
- Severity: low. A sitting that is not finished does not count for a camera's pass yet, but its body answers already count against body names. Both are on the careful side. Pressing "Can't tell" on what is left finishes it. There is no button to close one.
- Severity: low. A visit on an unanswered card is not decided again. Sittings do not expire: the page always goes on with the open one.
- Not checked: a real iPhone, and the services' own database logins.

## PR link

This pull request.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
