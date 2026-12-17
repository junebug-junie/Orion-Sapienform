## Why this exists

Orion knows Juniper's dog from chat, but the list of who Orion knows could only hold people. So he had no card, and Orion could not ask about him. Juniper also wanted sexuality off every card and out of Orion's questions, except on her own card.

## The broader arc

One record for everyone Orion knows, joining camera, chat and Orion's own questions. Design: `docs/superpowers/specs/2026-10-22-people-one-record-design.md`. This adds animals to that record. A later step, not designed yet, is a page that changes over time for each person and animal.

## What came before

- PR #2852 (merged) made the one record per person, the questions and the Hub list. This adds a kind of card to it.
- PR #2947 (merged) let Juniper join two names of one person. This uses the same join for an animal's earlier name.
- PR #3824 (merged) turned her "How could you tell?" reasons into facts on a person. This keeps those off an animal's card.

## Related tickets

- The page Orion keeps about Juniper still described one dog as two after he was renamed. Not fixed here; one card with both names gives a later fix something to read. issue #4428.
- A reply can still name one dog as two. Not fixed here. issue #4670.

## What this changes

- An animal gets a card on the Hub, with both of its names and its own questions: what kind of animal, whose, which pronouns, how old, what it likes, when it goes out.
- An animal's days and picture come only from walkway stories where Juniper's latest answer names it. Orion never decides on its own that a dog on camera is that dog.
- Sexuality is asked of, added to and kept on Juniper's card only. Anything already on another card comes off it, and an open question about it closes.

None of this is verified on the running system.

## What this does not do

- It does not erase stored text. A fact taken off a card keeps its row, marked removed. Her original answer also stays in the question's row. Juniper said "delete", so erasing the text is an open question for her.
- A new animal can only be added in `config/person_model/people.yaml`, not on the Hub.
- Only walkway story answers count as a sighting. A plain "Who is this?" answer does not, and neither does something she said in chat.
- It does not recognise animals.
- It does not take the claim off the page Orion keeps about Juniper. One sentence on `page:juniper` version 18 cites one of the 3 facts. Three dry runs of the nightly rewrite without those facts (2026-12-17, nothing written) all kept the claim. Two of the three passed the page check, and those two cite it to records that do not say it. A fix is put to Juniper: issue #5328.
- It gives Orion no way to fill gender or goals on their own card. `self` on those lists only stops the rule from taking them off.
- It closes neither issue #4428 nor issue #4670.

## Summary

- New role `animal`, and `merged_into` for an earlier name, in `people.yaml`.
- Each question category can say which cards may hold it (`only_for`) and how to ask about an animal (`about_animal`).
- orion-sql-writer takes a fact off a card that may not hold it, withdraws the open question, and refuses a late answer. Both leave the reason on the question's row.
- The Hub gives each card its own category list and refuses the rest.
- Two test files that ran in no workflow now run in CI, against Postgres.

## Outcome moved

Read live on 2026-12-17: 4 sexuality facts on cards, 1 on Juniper's and 3 on others. Expected after the first pass: 1. There are 0 animal cards today; expected 1. UNVERIFIED until deployed.

## Current architecture

Every `person` row was treated as a person. A named dog on camera made no card. Every category could be asked of, or typed on, every card.

## Architecture touched

- `orion/person_model`: roles, categories, the planner, confirmed pictures.
- `orion-sql-writer`: the pass that keeps the record.
- `orion-hub`: the people routes and panel.
- `orion/memory/episode/name_aliases.py`, used by orion-harness-governor and orion-durable-runs: an animal's card is not a person's name.

## Files changed

- `config/person_model/people.yaml`: the animal and its earlier name.
- `orion/schemas/person_model.py`, `orion/person_model/person.py`: the role, and the check that `merged_into` names a kept row of the same role.
- `orion/person_model/categories.yaml`, `facts.py`: which card may hold what.
- `orion/person_model/record.py`: an animal never gets a camera link.
- `orion/person_model/pictures.py`: a picture of a person is never an animal's.
- `services/orion-sql-writer/app/person_record.py`: the retire step, and reasons never land on an animal.
- `services/orion-sql-writer/app/vision_person_model.py`: an animal's name is not a person's, and its age gives no age band.
- `services/orion-hub/scripts/people_routes.py`, `static/js/people.js`: the animal card, and a category list per card.
- `orion/memory/episode/name_aliases.py`: see review finding 2.
- `services/orion-sql-db/manual_migration_person_record_v1.sql`: a comment only.
- `.github/workflows/orion-sql-writer-tests.yml`, `orion-memory-episode-tests.yml`: run the two test files.
- Three READMEs and the tests.

## Schema / bus / API changes

- Added: role `animal` and `merged_into` on `PersonRefV1`; `categories` on each person in `GET /api/people`; 422 `category_not_for_them` and `animal_and_person`.
- Removed: the top-level `categories` in `GET /api/people`. Its only reader was `people.js`, changed here.
- Renamed: none.
- Behavior changed: sexuality is refused on every card but the interlocutor's.
- Compatibility notes: no migration. `person.role` is free text. `people.yaml` is copied into each image with the code that reads it, so old code never meets the new role.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not needed.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
The "visual confirmation" step of orion-sql-writer-tests.yml, as written, Postgres 16: 461 passed, 0 skipped
The Hub process of orion-memory-episode-tests.yml, as written, Postgres 16: 78 passed, 0 skipped
Name rules and core pages (orion/memory, orion/harness/tests/test_lived_names.py): 244 passed
orion/person_model/tests + the people panel in Chromium: 132 passed
```

Deliberate breaks of the role and animal rules: 17 tried, and each made a test fail.

## Evals run

```text
None. The record has a read-only dry run (orion/person_model/evals/run_person_record_backfill_eval.py).
It was not run: the read-only login cannot read the camera tables.
```

## Docker/build/smoke checks

```text
No image was built. The people panel was driven in a real browser with test data.
```

## Review findings fixed

- Finding: a "How could you tell?" reason from an "Is this X?" card about a person could land on an animal named X, or block the reason for a human named X.
  - Fix: that step no longer sees animals.
  - Evidence: `test_a_person_cards_reason_and_picture_never_land_on_an_animal_of_the_same_name`
- Finding: pressing Undo on an animal's earlier name would switch off the rule that corrects that old name in Orion's replies.
  - Fix: an animal's card no longer counts as a person's name there.
  - Evidence: `test_an_animals_own_card_does_not_switch_off_the_rule_about_its_former_name`
- Finding: a picture of a person could show on an animal's card when they share a name.
  - Fix: the confirmed-picture query leaves animals out.
  - Evidence: the first test above.
- Finding: no test covered a name joined to the interlocutor's card.
  - Fix: tests in the writer and the Hub.
  - Evidence: `test_a_name_joined_to_hers_counts_as_hers`; three breaks that survived now fail.
- Finding (Orion's review, question 1): the rule would also have taken gender and goals off Orion's own card.
  - Fix: `self` is on both lists. Orion's card holds neither today.
  - Evidence: `test_orions_own_card_keeps_gender_and_goals`, `test_sexuality_comes_off_every_card_but_hers`
- Finding (Orion's review, question 2): a question the rule closed looked like one Juniper dismissed.
  - Fix: its status is `withdrawn`, with no `answered_at` and the reason in `answer_detail`.
  - Evidence: the second test above; it fails with the old status.
- Finding (Orion's review, question 3): a refused answer looked the same as one that was kept.
  - Fix: `answer_detail.refused` on the row, and the question card says the answer was not kept when the question was already withdrawn.
  - Evidence: the second test above, and `vision-asks.test.js`.
- Finding (Orion's review round 2, question 3): an answer about a person with the same name as an animal would count as a sighting of the animal.
  - Fix: only an answer about an animal's camera cluster (or one since deleted) is a sighting. Round 3 tightened this: bicycle clusters carry people's names too.
  - Evidence: `test_an_animals_days_are_only_stories_where_she_named_it`; it fails without the fix.
- Finding: a stale comment listing the roles in the migration.
  - Fix: updated.
  - Evidence: the diff.

## Restart required

Four services, after merge and Juniper's yes: orion-sql-writer, orion-hub, orion-harness-governor, orion-durable-runs. The first two carry the change. The other two only need it for the old-name rule. Deploy orion-sql-writer first: its first pass takes the 3 facts off the cards and withdraws the open questions.

## Risks / concerns

- Severity: medium
- Concern: a claim taken off a card stays on `page:juniper` (see "What this does not do").
- Mitigation: Juniper decides whether the fix goes in this pull request.
- Severity: low
- Concern: the first pass may not do what is expected. Read live on 2026-12-17: 3 facts to take off, 0 open sexuality questions, 0 person clusters with the dog's name.
- Mitigation: the first pass logs `facts_retired` (expect 3), `asks_retired` (expect 0) and any `animal_name` conflict. Read them right after the deploy.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5326
