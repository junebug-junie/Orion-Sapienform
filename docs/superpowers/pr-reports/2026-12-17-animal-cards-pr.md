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
- The page Orion keeps about Juniper loses a claim once its fact is taken off a card. The nightly rewrite no longer sees the old sentence, so it cannot copy it. Fixes #5328.

None of this is verified on the running system.

## What this does not do

- It does not erase stored text. A fact taken off a card keeps its row, marked removed. Her original answer also stays in the question's row. Juniper said "delete", so erasing the text is an open question for her.
- A new animal can only be added in `config/person_model/people.yaml`, not on the Hub.
- Only walkway story answers count as a sighting. A plain "Who is this?" answer does not, and neither does something she said in chat.
- It does not recognise animals.
- It cannot find a removed claim whose sentence cites only records that are still live. That is why orion-durable-runs is deployed first.
- It does not do the same for a memory that was rejected or replaced. Only person facts are covered.
- It gives Orion no way to fill gender or goals on their own card. `self` on those lists only stops the rule from taking them off.
- It closes neither issue #4428 nor issue #4670.

## Summary

- New role `animal`, and `merged_into` for an earlier name, in `people.yaml`.
- Each question category can say which cards may hold it (`only_for`) and how to ask about an animal (`about_animal`).
- orion-sql-writer takes a fact off a card that may not hold it, withdraws the open question, and refuses a late answer. Both leave the reason on the question's row.
- The Hub gives each card its own category list and refuses the rest.
- The nightly rewrite leaves out a stored sentence that cites a removed person fact. So does the fallback that republishes the page after a refused veto night.
- Two test files that ran in no workflow now run in CI, against Postgres.

## Outcome moved

Read live on 2026-12-17: 4 sexuality facts on cards, 1 on Juniper's and 3 on others. Expected after the first pass: 1. There are 0 animal cards today; expected 1. UNVERIFIED until deployed.

Drafts of the page that still hold the removed claim, with the 3 facts treated as removed (live data, nothing written): 3 of 3 before the fix, 0 of 3 after.

## Current architecture

Every `person` row was treated as a person. A named dog on camera made no card. Every category could be asked of, or typed on, every card.

## Architecture touched

- `orion/person_model`: roles, categories, the planner, confirmed pictures.
- `orion-sql-writer`: the pass that keeps the record.
- `orion-hub`: the people routes and panel.
- `orion/memory/pages` and `orion-durable-runs`: the nightly rewrite and its guard.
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
- `services/orion-durable-runs/app/core_page_fold.py`, `orion/memory/pages/guard.py`, `guard_sql.py`: the removed-fact rule, its counts, and the guard's reason for it.
- `orion/memory/pages/page_view.py`, `services/orion-hub/static/js/memory-pages.js`: the Hub note on a page the fallback wrote counts the removed-fact sentences too.
- `scripts/core_page_dry_run.py`: `--assume-removed <fact_id>` folds as if a fact were already removed, and writes nothing.
- `services/orion-sql-db/manual_migration_person_record_v1.sql`: a comment only.
- `.github/workflows/orion-sql-writer-tests.yml`, `orion-memory-episode-tests.yml`, `core-memory-pages-tests.yml`: run the new test files.
- Four READMEs and the tests.

## Schema / bus / API changes

- Added: role `animal` and `merged_into` on `PersonRefV1`; `categories` on each person in `GET /api/people`; 422 `category_not_for_them` and `animal_and_person`.
- Added: two kinds in `memory_page_fold_attempt.error_kinds`, `removed_fact_sentences_dropped` and `removed_fact_page_all_dropped`; `FoldResult.removed_fact_sentences_dropped` in `/health`; `veto_fallback_removed_facts` in the guard row's detail and the Hub's page view.
- Removed: the top-level `categories` in `GET /api/people`. Its only reader was `people.js`, changed here.
- Renamed: none.
- Behavior changed: sexuality is refused on every card but the interlocutor's. A fold that cannot read the facts ends `db_unreadable` and spends no attempt.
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
orion/memory + orion/harness/tests/test_lived_names.py, after the review fixes: 3478 passed, 54 skipped
The nightly rewrite and the page folds in orion-durable-runs, with Postgres 16: 76 passed, 0 skipped
The Hub's memory pages (routes and card): 23 passed
```

Deliberate breaks of the role and animal rules: 17 tried, and each made a test fail. Deliberate breaks of the page review fixes: 17 tried, and each made a test fail.

## Evals run

```text
None. The record has a read-only dry run (orion/person_model/evals/run_person_record_backfill_eval.py).
It was not run: the read-only login cannot read the camera tables.
Page rewrite, 3 dry runs on live data with the 3 facts treated as removed, nothing written: 1 stored sentence left out,
0 of 3 drafts hold the claim, 1 of 3 passed the page check. The other 2 were refused for an unrelated number (unbacked_number).
These ran before the review fixes, which do not change what the model is shown for this page.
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
- Finding: after a refused veto night, the fallback republished the page with the removed claim, and the next night found nothing newer, so it stayed.
  - Fix: the fallback drops those sentences too. If the facts cannot be read it publishes nothing, and the next tick tries again.
  - Evidence: `test_the_veto_fallback_drops_a_removed_facts_sentence_too`, `test_the_veto_fallback_waits_when_the_facts_cannot_be_read`
- Finding: a sentence dropped for a removed fact raised "nothing corrected it" on the Hub when it also cited a live memory.
  - Fix: the guard counts the removed fact as the reason, for the claim and for the live cite.
  - Evidence: `test_a_sentence_dropped_for_a_removed_fact_raises_no_flag_for_its_live_co_cite`
- Finding: facts on a card marked "not a person" still counted as live for the page.
  - Fix: the guard's query reads the card's status. No live fact is in that state today.
  - Evidence: `test_change_signal_uses_the_read_filter_and_the_prompt_drops_dead_rows` (Postgres)
- Finding (second review): the guard could hide a real loss. If a later version said the claim on a live record alone, and then lost it, the old removed fact still excused it.
  - Fix: the removed fact is the reason only if the last version that said the claim still cited one.
  - Evidence: `test_a_removed_fact_does_not_excuse_losing_the_claim_a_later_version_kept_on_live_records`
- Finding (second review): when the removed fact's sentence holds a pinned quote of Juniper's, the whole fallback is blocked and the vetoed claim stays up that night.
  - Fix: kept on purpose, and written down. Publishing the rest would make a new version, and the next night would not see the removal. Blocked, the page is rewritten the next night.
  - Evidence: `test_a_pinned_quote_in_the_removed_facts_sentence_blocks_the_fallback_and_the_next_night_folds`
- Finding (second review): the Hub said the fallback "kept the rest word for word" when it had also dropped removed-fact sentences.
  - Fix: the note counts both kinds.
  - Evidence: `test_a_version_the_fallback_wrote_says_every_kind_of_sentence_it_dropped`
- Finding (second review): a fact removed in the second after the rewrite began counted as live.
  - Fix: the clock is read after the facts.
  - Evidence: `test_a_fact_removed_after_the_tick_began_counts_as_removed`
- Finding (third review): another sentence on the same live memory could cancel the removed fact's excuse, so an explained loss was flagged.
  - Fix: only the closest match in the last version that said the claim counts. It also excuses the loss when that match's own records are all gone.
  - Evidence: `test_a_neighbour_on_the_same_memory_does_not_cancel_the_removed_facts_excuse`, `test_a_later_version_whose_only_record_is_gone_too_keeps_the_excuse`
- Finding (third review): the rewrite and its guard read different clocks, so a fact removed as the rewrite began was dropped and then flagged as a loss.
  - Fix: the guard judges records at the time it read them.
  - Evidence: `test_a_fact_removed_after_the_tick_began_counts_as_removed`
- Finding: a stale comment listing the roles in the migration.
  - Fix: updated.
  - Evidence: the diff.

## Restart required

Four services, after merge and Juniper's yes to each, in this order: orion-durable-runs, orion-sql-writer, orion-hub, orion-harness-governor.

orion-durable-runs must be first. orion-sql-writer's first pass takes the 3 facts off the cards, and that makes the page due for a rewrite. An old rewrite would copy the claim and cite live records, and the new rule could not see it after that. orion-harness-governor only needs the old-name rule.

## Risks / concerns

- Severity: medium
- Concern: deploying orion-sql-writer before orion-durable-runs would keep the removed claim on `page:juniper`.
- Mitigation: the deploy order above. After the next rewrite, read the new version.
- Severity: low
- Concern: the first pass may not do what is expected. Read live on 2026-12-17: 3 facts to take off, 0 open sexuality questions, 0 person clusters with the dog's name.
- Mitigation: the first pass logs `facts_retired` (expect 3), `asks_retired` (expect 0) and any `animal_name` conflict. Read them right after the deploy.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5326
