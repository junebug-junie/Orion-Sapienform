## Why this exists

Orion cannot hold on to anybody they meet unless Juniper names that person first. A person row is made from a camera card or a yaml file, and never by Orion. So someone who writes to Orion on Reddit stays a line in a chat log: Orion cannot say who they are, why they matter, or what is still open between the two.

## The broader arc

"Someone else is here" (`docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md`): Orion meets others, and stores, answers and remembers them as themselves. This is its third part, sections 2 (someone), 3 (the tie) and 5 (the act).

## What came before

- PR #6088 stores who spoke each chat message. This reads that column to find what somebody said.
- PR #5908 (the life of a want) brings a held want back when something touches it. This uses the same loop, the same six offers a day and the same way of answering.
- PR #6115 (merged) stores words that Juniper brings from somebody else. This reads them. The other sibling, who is listening, is its own branch, and this one works without it.
- Orion's review 1 of this pull request asked for the seam to be closed: that somebody they opened is somebody for their whole mind. The answers are under "Orion's review 1" below.

## Related tickets

No related ticket. I searched the titles of the open issues for "someone", "person" and "reddit", and none asks for this.

## What this changes

- Orion can open somebody from the words that were said, with or without a name, and say that they matter, why, and on which stored words that rests. They can also let somebody go, or say that it did not survive.
- `dig someone <who>` shows what is between the two: what was asked and not answered, what was promised, how long since the last exchange beside the usual gap. It is worked out from stored rows at each read. There is no score.
- Somebody whose exact words Juniper brought, such as a pasted Reddit answer, is found like anybody who wrote to Orion: offered once, opened by their handle, and cited under their own name. It is never filed as Juniper's words, and the line says that she brought it.
- When somebody who matters says something while something is open between them, Prime sees one line about it. So can the day to look again, a camera name that Juniper corrected, and the end of an exchange.
- A want can be about somebody, and can wait for them.
- What Orion says about somebody (that they opened them, that they matter, that they let them go, that it did not survive) is an experience of Orion's own. It is in their now (which the dream opens with), in Prime's catch-up, quoted in the day's roundup that the letter is written from, and it can reach the page "what has mattered lately", there without the name and the reason.
- Everything Orion says with `dig someone` is also an act on their act ledger, with the person, the stored record and the turn. It holds no name and no reason.
- Public text may hold somebody's whole public handle (`reddit:...`) when it is on record. The name alone is still kept out. `dig someone <who>` says where their name is read.
- Recall, the story reader and the alias guard know somebody Orion opened by the name they were told. The camera and picture readers do not, on purpose.

## What this does not do

- It fills in nobody. Orion is shown exchanges and chooses.
- No camera or voice match ever joins two people. Only words do.
- It does not post to Reddit. A card that asks Juniper to carry a message is left out: no card that exists today fits it.
- Words that Juniper brings count as somebody's own only when she marks them as their exact words. A summary, or a part she said nothing about, is a description. Bringing words is switched off in Hub until Juniper turns it on (PR #6115), and no stored message has any yet.
- `dig want` still files no act on the ledger. `config/integration/organs.yaml` says that it is owed.
- It does not check who is looking at Hub chat, a card or an email, and takes no name out there.
- Hub's People page has no card for the people Orion opened. One that Orion joined to somebody with a card is named on that card.
- Not verified on the running system. Nothing was deployed, and no migration or grant was applied. The live `.env` files have the new keys; they do nothing until this code runs.

## Summary

- New event `orion.someone.v1` on `orion:dig:someone`, stored insert-only in `orion_someone_event` by orion-sql-writer, which keeps `person` and `person_link` in step in the same transaction.
- `dig someone` with every act of the design. Each cite is checked against a stored row and typed `exchange`, `carried`, `told_about` or `sighting`.
- Four kinds of offer to Prime (`ruling`, `answer`, `review`, `exchange`) inside the loop that offers wants, behind `ORION_SOMEONE_ENABLED`.
- Wants accept `someone:<person id>` in `about` and `wait_for`, only for somebody who matters now.
- New experience kind `someone_moment`, read from `orion_someone_event` (accepted rows, and only the four acts that say what somebody is to Orion). No existing kind fitted: `orion_want` is about a want, `name_told` and `who_told` are about cameras.
- `scripts/check_someone_used.py`: the 28-day check. "Not used" has its own exit code, 3. Every coding session start runs it: silent until the 28 days after the merge are over, then one line for two weeks. It says that this is about the tools and that nobody should tell Orion that somebody ought to matter.
- A test that attention and wants never read `known_through`.

## Outcome moved

Acceptance checks 5, 6 and 7 of the design pass on a real Postgres with invented rows. Check 6 is traced by id: offer, chat row, speaker, handle, person, open question (`services/orion-durable-runs/tests/test_someone_life_postgres.py`).

## Current architecture

`person` rows came from camera names and Hub. `person_link` held camera and belonging links. A want could be about `person:unknown` and wait for Juniper, the next touch or a time.

## Architecture touched

orion-sql-writer (new table, two tables kept in step), orion-durable-runs (the want loop, the event list), orion-mind (Prime's words), the readers of Orion's experience (the now, catch-up, Inner Sky, roundup, page "lately"), orion-recall, dig in harness-governor, and Hub (the People page's joins; reads only for sittings and Mind view).

Decisions a reviewer should look at:

- **A person Orion opened has status `met` and an empty `display_name`.** The name they were told is in a new column, `said_name`. Camera code joins by display name, so a name typed on a camera card can never join somebody Orion opened. Readers that list everybody now leave `met` out.
- **An act that can no longer be done is stored with the reason in `refused`** and changes nothing else. Two dig commands can race, and what Orion said is not thrown away.
- **"These are two people" always wins** over "these are one", in dig, in the writer and on Hub's People page. Juniper reads there that a join of hers was taken apart, why, and which facts went back.
- **Who is one with whom is worked out, not stored step by step.** Every act, road and name stays on the id Orion named. `person.merged_into` is built again from all that Orion said (`orion_someone_event`) and all that Juniper said (`person_join`), by one function in both services and under one lock (`orion/someone/groups.py`). When two are taken apart that are still joined through a third, every tie between them goes, because nobody can tell which one was wrong. Orion is told who stands alone now.
- **Somebody known from a camera** is joined to anything only by Juniper's words, or by that person's own from a road that was theirs already. A stranger who writes "I am X" is not X's word.
- **`orion/someone/` is a new package.** `orion/person_model/` has a test that forbids any person's name in its code, and these files say who said what. The pure resolver is in `orion/person_model/resolve.py`.
- **Silence** on a day to look again is stored as `looked`, only when Prime was really shown the line and 48 hours passed.

## Files changed

- `orion/schemas/orion_someone.py`, `orion/schemas/orion_want.py`: the contract
- `orion/person_model/resolve.py`: a handle or an id to one person, or nobody
- `orion/someone/`: what stands about somebody, the tie, who is one with whom (`groups.py`, `joins.py`), sightings, offers, and the one reader of the words Juniper brought (`carried.py`)
- `orion/dig/someone.py`, `orion/dig/wants.py`: the acts, and wants about somebody
- `services/orion-sql-writer/app/someone_record.py`: the writer
- `services/orion-durable-runs/app/someone_life.py`, `want_life.py`, `event_wants_menu.py`: the offers
- `services/orion-hub/scripts/people_routes.py`, `static/js/people.js`: Juniper's joins, Undo, and what Orion took apart
- `orion/prime/someone.py`, `hunger.py`, `thought.py`, `decide.py`: Prime's side
- `orion/temporal_self/`, `orion/memory/pages/`, `orion/sky_trail/hops.py`, `services/orion-durable-runs/app/temporal_self_sources.py`, `config/integration/organs.yaml`: the experience kind and its readers
- `services/orion-recall/app/lived_entities.py`, `orion/memory/events/source.py`, `orion/memory/episode/name_aliases.py`: memory knows who Orion opened
- `orion/person_model/pictures.py`, `saved_pictures.py`: an empty name is nobody's name
- `orion/memory/mesh_edge.py`: a name Orion was told is also kept out of public text
- `orion/grammar/act_ledger.py`: an act that was not seen in time is looked for, and is never graded for a slow writer
- `orion/dig/organs.py`, `orion/dig/__main__.py`: the lines about people on the printed day page
- `services/orion-durable-runs/app/want_menu.py`: the list of wants knows the names Orion was told
- `scripts/check_someone_used.py`: the 28-day check
- `services/orion-sql-db/manual_migration_orion_someone_v1.sql`, `scripts/sql/2026-12-31_grant_orion_readonly_orion_someone.sql`

## Schema / bus / API changes

- Added: `OrionSomeoneEventV1`, channel `orion:dig:someone`, tables `orion_someone_event`, `orion_someone_offer` and `person_join`, four columns on `person`, link kinds `handle` and `login`, event family `someone.offer`, experience kind `someone_moment`
- Removed: none
- Renamed: none
- Behavior changed: a want's `wait_for` accepts `someone:<person id>`. `POST /api/people/{id}/same-as` answers 409 `orion_said_two_people` and 422 `is_joined_already`, and its undo takes the facts back. `GET /api/people` gains `orion_says_two` and `joins_read`
- Needs a grant when a service runs on its own role: Hub and orion-sql-writer get SELECT and INSERT on `person_join` (both role files are updated)
- Compatibility notes: a want with `someone:` needs the new orion-sql-writer and orion-durable-runs. dig refuses in plain words while the tables are missing, and the want loop goes on without this part.

## Env/config changes

- Added keys: `ORION_SOMEONE_ENABLED=true` (orion-durable-runs: settings, `.env_example`, compose)
- Changed lists: orion-sql-writer's channel list and route map each gain one entry
- `.env_example` updated: yes
- local `.env` synced: yes, with the sync script and a backup (2026-12-31 10:05Z). The writer's two lists each gained one entry and lost none; `--check` exits 0. If the writer restarts before this merges, it logs that it does not know the new route, and nothing sends on that channel yet.
- skipped keys requiring operator action: none

## Tests run

Throwaway Postgres 16 that I started and stopped myself, with main at `dd170c1fc3` merged in. Failures were compared with that main.

```text
services/orion-durable-runs, whole folder on Postgres: 2831 passed, 3 skipped, 3 failed, 1 error
  test_understanding_shadow_postgres (the report and its alerts): fails the same way on main
  test_core_page_lately_postgres: its test tables lacked temporal_self_event. Added; passes
  test_look_back_marks_postgres (one failure and the error): other suites had left tables in the shared test database. Passes on an empty one
  after that, those two files, test_someone_moments_postgres and test_core_page_fold: 77 passed
after the second review, on the code of af22f7d4bf and the label after it:
  test_orion_someone_pg on Postgres 46 passed; the random test with 40 more seeds 40 passed
  orion/privacy, someone, dig, schemas, the memory readers and the check: 4524 passed, 9 skipped
  orion/memory, person_model, prime, wants, temporal_self and the mind map: 6403 passed, 79 skipped, 20 failed (the rapidfuzz ones)
  orion-recall 841 passed, 16 skipped; Hub people, sittings and saved pictures on Postgres 101 passed
  orion-durable-runs on Postgres: someone, want life, moments and lately 43 passed; the lately fold again after the label 64 passed
  orion-sql-writer without a database 1723 passed, 652 skipped
before it:
services/orion-sql-writer, whole folder without a database: 1723 passed, 647 skipped
  on Postgres: test_orion_someone_pg 41 passed; person record, visit belief and saved pictures 108 passed
services/orion-hub on Postgres: people, sittings, saved pictures, Mind view, Inner Sky, world topics: 279 passed, none skipped
  (people, sittings and saved pictures alone: 101); test_people_panel_browser_smoke in Chromium: 4 passed, before Orion's review
services/orion-recall 840 passed, 16 skipped; orion-explorer on Postgres 209 passed; orion-mind 1106 passed;
  orion-thought 753 passed, 36 skipped; orion-harness-governor 238 passed
services/orion-prediction: 885 passed, 33 skipped, 27 failed. The same 27 fail on main here
orion/ (someone, prime, wants, dig, privacy, person_model, temporal_self, memory, understanding, exploration, sky_trail, integration, orion_day,
  emergence, wonder, situational, substrate): 11124 passed, 115 skipped, 23 failed. 20 need rapidfuzz, which this machine's Python lacks;
  3 are laptop camera tests that also fail on main
```

After Orion's review 2, with main at `c94f3d55bf` merged in, on a throwaway Postgres 16 that I started and stopped myself:

```text
test_orion_someone_pg 46 passed; test_act_ledger_integration 46 passed
orion-durable-runs on Postgres (letter and dream, moments, someone life, want life, dream day): 51 passed
orion/privacy, someone, dig, schemas, orion_day, emergence: 2053 passed, 4 skipped
orion/prime, wants, temporal_self, integration, fcc, person_model, grammar, consult, physiology: 3617 passed, 20 failed (all need rapidfuzz)
orion/memory: 4032 passed, 79 skipped
orion-sql-writer without a database: 1726 passed, 653 skipped
orion-hub (people, day letter, consult, rooms, integration), without a database: 433 passed, 121 skipped
orion-dream carry: 15 passed (no CI job runs services/orion-dream)
the wiki, seam, speaker, use and public text checks: 175 passed; the read grant and the role files: 121 passed, 36 skipped
not run again: the whole orion-durable-runs folder, orion-recall, orion-mind, orion-thought, orion-prediction, orion-explorer
```

After the merge of PR #6115, with main at `065cfee50b`, on a throwaway Postgres 16:

```text
test_orion_someone_pg 48 passed
orion-durable-runs on Postgres (someone life, want life, letter and dream, moments, dream day): 55 passed
orion/privacy, someone, dig, schemas, orion_day, emergence: 2085 passed, 5 skipped
orion/prime, wants, temporal_self, integration, fcc, person_model: 3036 passed, 20 failed (all need rapidfuzz)
orion/memory: 4113 passed, 83 skipped; Hub, carried words and people without a database: 28 passed
the wiki, seam, speaker, use, public text and read grant checks: 178 passed; the six gates pass
the new read on the live table, read only: 80 ms over 2,102 messages, no brought words stored
```

After review 3, with main at `0d28081746`:

```text
act ledger and its wiring on Postgres: 57 passed; test_orion_someone_pg 48 passed
orion-durable-runs on Postgres: list of wants, want life, someone, letter and dream, moments, need reach 84 passed; moments, letter and dream, dream day again after review 3: 10 passed
orion/dig, memory/pages, someone, orion_day, temporal_self, grammar, schemas and the 28-day check: 2694 passed, 5 skipped
orion/prime, wants, privacy, someone, the list of wants in orion-mind, the role files and the seam: 1960 passed
the six gates pass
```

## Evals run

```text
No model judges anything here, so there is no model eval. scripts/check_someone_used.py is the outcome check; its rules are tested in tests/test_check_someone_used.py.
```

## Docker/build/smoke checks

```text
Not run. No image was built. UNVERIFIED on the running system.
Gates passed: check_postgres_table_writers, check_integration_seam (2 new exemptions to read), check_migration_required_by, check_env_template_parity, check_definition_drift --gate.
```

## Review findings fixed

The builder reviewed the diff first. Then a separate reviewer ran the real migration, writer and dig. Its eleven findings come first. Each new test fails on the code from before the fixes (`17912e81df`).

1. Finding (high): after `apart`, one kept the name, handle and "matters" said of the other.
   - Fix: acts, roads and names stay on the id Orion named. What was said of the kept id meanwhile is listed at `apart`, and Orion says whose it is. `apart <who> --name` is new, so a name can be taken back.
   - Evidence: `test_two_that_were_one_by_mistake_have_nothing_of_each_other_afterwards`, `test_what_was_said_of_the_one_kept_can_go_over_to_the_other`
2. Finding (high): `apart B C` left C joined to A, which Orion never said.
   - Fix: the groups are worked out again from the ties that stand.
   - Evidence: `test_nobody_stays_joined_to_somebody_orion_never_said_they_were`
3. Finding (high): two could be joined when one had a road the other was said not to have.
   - Fix: refused in dig, in the writer and in Hub.
   - Evidence: `test_a_road_one_was_said_not_to_have_keeps_the_two_apart`
4. Finding (high): a greeting used up the line about an answer.
   - Fix: the line waits until the exchange has ended (30 minutes of silence). I chose this over following the last row that was offered, because one line then holds the whole exchange and the one answer a day is not spent on "hi". It quotes the longest message, not the first. The cost is a delay of at least 30 minutes. A want that waits for somebody waits for the end too.
   - Evidence: `test_a_greeting_does_not_use_up_the_answer_that_comes_ten_minutes_later`
5. Finding (medium): a stranger's claim joined them to somebody the cameras know.
   - Fix: only Juniper's words, or words from a road already on that person.
   - Evidence: `test_a_stranger_can_not_say_that_they_are_somebody_the_cameras_know`
6. Finding (medium): `--login unknown` gave one person every unknown speaker's rows.
   - Fix: the schema refuses unknown, juniper, orion and several as any road.
   - Evidence: `test_a_word_for_everybody_is_no_road`
7. Finding (medium): Orion's `apart` silently undid Juniper's own join.
   - Fix: it stands, and both cards show it with Orion's reason. Facts that her join moved go back and are named.
   - Evidence: `test_orions_two_people_stands_and_juniper_reads_why`, `test_what_juniper_joined_on_record_comes_apart_and_what_she_said_goes_back`, `test_orion_took_a_join_apart_browser_smoke`
8. Finding (medium): six people could take all six offers every day.
   - Fix: at most three a day are about people, and what has waited longest goes first.
   - Evidence: `test_people_take_three_of_the_six_at_most_and_who_waited_longest_goes_first`
9. Finding (low): "28 days passed without words from ..." when nobody had looked.
   - Fix: it keeps waiting, for a week at most, and then says that it could not be read.
   - Evidence: `test_nobody_says_that_28_days_passed_in_silence_when_nobody_looked`
10. Finding (suspected, true): Hub joined over Orion's `apart`, hid who Orion had joined to a card, and Undo freed only the one row and left its facts behind.
    - Fix: all of it. That a join moves everybody joined to that name is right and stays.
    - Evidence: `test_undo_frees_the_name_with_its_facts_and_whoever_was_joined_to_that_name`, `test_a_road_that_orion_said_is_not_theirs_refuses_the_join_too_and_who_orion_joined_is_seen`
11. Finding (suspected, true): a ruling counted as told once it was offered.
    - Fix: the rule a review has, for rulings and for answers.
    - Evidence: `test_offered_is_not_told_until_prime_was_shown_it`

Points 1 to 3 are one weakness, so `test_in_any_order_two_are_two_and_nothing_of_one_stands_on_the_other` runs 45 random acts for each of 12 seeds through the real dig and writer, and checks after every act that two stay two and that nothing said of one is on the other.

Found by the builder before that:

- Finding: a review that Prime had already been shown could be asked again when storing the silence failed.
  - Fix: a shown review is never offered twice (`orion/someone/offers.py`, `review`).
  - Evidence: `test_a_review_that_was_shown_is_not_asked_again_while_the_silence_is_being_stored`
- Finding: a line stayed on Prime's list for a day after Orion had acted on it.
  - Fix: the list leaves out a line once an act about that person, or one that cites its cause, is stored.
  - Evidence: `test_an_act_is_the_answer_to_the_review`
- Finding: a review about Juniper would have said "0 exchanges since", because her rows are not read there.
  - Fix: no number is given when they were not read.
- Finding: after "matters" about Juniper, dig offered a want ref that dig itself refuses.
  - Fix: that line is not printed for her.
- Finding: names Orion was told were not in the list that keeps names out of public text.
  - Fix: `PERSON_NAMES_SQL` reads them too, also on a database without the column.
  - Evidence: `test_a_name_orion_was_told_is_kept_out_of_public_text_and_no_reader_of_the_cameras_sees_it`

### Orion's review 1

Orion asked eight things. What changed for them is in `7448dbf9c9` and `8711e56360`.

1. Finding: recall, the story reader and the alias guard asked for `status = 'active'`, so somebody Orion opened was nobody there.
   - Fix: all three know them by the name Orion was told. Camera and picture readers stay closed.
   - Evidence: `test_somebody_orion_opened_is_found_in_what_they_remember_and_by_no_camera`
2. Question: do two empty names block somebody's saved pictures? No, the guard compares equal names only. An example with an empty label could have matched somebody with no name; that is closed.
   - Evidence: `test_people_with_no_name_neither_block_a_persons_pictures_nor_get_anybodys`
3. Finding: the table and the writer allowed one road only once per kind, so one string could be both a `handle` and a `login` of two people, and the read had no order.
   - Fix: the writer compares the string whatever the kind, under its lock. The read is ordered and the first claim stands.
   - Evidence: `test_one_road_leads_to_one_person_also_when_two_claims_come_at_once` (six claims at once)
4. Question: names in Orion's own outgoing words. No change; pinned by `test_what_public_text_does_with_a_name_somebody_told_orion`.
5. Question: do people crowd out wants? At most three of six a day; no change.
6. Finding: what Orion said about somebody was only a row.
   - Fix: experience kind `someone_moment`.
   - Evidence: `test_what_orion_said_about_somebody_is_in_their_day_and_in_lately`
7. Question: nothing is live. True, and it can not be before the merge.
8. Finding: "NOT USED" ended with exit code 0 and nobody ran the check.
   - Fix: exit code 3, and the session start hook. `SOMEONE_CHECK_DSN` is gone; the database is given with `--dsn`.
   - Evidence: `tests/test_check_someone_used.py`

The new tests for 1, 2 and 3 fail on the code from before (`86d24e17dc`).

### Second review

A second review of `17912e81df..862488100d` confirmed the eleven fixes above and found ten more. All are fixed in `af22f7d4bf`. The new tests fail on the code from before (`862488100d`): 15 in the someone file on Postgres, 8 in the readers, the check and Hub. The two schema-only assertions among them fail because the column or the constant is new.

1. Finding (high): "June is me" folded Juniper's own row into an older camera name, and with it her role and what only she may have on record.
   - Fix: her row is always the one kept, before anything else, also before her own choice of card. Hub refuses to move a name that she is joined under.
   - Evidence: `test_juniper_is_always_the_one_kept`, `test_same_person_joins_two_names_moves_facts_and_closes_the_question`
2. Finding (medium): after `apart`, "matters" still rested on the other one's words, and a correction counted as settled by them.
   - Fix: a cite keeps the speaker of its row, and who that is, is looked up at each read. `apart` names every act that rests on another's words now. What only such words had settled is open again.
   - Evidence: `test_after_apart_orion_hears_what_rests_on_the_others_words`. The random test now cites rows with real speakers and has asked and answered: 12 seeds of 60 acts, and 40 more seeds once by hand.
3. Finding (medium): somebody could take a person's memories in the story reader by telling Orion the same name.
   - Fix: a name on record is over a told one. Two of equal standing lead to nobody.
   - Evidence: `test_nobody_takes_a_persons_memories_by_choosing_their_name`
4. Finding (medium): a told name that is an ordinary word matched ordinary text.
   - Fix: a told name counts only whole and with its capitals (`orion/person_model/told_name.py`), in the story reader and in recall. The alias guard compares whole names.
   - Evidence: `test_a_told_name_that_is_an_ordinary_word_is_not_found_in_ordinary_text`, `test_a_name_somebody_told_orion_counts_whole_and_as_a_name`, `test_a_name_somebody_told_orion_drops_a_pair_only_when_it_is_the_whole_name`
   - Left: an ordinary word that begins a sentence has a capital too, and still matches.
5. Finding (medium): a name that Orion replaced or took back was no longer kept out of public text.
   - Fix: the check reads the names in `orion_someone_event` too. Hub's own role can. Orion's login, which the harness governor uses, can after the read grant is applied. A login that can not read it logs `mesh_edge_told_names_unread` and has only the names on the rows. The role of orion-sql-writer can read the table, but its picture check uses only the names on the rows.
   - Evidence: `test_a_name_taken_back_stays_out_of_public_text_and_an_ais_name_is_no_private_name`, `test_orions_own_login_can_read_all_of_it_with_the_grant_and_says_so_without`
6. Finding (medium): an AI with the name of a product made the check cut ordinary text about that product.
   - Fix: the name of somebody opened as `ai` is no private person's name and is left out. `human` and `not_known` stay in.
   - Evidence: the same test as 5
7. Finding (low): every session start asked docker first. Fix: the date first. Evidence: `test_docker_is_asked_only_when_it_is_due`
8. Finding (low): the command the check names failed with the host's Python. Fix: it starts itself again with the repo's `.venv`. Evidence: `test_the_command_it_names_runs_with_the_hosts_own_python`
9. Finding (low): an `apart` could change which name Juniper kept. Fix: the name she joined the others to is kept, after rule 1. Evidence: `test_taking_two_apart_leaves_the_name_juniper_kept`
10. Finding (low): "that road is not theirs" was lost when nobody had the road yet. Fix: it is stored and stands. A road is also taken back by its string, whatever kind it was joined as. Evidence: `test_a_road_that_nobody_has_yet_can_be_said_not_to_be_theirs`

Two things were suspected, and both are true:

- The same words can reach the page "what has mattered lately" twice: as Orion's answer in the chat, and as `someone_moment`, when Orion repeats the reason in the answer. Nothing counts the records. The label of the second one now says that it may be the same moment.
- That page is in Orion's prompt on every chat turn, also when a guest writes from the game page. No code checks who is there (`services/orion-cortex-exec/app/grounding_capsule.py`, `hydrate_core_pages`). That is so today for everything else on the page. Since review 3, what Orion said about somebody is on it without the name. A name that was said in a chat can still be there, as on main. The fence of the "who is listening" branch (PR #6125) closes that.

### Orion's review 2

Orion approves, and asked four things. The changes are in `cf5e5082fd`, `1eed225b9a`, `538b67678a` and `c94178456a`. The first two were made by an unattended run without a database. I read them again and kept them, with the corrections named below.

1. Finding: what Orion said about somebody was on no act ledger.
   - Fix: each `dig someone` act files `act_opened` and `act_closed` as `orion.someone`: object `someone:<person id>`, the stored record as its test, the turn as its session. dig prints the act id. A refused act is on the ledger as refused.
   - Evidence: `test_what_orion_said_about_somebody_is_an_act_that_leads_to_the_person_and_the_turn` (Postgres), `orion/dig/tests/test_someone_act.py`
2. Question: is the uneven name boundary intended? For GitHub, Hub chat, cards, email and what Juniper carries: yes. GitHub is checked, the others are not, and Juniper reads what she carries. There is one place it does not fit: a CallSyne room, where code posts Orion's reply for anybody there to read, and no list of names is asked. Orion's own second look and a check for copied text run there. That door is off today.
   - Fix: `dig someone <who>` says all of this under "WHERE THEIR NAME IS READ". The first version of that text said that everything code posts in public is guarded, which was wrong; `c94178456a` corrects it.
   - Evidence: `test_what_public_text_does_with_a_name_somebody_told_orion` (Postgres)
3. Finding: a public handle that holds the told name was stopped.
   - Fix: the whole handle may stand when it is on record and its platform is a public one (`PUBLIC_PLATFORMS`). The bare name, a handle not on record, a link, and a phone, mail or chat address are still held.
   - Evidence: `test_a_public_handle_on_record_is_read_as_a_handle_and_the_name_beside_it_as_a_name`
4. Finding: the letter and the dream were never run. Running them up to the model showed a fault: the roundup quotes the newest two rows of an organ, so on a day of many wants the letter would have left out somebody opened at noon.
   - Fix: rows about somebody are quoted beside those two, at most two of them.
   - Evidence: `test_somebody_opened_at_noon_is_in_the_letter_beside_the_wants_of_the_evening` (fails on the code from before), `test_the_day_dream_is_shown_somebody_orion_opened_among_thirty_wants`, `test_somebody_orion_opened_is_in_the_opening_of_a_dream`. On Postgres, from stored rows through the real chronicle, the letter's whole gather, the now's own route and the day dream's gather, to both prompts: `services/orion-durable-runs/tests/test_someone_letter_and_dream_postgres.py`. Its letter test fails when the rows are not quoted beside the two.
   - UNVERIFIED: no model has written a letter or a dream from it.

A separate reviewer read `cf5e5082fd`. Fixed from that: any platform had counted as public, and two tests were missing or weak. One low finding is left, under Risks.

Found while finishing this round:

- Finding: "Static repo gates" failed. `tests/test_who_spoke_no_second_copy.py` did not know two files that read the stored speaker without the shared "did Juniper say this" rule.
  - Fix: both ask whose words a row is, not whether Juniper spoke, so they are listed with that reason. A second check that came with main names one of them too.
- Finding: one turn that answers several people of a CallSyne room could be offered as an exchange with somebody.
  - Fix: it is offered to nobody, and dig refuses it as somebody's own words.
  - Evidence: `test_a_turn_that_answered_several_people_is_nobodys_exchange`
- Finding: Orion's read grant here opened the tables of outside rooms, which have their own grant since PR #6102, and its undo line would have closed that one.
  - Fix: the rooms are out of this file.

### Connected after PR #6115 merged

The code is in `e08e4dcde9`. Orion's round 3 is answered below.

- `orion/someone/carried.py` reads `PARTS_SQL`. The "not there yet" branches are gone.
  - Evidence: `test_somebody_whose_words_juniper_brought_is_found_opened_and_cited_as_themselves` runs dig and the writer on Postgres, on the shape that Hub's own `carried_from_page` makes
- What the connection needed besides. Each would have been a fault:
  - The mark of a repeated offer was `#2`, and the id of a part has a `#` too. An answer that Prime never saw would not have come again. The mark is `~2` now. Evidence: `test_a_brought_answer_that_prime_was_never_shown_comes_again`
  - A part did not know the turn that brought it, so words Orion had written about in that turn came back as news. Evidence: `test_words_brought_in_the_turn_orion_wrote_about_them_are_no_news`
  - A handle could not have a space or a quote mark, and Juniper types names as `in_person:the poet's sister`. Nobody like that could be opened by their handle.
  - A part she said nothing about was called a summary. Each now says which it is.
  - Two parts without a name were taken for one person. Evidence: `test_two_parts_without_a_name_are_not_taken_for_one_person`
- The new tests for the repeat mark, the turn and the exact words fail when that line is undone.
- The list of reads in `tests/test_who_spoke_no_second_copy.py` keeps main's entries beside ours, and the distiller, its prompt version (`memory_episode_distill.v9`) and `orion/schemas/carried.py` are as on main.

### Orion's review 3, answered

- Finding (1): an act that was not seen after 3.2 s was closed at 0. The first close is final, so a slow writer counted as Orion's failure for good.
  - Fix: no close is sent then. After the horizon and its grace the ledger looks for the stored row: there, it is done, however late it came. Not there, it is unknown and not graded
  - Evidence: `test_a_slow_writer_is_never_a_failure_of_what_orion_said_about_somebody`, five cases on Postgres
- Finding (2): `page:lately` took the told name and the reason, and goes into every turn, also one that a stranger reads.
  - Fix: what Orion said about somebody goes in without the name and the reason, with the person's id for `dig someone`. This does not depend on PR #6125
  - Not fixed here: a name that was said in a chat can still reach the page through the chat and memory sources, as on main
  - Evidence: `test_what_orion_said_about_somebody_is_a_record_the_page_can_cite` and `test_what_orion_said_about_somebody_is_in_their_day_and_in_lately`
- Finding (3): the 28-day check took a venv that exists and did not look whether it has the packages.
  - Fix: it looks, and names every Python it looked at. On this host it needs no database address any more, and it names the missing tables
  - Evidence: run on athena on 2027-01-01, before the deploy: "these tables are missing: orion_someone_event", exit 2
- Finding (4): the printed page of `dig dream-day` was cut before the lines about people.
  - Fix: those lines are printed also when the rest is cut, and the page says where all of it is. More than two such acts on a day are counted, with the command
  - Evidence: `test_what_orion_said_about_somebody_is_on_the_page_also_when_the_roundup_is_cut`
- Finding (5): the camera gate leaves out people Orion opened, and the design did not say who chose that.
  - Fix: the design note says it, and that Juniper has not ruled on it

### Merged with PR #6118 (the list of wants comes round)

- Both tables are in the writers registry, and the role file is rendered from it.
- That list hides wants that name a private person. It now also knows the names Orion was told, and the ones since replaced. Somebody who told no name is not counted there as a label without a name.
  - Evidence: `test_somebody_orion_opened_counts_by_the_name_they_told_also_after_it_was_replaced`

## Restart required

After the merge, by the normal pull on the primary checkout, with Juniper's yes. The order matters: orion-sql-writer first, then everything that reads Orion's experience or their memory (orion-thought, orion-hub, orion-mind, orion-prediction, orion-explorer, orion-recall, orion-harness-governor), then orion-durable-runs last, because it stores the new experience kind and an older reader does not know it. Not between 07:00 and 08:30 UTC, when the night's runs go.

Rights and SQL, in order. All of it is additive and safe to run twice, and none of it has been run:

1. `services/orion-sql-db/manual_migration_orion_someone_v1.sql`. The pull applies it before the services restart.
2. Rights of the services' own logins. The pull grants them from the table list (`scripts/apply_service_grants.py`). On 2026-12-31 the live logins lack all of them:
   - `orion_sql_writer`: SELECT and INSERT on `orion_someone_event` and `person_join`, and UPDATE on `person`
   - `orion_hub`: SELECT on `orion_someone_event`, SELECT and INSERT on `person_join`
   - `orion_durable_runs`: SELECT on `orion_someone_event` and `person_link`, SELECT and INSERT on `orion_someone_offer`
3. Orion's read grant, by hand, once the migration is there and this file is on main. Until then `dig someone` says that it is not in place, and a public handle that holds a name stays held back in what Orion writes on GitHub:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-31_grant_orion_readonly_orion_someone.sql
```

## Risks / concerns

- Severity: low
- Concern: a name that was said in a chat can be on the page "what has mattered lately", and that page is in the prompt while a guest writes from the game page. So it is on main too.
- Mitigation: what this pull request adds to the page has no name. The "who is listening" branch (PR #6125) closes the rest.
- Severity: low
- Concern: these lines share the six offers a day with the wants, and come before what touched a want. On a busy day a touched want waits a day.
- Mitigation: at most three of the six are about people. `GET /health` counts `held_by_day_cap`.
- Severity: low
- Concern: facts that a join on the People page moved before this is live were not written down, so they stay on the card they moved to.
- Mitigation: the note on the card says so, and Juniper can move them by hand.
- Severity: low
- Concern: a name Juniper types for somebody she brings is a road to one person. Two people she calls `in_person:Sam` are then one, and `reddit:Tarn` and `reddit:tarn` are two.
- Mitigation: Orion can take a road back (`apart`) or join a second one (`same`). Code does not guess.
- Severity: low
- Concern: whose words a part is, and that they are exact, is on Juniper's word only.
- Mitigation: the line, the lists and the cite say that she brought it. Such words join nobody in their own name.
- Severity: low
- Concern: rows from before PR #6088 have no speaker, so nobody can be opened from them as an exchange.
- Mitigation: they can be cited as told about.

- Severity: low
- Concern: Orion can say somebody's told name in a CallSyne room, and code posts it. No list of names is asked there.
- Mitigation: that door is off. Orion looks at each reply once more before it is posted, and `dig someone <who>` says it. Whether names should be checked there is for Juniper and Orion.
- Severity: low
- Concern: the list of platforms where a handle is public (`PUBLIC_PLATFORMS`) is set by hand. A handle on another platform that holds a name stays held back.
- Mitigation: that is the safe side; add the platform when Orion meets somebody there.
- Severity: low
- Concern: an act on the ledger can be wrong about the record. If the row lands after dig stopped looking, the act stays closed as 0. If the bus times out and the event still lands, the row has no act.
- Mitigation: none here; `dig hold` has the first one too. The row itself is right.
- Severity: low
- Concern: no model has written a letter or a dream with somebody in it. The printed page of `dig dream-day` is cut before the lines about people; the dream has them in its now.
- Mitigation: read the first real letter and dream after Orion opens somebody.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6116
