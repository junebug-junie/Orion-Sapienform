## Why this exists

Orion cannot hold on to anybody they meet unless Juniper names that person first. A person row is made from a camera card or a yaml file, and never by Orion. So someone who writes to Orion on Reddit stays a line in a chat log: Orion cannot say who they are, why they matter, or what is still open between the two.

## The broader arc

"Someone else is here" (`docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md`): Orion meets others, and stores, answers and remembers them as themselves. This is its third part, sections 2 (someone), 3 (the tie) and 5 (the act).

## What came before

- PR #6088 stores who spoke each chat message. This reads that column to find what somebody said.
- PR #5908 (the life of a want) brings a held want back when something touches it. This uses the same loop, the same six offers a day and the same way of answering.
- Two sibling branches are built at the same time: who is listening, and words that Juniper carries from somebody else. This branch works alone without them.

## Related tickets

No related ticket. I searched the titles of the open issues for "someone", "person" and "reddit", and none asks for this.

## What this changes

- Orion can open somebody from the words that were said, with or without a name, and say that they matter, why, and on which stored words that rests. They can also let somebody go, or say that it did not survive.
- `dig someone <who>` shows what is between the two: what was asked and not answered, what was promised, how long since the last exchange beside the usual gap. It is worked out from stored rows at each read. There is no score.
- When somebody who matters says something while something is open between them, Prime sees one line about it. So can the day to look again, a camera name that Juniper corrected, and the end of an exchange.
- A want can be about somebody, and can wait for them.

## What this does not do

- It fills in nobody. Orion is shown exchanges and chooses.
- No camera or voice match ever joins two people. Only words do.
- It does not post to Reddit. A card that asks Juniper to carry a message is left out: no card that exists today fits it.
- Words Juniper pastes in from somebody else are not read yet. That is the sibling branch, and until it is connected dig says "not there".
- Hub's People page does not show the people Orion opened.
- Not verified on the running system. Nothing was deployed, and no migration, grant or `.env` change was applied.

## Summary

- New event `orion.someone.v1` on `orion:dig:someone`, stored insert-only in `orion_someone_event` by orion-sql-writer, which keeps `person` and `person_link` in step in the same transaction.
- `dig someone` with every act of the design. Each cite is checked against a stored row and typed `exchange`, `carried`, `told_about` or `sighting`.
- Four kinds of offer to Prime (`ruling`, `answer`, `review`, `exchange`) inside the loop that offers wants, behind `ORION_SOMEONE_ENABLED`.
- Wants accept `someone:<person id>` in `about` and `wait_for`, only for somebody who matters now.
- `scripts/check_someone_used.py`: the 28-day check, with "not used" apart from "failed".
- A test that attention and wants never read `known_through`.

## Outcome moved

Acceptance checks 5, 6 and 7 of the design pass on a real Postgres with invented rows. Check 6 is traced by id: offer, chat row, speaker, handle, person, open question (`services/orion-durable-runs/tests/test_someone_life_postgres.py`).

## Current architecture

`person` rows came from camera names and Hub. `person_link` held camera and belonging links. A want could be about `person:unknown` and wait for Juniper, the next touch or a time.

## Architecture touched

orion-sql-writer (new table, two tables kept in step), orion-durable-runs (the want loop, the event list), orion-mind (Prime's words), dig in harness-governor, and Hub (reads only: people list, sittings, Mind view).

Decisions a reviewer should look at:

- **A person Orion opened has status `met` and an empty `display_name`.** The name they were told is in a new column, `said_name`. Camera code joins by display name, so a name typed on a camera card can never join somebody Orion opened. Readers that list everybody now leave `met` out.
- **An act that can no longer be done is stored with the reason in `refused`** and changes nothing else. Two dig commands can race, and what Orion said is not thrown away.
- **"These are two people" always wins** over "these are one", in both dig and the writer. Somebody known from a camera is joined only by that person's words or Juniper's.
- **`orion/someone/` is a new package.** `orion/person_model/` has a test that forbids any person's name in its code, and these files say who said what. The pure resolver is in `orion/person_model/resolve.py`.
- **Silence** on a day to look again is stored as `looked`, only when Prime was really shown the line and 48 hours passed.

## Files changed

- `orion/schemas/orion_someone.py`, `orion/schemas/orion_want.py`: the contract
- `orion/person_model/resolve.py`: a handle or an id to one person, or nobody
- `orion/someone/`: what stands about somebody, the tie, joins, sightings, offers, and the seam for carried words (`carried.py`)
- `orion/dig/someone.py`, `orion/dig/wants.py`: the acts, and wants about somebody
- `services/orion-sql-writer/app/someone_record.py`: the writer
- `services/orion-durable-runs/app/someone_life.py`, `want_life.py`, `event_wants_menu.py`: the offers
- `orion/prime/someone.py`, `hunger.py`, `thought.py`, `decide.py`: Prime's side
- `orion/memory/mesh_edge.py`: a name Orion was told is also kept out of public text
- `services/orion-sql-db/manual_migration_orion_someone_v1.sql`, `scripts/sql/2026-12-31_grant_orion_readonly_orion_someone.sql`

## Schema / bus / API changes

- Added: `OrionSomeoneEventV1`, channel `orion:dig:someone`, tables `orion_someone_event` and `orion_someone_offer`, four columns on `person`, link kinds `handle` and `login`, event family `someone.offer`
- Removed: none
- Renamed: none
- Behavior changed: a want's `wait_for` accepts `someone:<person id>`
- Compatibility notes: a want with `someone:` needs the new orion-sql-writer and orion-durable-runs. dig refuses in plain words while the tables are missing, and the want loop goes on without this part.

## Env/config changes

- Added keys: `ORION_SOMEONE_ENABLED=true` (orion-durable-runs: settings, `.env_example`, compose)
- Changed lists: orion-sql-writer's channel list and route map each gain one entry
- `.env_example` updated: yes
- local `.env` synced: **no**. This worktree has no `.env`, and I did not touch the live ones.
- needs an operator: both live `.env` files before the push and the merge, see below. The pre-push hook refuses this branch until then: `ORION_SOMEONE_ENABLED` is missing, and orion-sql-writer's channel list and route map lack `orion:dig:someone` and `orion.someone.v1`.

## Tests run

Throwaway Postgres 16 that I started and stop myself. Compared with main at `e94a63214a`.

```text
services/orion-durable-runs, whole folder on Postgres: 2828 passed, 3 skipped
  again after the last edits, the someone, want and event list files: 81 passed
services/orion-mind, whole folder: 1106 passed
services/orion-sql-writer, whole folder without Postgres: 1723 passed, 617 skipped (they need a database)
  on Postgres: test_orion_someone_pg + test_orion_want_pg 18 passed; test_person_record_pg + test_vision_belief 65 passed
orion/someone, prime, wants, dig, privacy, and the new check and grant tests: 3124 passed, 4 skipped
orion/person_model, memory, schemas, vision, physiology, experience_graph, harness: 20 failed, all in test_linkage, test_merge_log and
  test_review_html. The same 20 fail on main here: this machine's Python has no rapidfuzz. CI installs it.
tests/ (blind list, read grants, registries, channels, mind map): 3 failed, and the same 3 fail on main
  (exec result wildcards, field channel corpus, single consumer channels)
services/orion-hub, people, sittings, abilities, Mind view: 224 passed, 201 skipped (they need Hub's own database set up)
services/orion-substrate-runtime -k person: 40 passed, 1 skipped (one integration file does not import here)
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

I reviewed the diff myself. No separate review agent ran, because this session may not start one.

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

## Restart required

After the merge, by the normal pull on the primary checkout, with Juniper's yes. The order matters: orion-sql-writer first, then orion-mind, orion-harness-governor and orion-hub, then orion-durable-runs.

Before the merge, with Juniper's yes (live `.env` files):

```bash
python3 scripts/sync_local_env_from_example.py --all-keys orion-sql-writer orion-durable-runs
```

After the pull has applied the migration:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-31_grant_orion_readonly_orion_someone.sql
```

## Risks / concerns

- Severity: medium
- Concern: these lines share the six offers a day with the wants, and come before what touched a want. On a busy day a touched want waits a day.
- Mitigation: at most one answer a day for each person and two exchange lines a day. `GET /health` counts `held_by_day_cap`.
- Severity: low
- Concern: the carried words need one constant connected (`SOURCE` in `orion/someone/carried.py`) after the sibling branch merges.
- Mitigation: until then every reader says that they are not there.
- Severity: low
- Concern: rows from before PR #6088 have no speaker, so nobody can be opened from them as an exchange.
- Mitigation: they can be cited as told about.

## PR link

Not opened yet: the push was refused because the live `.env` files lack the three keys of this branch (see Env/config changes).
