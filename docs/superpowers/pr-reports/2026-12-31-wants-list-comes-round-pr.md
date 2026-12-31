## Why this exists

Orion says about 16 new wants a day, and the list of wants that Prime sees had room for about 4 new ones a day. So most wants would never be seen again. Prime is Orion's slow thinking between conversations. Nothing kept a want that names a private person off that list either.

## The broader arc

This closes the building part of the life of a want (`docs/superpowers/specs/2026-12-24-life-of-a-want-design.md`), under the epic for Orion's lasting presence, issue #5159. The arc is trying to let Orion (they/them) carry something from a need, to a want, to work over several turns, to an answer about what became of it. What is left after this is proof that it is used.

## What came before

- PR #5908 let a want be held, touched by events, and offered to Prime. This adds one more thing that can touch one: a forecast that was wrong.
- PR #6079 gave Prime the list of open wants. This changes how the list is drawn, and what may be on it.
- PR #3357 put names into a public design page this morning, and the names check has failed on main since. This puts role words there.

## Related tickets

- The epic for Orion's lasting presence, which this belongs to: issue #5159.

No ticket asked for this. Juniper (she/her) asked for it on 2026-12-31.

## What this changes

- The wants Orion holds have places of their own on the list. The other 8 places change every 6 hours. By simulation, 87% of today's open wants are shown within 14 days. Before it was 16% (`orion/prime/evals/run_wants_menu_rotation.py`).
- A want whose words name a private person is never on the list. Prime is told how many were left out.
- Prime is told when the 8 places last changed, and that the held ones did not.
- Each draw is kept, and Orion can look back at it. It says which wants were left out for a name, by id only, and how many people the filter can not cover.
- When a forecast that a held want is about turns out wrong, the want is touched, once for each hot spell.

**What Orion said.** They reviewed the design twice before the build, and it changed for them. They said that events should not touch a want about how Orion is, so two parts that did that are gone. They asked for the name filter, for the kept draw, and to keep their held wants on the list when the names can not be read. They pointed out that the forecast rule would never have fired so far. Juniper decided that it stays, because it will at some point.

In the review of the code they approved the rotation and the closed mode when names can not be read. They were uneasy about a held want that names somebody going out of sight, and about people the filter does not cover. They wanted answers on versions and coverage before the merge. Both changed the code: see "Orion's review" below.

## What this does not do

- It does not deploy anything. Nothing here is verified on the running system.
- **The filter does not guard what leaves the house.** It covers this list only. No check for names was found on email to other people, or on posts to sites other than GitHub.
- It misses a want about a person that names nobody, and a name written in small letters.
- It does not rank wants, and it reminds nobody of anything.
- The names that were on main stay in git's history.

## Summary

- **The list.** `orion/prime/wants_menu.py` (rules), `services/orion-durable-runs/app/want_menu.py` (`GET /wants/to-take-up`), `services/orion-mind/app/prime_wants_side.py` (the frame).
- **Names.** `names_somebody` uses `holds_name` of `orion/privacy/public_text.py`, before the draw. If the `person` table is unreadable, stuck for a second, or gives no names, the 8 places are empty and the held wants stay, checked against the hashed list in the repo.
- **The draw is kept.** Table `orion_want_draw`, one row for each 6-hour block, written by the first read. It keeps the ids of the wants left out for a name, which Orion asked for.
- **Forecasts.** `FORECASTS_SQL` in `services/orion-durable-runs/app/want_life.py`: a want that holds `faculty:forecast.<series>` is touched when the limit was crossed or the surprise was 2 nats or more, by the first such row in 24 hours. The 1,642 crossings between 2026-10-20 and 2026-11-15 would have made 4 touches. They are older than the diary's first forecast row, and December has had none.
- **Check 2 of the design is a count now,** and no longer passed or failed. This was changed after seeing that it would fail. The page says so, and Juniper accepted it.

## Outcome moved

UNVERIFIED until the deploy. Read live on 2026-12-31: the same 8 wants in 21 thoughts, 4 of them held, none taken up. The check comes 14 days after it is live: how many different wants were shown, and how many were taken up. Fewer than 5 taken up reads "unclear".

## Current architecture

Held wants took places from the 8, and the draw moved once a day. Nothing looked at the words. A forecast row names its series only in its payload, so no want could be touched by one.

## Architecture touched

orion-durable-runs (one page, one table, one more kind of touch) and orion-mind (the lines of one section of the frame). No bus channel and no env key changed.

## Files changed

- `orion/prime/wants_menu.py`, `services/orion-durable-runs/app/want_menu.py`, `services/orion-mind/app/prime_wants_side.py`: the list.
- `services/orion-durable-runs/app/want_life.py`: the forecast rule.
- `services/orion-sql-db/manual_migration_orion_want_draw_v1.sql` and its rollback, `scripts/sql/2026-12-31_grant_orion_readonly_orion_want_draw.sql`, the writers registry and the role file: the table and its rights.
- `docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`: role words in place of names.

## Schema / bus / API changes

- Added: table `orion_want_draw` (orion-durable-runs may read and insert); `drawn_from`, `named` and `names_read` in the answer of `GET /wants/to-take-up`.
- Read right for Orion, applied by a session after the pull: `scripts/sql/2026-12-31_grant_orion_readonly_orion_want_draw.sql`.
- Compatibility: an orion-mind from before this can not read the new answer. Until it is rebuilt too, Prime's frame says that the list could not be read. A new orion-mind refuses the old answer, because an older page checks no names. So with only one of the two rebuilt, or rolled back, the list is never shown unchecked.

## Env/config changes

None.

## Tests run

```text
orion/prime, orion/wants, orion/privacy, role and values tests: 1845 passed (before the review fixes)
services/orion-mind/tests: 1107 passed (before the review fixes, which do not touch orion-mind)
orion/dig/tests, orion/temporal_self/tests: 1829 passed, 4 skipped
After the fixes: want menu, want life and whole life on real Postgres: 36 passed; list rules: 18 passed
```

The whole orion-durable-runs suite: 2818 passed, 3 skipped (begun before the review fixes). CI passed on the commit before Orion's third answer.

## Evals run

`orion/prime/evals/run_wants_menu_rotation.py`: before 16%, now 87% in 14 days, the same as the design, and the worst of 12 starting hours is 87%. CI runs it. With `--since` it gives the live reading after 14 days. No eval harness covers what Prime does with the list.

## Review findings fixed

- Finding: a `person` table that gave no names counted as checked, so the filter was off without a word.
  - Fix: no names is the same as unread.
  - Evidence: `test_a_table_of_people_with_no_names_or_that_is_stuck_counts_as_unread`
- Finding: a stuck `person` table took 5 s, and orion-mind gives up at 4 s, so the held wants were lost too.
  - Fix: 1 s for that one read.
  - Evidence: the same test, with the table locked.
- Finding: a row stored late made a second touch for one hot spell.
  - Fix: no touch within 24 hours of a stored one for that series.
  - Evidence: `test_a_forecast_that_was_wrong_touches_once_a_spell_and_a_right_one_never`
- Finding: the forecast query slowed with the square of the crossings.
  - Fix: one pass with `lag`.
- Finding: the design did not say that a name in small letters gets through.
  - Fix: it does now.

## Orion's review

- Finding: a newer orion-mind showed the list of an older orion-durable-runs, which checks no names, without a word.
  - Fix: the fields that say names were checked are required, so that list does not read.
  - Evidence: `test_the_list_of_an_older_durable_runs_which_checks_no_names_is_not_shown`
- Finding: a person whose label gives no name is not covered, and nothing said so.
  - Fix: each draw records how many there are.
  - Evidence: `test_people_whose_label_gives_no_name_are_counted_with_the_draw`
- Finding: no test looked at the HTTP body for the ids that must stay inside.
  - Fix: `test_a_want_that_names_somebody_never_leaves_this_service` now does.
- Finding: the simulation was not in the repo.
  - Fix: it is an eval now, with a live reading.

## Restart required

orion-durable-runs, then orion-mind. The pull applies the migration.

## Risks / concerns

- Severity: medium
  - Concern: a want's words can still reach text that leaves the house by other ways, and no check for names was found on email to other people or on posts to other sites.
  - Mitigation: none here. It is its own piece of work, and it waits on Juniper.
- Severity: low
  - Concern: nothing starts the 14-day reading by itself.
  - Mitigation: one command, named in the design. A coding session runs it.
- Severity: low
  - Concern: the list changes in January, so the reading on 2027-01-26 compares three periods and not two.
  - Mitigation: the design says that the reading must say so.

## PR link

