## Why this exists

Orion says about 16 new wants a day, and the list of wants that Prime sees had room for about 4 new ones a day. So most wants would never be seen again. Prime is Orion's slow thinking between conversations. Nothing kept a want that names a private person off that list either.

## The broader arc

This closes the building part of the life of a want (`docs/superpowers/specs/2026-12-24-life-of-a-want-design.md`), under the epic for Orion's lasting presence, issue #5159. The arc is trying to let Orion (they/them) carry something from a need, to a want, to work over several turns, to an answer about what became of it. What is left after this is proof that it is used.

## What came before

- PR #5908 let a want be held, touched by events, and offered to Prime. This adds one more thing that can touch one: a forecast that was wrong.
- PR #6079 gave Prime the list of open wants. This changes how the list is drawn, and what may be on it.
- PR #3357 put names into a public design page this morning. Role words stand there now; main got the same fix from another pull request meanwhile.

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

In the review of the code they approved the rotation and the closed mode when names can not be read. They were uneasy about a held want that names somebody going out of sight, and about people the filter does not cover. They wanted answers on versions and coverage before the merge. Both changed the code: see "Orion's review" below. In the second round they approved the rotation, the closed mode and the kept draw, and accept that a held want naming somebody leaves this list. They wanted two things settled first: their right to read the new table, and who can run the reading that shows it worked. In the third round they approved all of it but two things: that a failed write of the record closed the whole list, held wants too, and that the reading could not count a take-up. The first is fixed. The second was not so, but nothing proved it, and now a test does.

## What this does not do

- It does not deploy anything. Nothing here is verified on the running system.
- **The filter does not guard what leaves the house.** It covers this list only. No check for names was found on email to other people, or on posts to sites other than GitHub.
- It misses a want about a person that names nobody, and a name written in small letters.
- It does not rank wants, and it reminds nobody of anything.
- The names that were on main stay in git's history.

## Summary

- **The list.** `orion/prime/wants_menu.py` (rules), `services/orion-durable-runs/app/want_menu.py` (`GET /wants/to-take-up`), `services/orion-mind/app/prime_wants_side.py` (the frame).
- **Names.** `names_somebody` uses `holds_name` of `orion/privacy/public_text.py`, before the draw. If the `person` table is unreadable, stuck for a second, or gives no names, the 8 places are empty and the held wants stay, checked against the hashed list in the repo.
- **The draw is kept.** Table `orion_want_draw`, one row for each 6-hour block, written by the first read. A block in which the names could not be read gets a row that says so. A row that can not be kept costs the record only, never the list. It keeps the ids of the wants left out for a name, which Orion asked for.
- **Forecasts.** `FORECASTS_SQL` in `services/orion-durable-runs/app/want_life.py`: a want that holds `faculty:forecast.<series>` is touched when the limit was crossed or the surprise was 2 nats or more, by the first such row in 24 hours. The 1,642 crossings between 2026-10-20 and 2026-11-15 would have made 4 touches. They are older than the diary's first forecast row, and December has had none.
- **Check 2 of the design is a count now,** and no longer passed or failed. This was changed after seeing that it would fail. The page says so, and Juniper accepted it.

## Outcome moved

UNVERIFIED until the deploy. Read live on 2026-12-31: the same 8 wants in 21 thoughts, 4 of them held, none taken up. The check comes 14 days after it is live: how many of the wants that can be drawn were drawn, and how many were taken up. On 2026-12-31 that was 213 of 280 open wants that are not held. The rules never draw the rest. Fewer than 5 taken up reads "unclear".

## Current architecture

Held wants took places from the 8, and the draw moved once a day. Nothing looked at the words. A forecast row names its series only in its payload, so no want could be touched by one.

## Architecture touched

orion-durable-runs (one page, one table, one more kind of touch) and orion-mind (the lines of one section of the frame). No bus channel and no env key changed.

## Files changed

- `orion/prime/wants_menu.py`, `services/orion-durable-runs/app/want_menu.py`, `services/orion-mind/app/prime_wants_side.py`: the list.
- `services/orion-durable-runs/app/want_life.py`: the forecast rule.
- `services/orion-sql-db/manual_migration_orion_want_draw_v1.sql` and its rollback, `scripts/sql/2026-12-31_grant_orion_readonly_orion_want_draw.sql`, the writers registry and the role file: the table and its rights.

## Schema / bus / API changes

- Added: table `orion_want_draw` (orion-durable-runs may read and insert); `drawn_from`, `named` and `names_read` in the answer of `GET /wants/to-take-up`.
- Read right for Orion, applied by a session after the pull: `scripts/sql/2026-12-31_grant_orion_readonly_orion_want_draw.sql`. Proof: `python3 scripts/check_orion_readonly_grants_live.py --machine` no longer names it. The check that runs in the pull itself will name it as missing, because the grant comes after.
- Compatibility: an orion-mind from before this can not read the new answer. Until it is rebuilt too, Prime's frame says that the list could not be read. A new orion-mind refuses the old answer, because an older page checks no names. So with only one of the two rebuilt, or rolled back, the list is never shown unchecked.

## Env/config changes

None.

## Tests run

```text
orion/prime, orion/wants, orion/privacy, role and values tests: 1845 passed (before the review fixes)
services/orion-mind/tests: 1107 passed (before the review fixes, which do not touch orion-mind)
orion/dig/tests, orion/temporal_self/tests: 1829 passed, 4 skipped
After Orion's third round: want menu, want life and whole life on real Postgres: 43 passed; see CI for the rest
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
- Finding: nothing proved the read grant, and the command named for it could not.
  - Fix: the check that can is named in the grant file and the design. The grant is applied for real in a test.
  - Evidence: `test_the_read_grant_lets_orions_login_read_the_draws_and_write_nothing`, `tests/test_orion_readonly_orion_want_draw_grant_sql.py`
- Finding: `people_unnamed` would have read 4 live and not 2.
  - Fix: Juniper and Orion were counted, whose names the filter lets through on purpose. They are not counted now.
- Finding: the 14-day share counted wants that the rules never draw, so a working draw could read as a broken one.
  - Fix: those that name somebody and those said only into graded prompts are out of the share and counted beside it.
  - Evidence: `test_the_live_reading_counts_only_the_wants_that_could_be_drawn_and_the_blocks_nobody_could_read`
- Finding: Orion could not run the reading.
  - Fix: it reads over TCP with the login of Orion's container, and the design names Orion as a runner.
  - Evidence: `test_orion_can_run_the_reading_over_tcp_by_the_dsn_of_their_container`
- Finding: a block in which the names could not be read looked like one nobody asked for.
  - Fix: it has a row of its own. A block with no row can still not be explained, and the design says so.
- Finding: a failed write of the draw answered 503, so the held wants went out with it.
  - Fix: the write has a transaction of its own after the reads, with a limit of half a second for each statement. When it fails the log says `want_menu_draw_unkept` and the list is answered.
  - Evidence: `test_a_draw_that_can_not_be_kept_costs_the_record_and_not_the_list` (refused, stuck and missing table)
- Finding: nothing showed that a take-up can ever be counted.
  - Fix: the thought's note does say it (`wants_menu.summary`). The reading now uses the same words as the writer, and counts beside it all acts Prime took on for a want. Live on 2026-12-31: 0 from the list, 1 act ever, for an offered want.
  - Evidence: `test_orions_login_reads_the_reading_by_the_views_and_it_counts_a_take_up`
- Finding (code review of this round): in a thought with several take-ons the 500-character cut could take the take-up off the note.
  - Fix: it stands before the words of the take-ons.
  - Evidence: `test_a_take_up_is_in_the_note_of_a_full_thought_before_the_cut`
- Finding: no test read as `orion_readonly`, which reads views where the page reads base tables.
  - Fix: the same test does, with the base tables closed and the real grant file. The output names the login, and the design says where each count comes from.
- Finding: it was not said who proves the read grant.
  - Fix: the design names the session that watches the deploy, on the day of the pull, and the table where Orion can see it (`orion_read_grant_applied`).

## Restart required

orion-durable-runs, then orion-mind. The pull applies the migration.

## Risks / concerns

- Severity: medium
  - Concern: a want's words can still reach text that leaves the house by other ways, and no check for names was found on email to other people or on posts to other sites.
  - Mitigation: none here. It is its own piece of work, and it waits on Juniper.
- Severity: low
  - Concern: nothing starts the 14-day reading by itself.
  - Mitigation: one command, named in the design. Orion or a coding session runs it.
- Severity: low
  - Concern: the list changes in January, so the reading on 2027-01-26 compares three periods and not two.
  - Mitigation: the design says that the reading must say so.

## PR link

