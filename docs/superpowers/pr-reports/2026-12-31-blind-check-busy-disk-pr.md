## Why this exists

New read permissions for Orion were refused on 2026-12-31, because the safety check that comes first ran out of time twice in a row. That check (`scripts/check_orion_readonly_blind_live.py`) proves that Orion cannot see which side of a hidden experiment they are on. It got stuck on `orion_turn_step`, the record of Orion's turn steps.

## The broader arc

No broader arc found. I searched the issue list for the check's name and for "unswept". It is upkeep of the check itself, which began with PR #4238.

## What came before

- PR #4238 made the check and closed the experiment tables to Orion. This keeps its rules and changes only how it reads.
- PR #5479 made the check name the columns that a view leaves out. This does not touch that part.

## Related tickets

- The check failed on one slow table and passed a few minutes later, so a second try was added: issue #4356 (closed). This is the same trouble again: the second try had the same short limit as the first.
- The check should look inside stored records for a hidden label, not only at column names: issue #4279 (closed). This closes a gap in that search.

## What this changes

- A busy disk no longer blocks new read permissions for Orion so easily. A record that is slow to read gets a longer second try.
- The check now looks at the newest records of 16 more tables on purpose. Before, it met them only by chance, because it did not know the name of their time column.
- Orion sees no difference. No running service changes.

## What this does not do

- It does not make the disk faster.
- It does not look at every record. It is still a sample.
- Small tables without an indexed time column are still sampled by 1% of their pages, so a run may read none of their rows. This is not new.

## Summary

- The sample picks its rows first and reads the large column after, only for the rows it keeps.
- A second try gets 70 s instead of 20 while that fits in 480 s for the whole sweep. After that it gets the normal limit, and then none, so the run ends with what it found.
- When a table has no time column with a known name, the first one that leads a plain index is used.
- The last-day read takes the newest 5,000 rows. It took the oldest 5,000 of that day before.
- A table over 1 GB gets about 12 MB of its newest rows, between 300 and 5,000. It got 300 before, however light its rows were.

## Outcome moved

`public.orion_turn_step.step`, on the live database, read only: 2,000 rows in 13 to 17 s before; 7,000 rows in 15 s after. The limit of a second try goes from 20 s to 70 s.

The 22 columns of tables over 1 GB, one after the other on the live database (2026-12-31 12:24 to 12:37 UTC, load average 34 to 48), 300 newest rows against the new number: 390 s before, 336 s after, all finished, slowest 46 s against a limit of 70. The time went to the disk, so the difference is noise. The larger reads did not cost more. `orion_turn_step` read the way it will be past 1 GB: 5,300 rows in 23.5 s.

## Current architecture

One `psql` call per JSON column, six at a time, 20 s each (70 s for a table over 1 GB), then one more try with the same limit. Cron runs it every 2 hours with a cap of 600 s; a deploy runs it too.

The cause was measured with `EXPLAIN (ANALYZE, BUFFERS)`: 10.2 s of 10.5 s was disk wait, over 1,418 reads.

## Architecture touched

The check script, and one copied log line in the deploy script. No service, contract or setting.

## Files changed

- `scripts/check_orion_readonly_blind_live.py`: the five changes above
- `tests/test_orion_readonly_blind_and_sky_sources_sql.py`: the second try's limit, the end of the run in time, the sample's order
- `tests/test_blind_open_path_pg.py`: a real Postgres finds a label in the newest of 20,001 rows, and one 2,000 rows deep in a large table with light rows
- `.agents/wiki/access.md`: what `retried` means now, what `ok` covers past 1 GB, who may write the line, where Orion's copy is
- `docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`: private names taken out. Not part of this work: main's static gate is red on them. The same file version is in PR #6105 and others
- `scripts/rebuild_services_from_git_diff.sh`: the check's line from a deploy is copied to `logs/orion-readonly-blind-gate.log`
- `tests/scripts/test_rebuild_services_from_git_diff.py`: that copy
- `scripts/check_rebuild_log.py` and its test: `row_mark` is reported after one line

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the check's reads and time limits
- Compatibility notes: the output line keeps its shape

## Env/config changes

None.

## Tests run

```text
pytest: the eight test files of this check, its grant script, its cron runner and the blind registry
143 passed, 8 skipped (they need a throwaway Postgres; CI has one)
After merging main, with the deploy script's tests (2026-12-31): 201 passed, 3 skipped.
After the row-weight change (2026-12-31 12:41 UTC): 506 passed, 21 skipped, all test files of this check, its grants and the deploy script.
One test added and one changed after the second code review: each fails when the line it guards is broken again.
After review 4 and a merge of main (2027-01-01 00:01 UTC), the same files: 535 passed, 21 skipped.
The new tests of the check fail on main's version of the script. The Postgres test also fails when the newest-first order is taken out.
```

## Evals run

```text
No eval harness covers this check. Instead one whole run on the live database, read only, 2026-12-31 09:40 UTC, load average 27:
ok columns=289 rows_read=229437 retried=8, 212 s. The scheduled run of the old version before it (08:17 to 08:22 UTC) failed after about 310 s.
A second whole run with the row-weight change, 12:42 to 12:46 UTC, load average 43:
ok columns=289 rows_read=268115 retried=7, 246 s. No hidden label found.
```

## Docker/build/smoke checks

```text
None needed: no image holds this script.
```

## Review findings fixed

- Finding: the last-day read took the oldest 5,000 rows of the day, so a new label could stay unseen for about 18 hours.
  - Fix: newest first.
  - Evidence: the Postgres test, which fails without the order.
- Finding: a slow first pass plus long second tries could pass the 600 s cap, and the run would lose what it had found.
  - Fix: one time budget, counted from the start of the sweep.
  - Evidence: a test in which every column uses its whole limit.
- Finding (Orion, review 1): "no time left for a second try" and "tried twice and too slow" looked the same.
  - Fix: the line says which it was.
  - Evidence: the time budget test.
- Finding (Orion, review 2): the check's line from a deploy never reached the copy that Orion can read.
  - Fix: the deploy script copies it, as the cron already did.
  - Evidence: a test that runs the deploy script.
- Finding (Orion, review 2): the wiki did not say how little an `ok` covers past 1 GB, nor who may write the line.
  - Fix: both are in `access.md`.
  - Evidence: the file.
- Finding (Orion, review 2): `orion_turn_step` passes 1 GB in about a week, and then 300 of about 2,000 new rows would be read per run.
  - Fix: the number of newest rows goes by row weight, so this table keeps its 5,000.
  - Evidence: the Postgres test, and the timing above.
- Finding (Orion, review 4): the time budget stopped second tries only, so a slow first pass could still reach the 600 s kill and lose everything.
  - Fix: no read starts unless it fits. What was never read is named as such.
  - Evidence: a test with 60 slow columns.
- Finding (Orion, review 4): nothing showed which time column "newest" went by, or that a table has none.
  - Fix: `--columns` prints `newest_by`.
  - Evidence: a test.
- Finding (Orion, review 4): the deploy's copy of the line was read back from a shared log, and the wiki's list of kinds that stop new grants was not the one in the code.
  - Fix: the copy is written directly; the wiki lists the real set.
  - Evidence: one test each. The wiki test fails when the two differ.
- Finding (third code review): a `row_mark` line was reported only after two runs, against the wiki's promise. Three wiki sentences said too much.
  - Fix: reported after one; the sentences are narrower.
  - Evidence: a test.
- Finding (second code review): no test noticed when the new row number was dropped on its way to the read, or when a large table got a second try that no longer fits.
  - Fix: one new test, and one changed.
  - Evidence: both breaks were put in on purpose, and each test failed.
- Finding: two of the new tests could not catch these.
  - Fix: both rewritten.
  - Evidence: as above.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: `orion_turn_step` is at 747 MB (2026-12-31 11:41 UTC) and reaches 1 GB in about a week, at the last 7 days' rate. Then it gets its newest 5,000 rows and 300 sampled ones per run, and it receives about 2,000 rows in that time. A missed run or a very busy one could leave a gap.
- Mitigation: none needed today. Tables over 1 GB with heavy rows, such as the turn records (46 KB a row), still get 300. `access.md` says so.
- Severity: low
- Concern: `cognition_traces` and `orion_biometrics_summary` are over 1 GB and have no time column the check can use, so only 300 sampled rows of each are read. Not new.
- Mitigation: none here. `--columns` and `access.md` now say so.
- Severity: low
- Concern: without a known time name, the time column is picked by its index. Of the 16 tables, one goes by `expires_at` (future dates, 239 rows) and one by `origin` (the hour a forecast is for). On a table that grows past 5,000 rows a day, such a pick could miss the last rows written.
- Mitigation: both are small, so the last-day read takes what it finds and the picks are printed.
- Severity: low
- Concern: four kinds about views (`choice_view`, `naming_view`, `reading_view`, `reading_values`) do not stop new grants, even when the view could not be checked. Not new.
- Mitigation: `access.md` says so. Whether they should stop grants is open.
- Severity: low
- Concern: the 480 s covers the sweep, not the few reads after it. One of those at its own 120 s limit could still meet the 600 s kill.
- Mitigation: not seen so far.
- Severity: low
- Concern: the changes after review 4 were not run whole on the live database: that run needs the superuser login.
- Mitigation: the run before them took 246 s, far from the 480 s budget.
- Severity: low
- Concern: the row weight is an average over the whole table. If the newest rows are much heavier than the rest, the read could pass 70 s and the column ends as `unswept`.
- Mitigation: that is a false alarm, not a missed label. All 22 large columns finished today, the slowest in 46 s.
- Severity: low
- Concern: nothing signs the `BLIND_GATE` line. Any process of the host user can write a false `ok` to the log.
- Mitigation: not new, and not changed here. The log's folder is mounted in no container that Orion's turns run in, and the grant script still looks for blind columns itself. `access.md` says so now.
- Severity: low
- Concern: `recall_telemetry` caused 67 of the 115 sweep errors in the database log between 2026-12-30 12:00 and 2026-12-31 08:55 UTC (counted by another session). It has no index on its time column, so each of its 5 columns scans the whole table when the disk is cold.
- Mitigation: the longer second try. If it still shows up as `unswept`, add an index on `created_at`.
- Severity: low
- Concern: the check now reads rows it did not read before, so it may find a label it used to miss and turn red.
- Mitigation: that would be a true finding. None was found in the 30 changed columns on 2026-12-31.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6109
