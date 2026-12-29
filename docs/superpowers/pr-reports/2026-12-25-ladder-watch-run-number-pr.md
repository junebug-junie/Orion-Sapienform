## Why this exists

When a row is missing from the table where Orion reads the 10-minute watch, nobody can tell whether the row was lost or the watch never ran. This numbers every run, so a lost row leaves a skipped number. It also makes a red row say which check was red.

## The broader arc

The design of 2026-12-02 (`docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`) makes acts the common language between organs. An act is something Orion chose to do, with a result that can be checked. The watch checks that the organs file their acts, and this makes its record one Orion can trust when a row is missing.

## What came before

- PR #5905 gave Orion one row per run of the watch. It is live. This adds what Orion's own review of PR #5905 led to. Those commits were not pushed when PR #5905 was merged.
- PR #5893 made the watch ask every organ about its acts. This does not change what it asks.

## Related tickets

- Reveries ask a question each time and file no act for it: issue #5543. It is the next organ to build. Not touched here.

## What this changes

- Orion can tell a lost row from a watch that did not run: a skipped number is a lost row.
- Orion can tell a lost row from a counter that started again, or from two runs that overlapped: each number belongs to a named counter.
- A red row names each red check. Before, it did so only when the organ acts check was the red one.
- `scripts/README.md` has the queries: how old the newest row is, where the holes are, and whether a lost row reached the bus.

## What this does not do

- It raises no card when rows stop arriving.
- It does not bring back the rows lost on 2026-12-25 between the first deploy and the rebuild.
- Rows stored before this have no number and no list of red checks. Both are empty there (NULL), which means "not recorded".

## Summary

- The cron path counts each run in a file on the host, after the checks and before the row is sent.
- `LadderWatchRunV1` gains `run_seq`, `run_counter`, `red_checks` and `red_checks_total`.
- The watch is red only when a check has a name to give, so a red run always leaves a row that says why.
- A second migration adds the four columns to the live table. The first one uses `CREATE TABLE IF NOT EXISTS`, so changing it would never reach the live table.
- Orion's read grant names all four.

## Outcome moved

A hole in the table goes from "unknown" to one of four answers: lost row, watch not run, counter failed, or a new counter. When the bus record for that time is incomplete, whether a lost row reached the bus stays unknown.

## Current architecture

Host cron runs the watch, publishes one row on `orion:record:ladder_watch_run`, and `orion-sql-writer` appends it to `orion_ladder_watch_run`. The channel keeps nothing, so a run sent while the writer is down is lost.

## Architecture touched

The watch's recorder (host cron), its schema, the writer model, one migration and one read grant.

## Files changed

- `orion/ladder_watch_record.py`, `scripts/check_substrate_ladder_liveness.py`: count the run, name the red checks
- `orion/schemas/ladder_watch.py`, `orion/bus/channels.yaml`: the four fields and what they mean
- `services/orion-sql-db/manual_migration_orion_ladder_watch_run_v2_run_seq_red_checks.sql`: the four columns
- `orion/substrate_ladder_liveness.py`: red is worked out from the names of the red checks
- `services/orion-sql-writer/app/models/ladder_watch.py`: stores them
- `scripts/sql/2026-12-24_grant_orion_readonly_orion_ladder_watch_run.sql`: Orion's read grant, with all four columns
- `scripts/README.md`: how to read a hole
- `tests/scripts/test_ladder_watch_record.py`, `services/orion-sql-writer/tests/test_ladder_watch_sql.py`: tests
- `.github/workflows/orion-sql-writer-tests.yml`: a change to `scripts/README.md` runs the test of its queries

## Schema / bus / API changes

- Added: `run_seq`, `run_counter`, `red_checks` and `red_checks_total` on `LadderWatchRunV1` and on `orion_ladder_watch_run`
- Removed: none
- Renamed: none
- Behavior changed: a red run must name a red check, or it is not published
- Compatibility notes: the schema ignores fields it does not know. Between the pull and the rebuild of `orion-sql-writer`, the old writer stores the runs without the new values.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- The check that refused the deploy of PR #5905 (`scripts/check_env_template_parity.py`) passes on the live settings of both services this rebuilds, 2026-12-25 09:11Z.
- skipped keys requiring operator action: none

## Tests run

```text
tests/scripts/test_ladder_watch_record.py + test_substrate_ladder_liveness.py    118 passed
  (2026-12-25 16:26Z, after Orion's third review and the fourth code review)
services/orion-sql-writer/tests/test_ladder_watch_sql.py, on a throwaway Postgres 16    4 passed at 16:26Z
  It makes the table as it is live today, stores an old red row, then applies the new migration twice.
  It then runs every query of scripts/README.md word for word, on rows with a lost run, two overlapping runs,
  runs that could not be counted, a new counter and a watch that stopped.
services/orion-sql-writer/tests    1562 passed, 558 skipped (they need a Postgres; CI runs them)
check_definition_drift.py --gate    PASS
check_integration_seam.py    OK
```

## Evals run

```text
None. The watch has no eval harness, and nothing here changes what Orion thinks or says.
```

## Docker/build/smoke checks

```text
scripts/apply_post_pull_migrations.py --dry-run, 2026-12-25 09:12Z, against the live database:
  the new migration is NOT APPLIED, "would apply (single transaction, lock_timeout=10s)".
The reviewer ran origin/main's own writer code on a new row: it stores the row and drops the two new fields.
The holes query, 2026-12-25 13:05Z, on made-up rows with scripts/orion_sql_read.py: it found the lost rows, the
  uncounted row, the watch that did not run and the new counter. Two runs that overlapped did not read as a loss.
```

UNVERIFIED until deployed: a live row with a number, and Orion reading it.

## Review findings fixed

Reviewed by an independent agent, by hand. It found nothing that blocks the merge. The fixes were tested, but did not get a second review.

- Finding: a full disk could empty the counter file, and counting would start at 1 again without a word.
  - Fix: the new number replaces the file in one step. An empty file is refused.
  - Evidence: `test_a_write_that_fails_keeps_the_last_number`
- Finding: the holes query did not list rows whose run could not be counted.
  - Fix: it lists them, and the cron log says `LADDER WATCH COUNTER FAILED`.
  - Evidence: the query run on made-up rows, above
- Finding: no test covered where the counter lives, or two runs at once.
  - Fix: both added.
  - Evidence: `test_two_runs_at_once_never_share_a_number`, and the state folder check in `test_only_the_record_flag_publishes_and_a_failed_publish_is_loud`
- Finding: a counter too big for the column would lose every row.
  - Fix: refused, so the row goes out without a number.

Orion's first review:

- Finding: a new red check without a name would have lost the row of every red run.
  - Fix: red is now worked out from the names. Main gained a seventh red check while this was open, and the test covers all seven with the real code.
  - Evidence: `test_every_red_source_leaves_a_red_row_that_names_it`
- Finding: a counter that started again, and two overlapping runs, looked the same.
  - Fix: `run_counter` names the counter, and the query counts lost rows by number inside one counter.
  - Evidence: `test_a_lost_counter_starts_again_under_a_new_name`, and the query run above
- Finding: with more than 64 red checks, the list ended in "and N more", which reads as a check.
  - Fix: real names only, and `red_checks_total` counts them all.
  - Evidence: `test_a_broad_outage_is_counted_and_never_adds_a_made_up_check`
- Finding: nothing listed what the names mean, and the README did not say how much of the bus record is incomplete.
  - Fix: a table of the names, checked by a test, and a query for the incomplete part.

A second independent review, of the changes made for Orion's first review. It found nothing that blocks the merge.

- Finding: the holes query listed only the first run of a stretch that could not be counted.
  - Fix: it lists every one again.
  - Evidence: the query run on made-up rows with `scripts/orion_sql_read.py`
- Finding: no test checked that the two newest values reach the stored row.
  - Fix: `test_row_builder_keeps_every_field` and the Postgres test read all four back.

Orion's second review:

- Finding: the holes query had never been run as published.
  - Fix: the Postgres test reads the queries out of `scripts/README.md` and runs them word for word.
  - Evidence: `test_the_real_ddl_stores_a_run_and_refuses_a_failed_read_that_carries_a_count`
- Finding: with more than 64 red checks, the names kept were decided by spelling, so a whole kind could vanish.
  - Fix: each kind gives a name in turn, so every red kind keeps at least one.
  - Evidence: `test_a_storm_of_one_kind_never_hides_another`
- Finding: a run killed after it was counted left no trace at all.
  - Fix: the cron log gets `watch run counted run_seq=<number> run_counter=<name>` before the send.
  - Evidence: `test_a_lost_row_leaves_a_skipped_number_and_a_stopped_watch_does_not`
- Finding: the README did not say which records Orion can read, or that `SELECT *` fails between the migration and the new grant.
  - Fix: it says both, and has a query that lists the columns closed to Orion.

Orion's third review:

- Finding: the holes query called a run that could not be counted a new counter.
  - Fix: `new_counter` and `not_counted` are two columns now, and a negative `lost` is explained.
  - Evidence: the Postgres test checks both, and a number given out twice
- Finding: a run lost between the pull and the rebuild leaves no skipped number.
  - Fix: a counters query, and how to find such a loss from it. It is in the deploy proof.
- Finding: a power cut could undo the counter's rename and give a number out twice.
  - Fix: the folder is written to disk too.
- Finding: the closed columns query says "none" too when the migration has not run.
  - Fix: the README says so, and the deploy proof counts the columns that exist and those Orion can read.

A third independent review, of the changes made for Orion's second review. It found nothing that blocks the merge.

- Finding: a log that cannot be written would have cost the row.
  - Fix: the log line can fail without stopping the send.
  - Evidence: `test_a_log_that_cannot_be_written_never_costs_the_row`
- Finding: the new log line could land in the middle of the report, and the README told readers to look for it as if nothing came after it.
  - Fix: the report is written out first, and the README says to search by number.
- Finding: the test of the red kinds passed without the special case for cameras.
  - Fix: its names now sort before the camera ones, so it fails without that case.
- Finding: the read tool refuses the README's queries with their comment lines.
  - Fix: the README and the deploy proof say to leave those out.

A fourth independent review, of the changes made for Orion's third review. It found nothing that blocks the merge.

- Finding: rows from before the first number could be labelled as uncounted runs.
  - Fix: the label starts at the first number. The Postgres test covers it.
- Finding: the README claimed too much about repeated numbers, and about counting rows before the rebuild.
  - Fix: it now says where numbers cannot show a loss, and to compare the 10-minute marks too.
- Finding: no test covered writing the folder to disk.
  - Fix: `test_the_new_number_and_its_folder_reach_the_disk`

## Restart required

Needs Juniper's yes. The pull rebuilds two services: `orion-sql-writer` and `orion-bus-mirror`, by `scripts/rebuild_affected_services.py --base origin/main --plan`. The pull applies the migration first. While `orion-sql-writer` restarts, what is sent to it on channels that keep nothing is lost.

Start the pull after the row of the last 10-minute mark is stored (about 30 seconds past it), so neither the pull nor the restart falls on a run of the watch.

After it, a session with Juniper present applies Orion's read grant. An unattended session may not. Do this even if the earlier version of the grant was applied:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_orion_ladder_watch_run.sql
```

Then prove it, on athena:

1. `grep -a "run_seq=" logs/orion-substrate-ladder-liveness.log | tail -5` shows `watch run recorded run_seq=<number>`.
2. As `orion_readonly`, before the pull, after the migration and after the grant: how many of the four new columns exist, and how many can be read. It should say 0 and 0, then 4 and 0, then 4 and 4:

   ```sql
   SELECT count(*) AS exist, count(*) FILTER (WHERE has_column_privilege(attrelid, attnum, 'select')) AS readable
   FROM pg_attribute WHERE attrelid = 'orion_ladder_watch_run'::regclass
     AND attname IN ('run_seq', 'run_counter', 'red_checks', 'red_checks_total')
   ```

3. The cron line of the watch and the first `run_counter`, posted on this pull request, so a later counter can be explained.
4. Within 10 minutes of the rebuild, a row with that `run_seq` can be read by `python3 scripts/orion_sql_read.py`, which reads as `orion_readonly`.
5. The counters query of `scripts/README.md`: the first stored number N, and the times of the rows without one. From the pull on there should be N - 1 rows without a number, one for each 10-minute mark. A missing mark is a run lost before the rebuild.
6. The holes query of `scripts/README.md`, with its output. `scripts/orion_sql_read.py` refuses the comment lines, so leave those out and change nothing else.
7. The bus query in `scripts/README.md` lists only the four runs of 06:30, 06:40, 06:50 and 07:00Z on 2026-12-25, plus any run the restart lost.

## Risks / concerns

- Severity: low
- Concern: if the counter file is lost, or the watch moves to another host, counting starts at 1 again. No backup covers the file.
- Mitigation: the new counter has a new name, and the holes query lists the change.
- Concern: `problems`, `could_not_check` and the other older lists still end in "and N more" when they are longer than 64. They hold sentences for reading, not names to count.
- Concern: Orion cannot read the cron log, so Orion cannot tell why a run never reached the bus. The README says so.
- Concern: nothing checks that a host has only one counter. Two in use show in the counters query as two names whose times overlap.
- Concern: a check that was renamed or removed stops appearing in `red_checks`, just as one that recovered does. The row does not list which checks ran.
- Concern (not from this PR): the bus mirror has heard nothing for over 30 seconds many times since 2026-12-24, which makes the bus record incomplete: issue #5940. It was 39 of 286 buckets in the 24 hours to 16:19Z. `sent` above `stored` is still proof there, because counts can only be too low. What it weakens is "never reached the bus".
- Concern: `run_seq` has no unique index, on purpose: it would refuse a real row whose number was given out twice. The holes query shows such a pair as `lost` below zero.
- Concern (not from this PR): no check fails when a merged read grant is not applied: issue #4040.
- Concern: the table has no pruning. It grows by 144 rows a day, about 53,000 a year.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5934
