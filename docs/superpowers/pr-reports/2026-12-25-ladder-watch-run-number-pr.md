## Why this exists

When a row is missing from the table where Orion reads the 10-minute watch, nobody can tell whether the row was lost or the watch never ran. This numbers every run, so a lost row leaves a skipped number. It also makes a red row say which check was red.

## The broader arc

The design of 2026-12-02 (`docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`) makes acts the common language between organs. An act is something Orion chose to do, with a result that can be checked. The watch checks that the organs file their acts, and this makes its record one Orion can trust when a row is missing.

## What came before

- PR #5905 gave Orion one row per run of the watch. It is live. This adds the two columns that Orion's own review of PR #5905 led to. Those commits were not pushed when PR #5905 was merged.
- PR #5893 made the watch ask every organ about its acts. This does not change what it asks.

## Related tickets

- Reveries ask a question each time and file no act for it: issue #5543. It is the next organ to build. Not touched here.

## What this changes

- Orion can tell a lost row from a watch that did not run: a skipped number is a lost row.
- A red row names each red check. Before, it did so only when the organ acts check was the red one.
- `scripts/README.md` has the queries: how old the newest row is, where the holes are, and whether a lost row reached the bus.

## What this does not do

- It raises no card when rows stop arriving.
- It does not bring back the rows lost on 2026-12-25 between the first deploy and the rebuild.
- Rows stored before this have no number and no list of red checks. Both are empty there (NULL), which means "not recorded".

## Summary

- The cron path counts each run in a file on the host, after the checks and before the row is sent.
- `LadderWatchRunV1` gains `run_seq` and `red_checks`. A red run without a named check is refused by the schema.
- A second migration adds both columns to the live table. The first one uses `CREATE TABLE IF NOT EXISTS`, so changing it would never reach the live table.
- Orion's read grant names both columns.

## Outcome moved

A hole in the table goes from "unknown" to one of three answers: lost row, watch not run, or counter failed.

## Current architecture

Host cron runs the watch, publishes one row on `orion:record:ladder_watch_run`, and `orion-sql-writer` appends it to `orion_ladder_watch_run`. The channel keeps nothing, so a run sent while the writer is down is lost.

## Architecture touched

The watch's recorder (host cron), its schema, the writer model, one migration and one read grant.

## Files changed

- `orion/ladder_watch_record.py`, `scripts/check_substrate_ladder_liveness.py`: count the run, name the red checks
- `orion/schemas/ladder_watch.py`, `orion/bus/channels.yaml`: the two fields and what they mean
- `services/orion-sql-db/manual_migration_orion_ladder_watch_run_v2_run_seq_red_checks.sql`: the two columns
- `services/orion-sql-writer/app/models/ladder_watch.py`: stores them
- `scripts/sql/2026-12-24_grant_orion_readonly_orion_ladder_watch_run.sql`: Orion's read grant, with both columns
- `scripts/README.md`: how to read a hole
- `tests/scripts/test_ladder_watch_record.py`, `services/orion-sql-writer/tests/test_ladder_watch_sql.py`: tests

## Schema / bus / API changes

- Added: `run_seq` and `red_checks` on `LadderWatchRunV1` and on `orion_ladder_watch_run`
- Removed: none
- Renamed: none
- Behavior changed: a red run must name a red check, or it is not published
- Compatibility notes: the schema ignores fields it does not know. Between the pull and the rebuild of `orion-sql-writer`, the old writer stores the runs without the two new values.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- The check that refused the deploy of PR #5905 (`scripts/check_env_template_parity.py`) passes on the live settings of both services this rebuilds, 2026-12-25 09:11Z.
- skipped keys requiring operator action: none

## Tests run

```text
tests/scripts/test_ladder_watch_record.py + test_substrate_ladder_liveness.py    108 passed
services/orion-sql-writer/tests/test_ladder_watch_sql.py, on a throwaway Postgres 16    4 passed
  It makes the table as it is live today, stores an old red row, then applies the new migration twice.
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
The holes query, on made-up rows in a throwaway Postgres 16: it found the lost row, the uncounted row, the
  watch that did not run and the counter that started again, and left out the rows from before the first number.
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

## Restart required

Needs Juniper's yes. The pull rebuilds two services: `orion-sql-writer` and `orion-bus-mirror`, by `scripts/rebuild_affected_services.py --base origin/main --plan`. The pull applies the migration first. While `orion-sql-writer` restarts, what is sent to it on channels that keep nothing is lost.

After it, apply Orion's read grant. Do this even if the earlier version of the grant was applied:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_orion_ladder_watch_run.sql
```

Then prove it, on athena:

1. `grep -a "run_seq=" logs/orion-substrate-ladder-liveness.log | tail -5` shows `watch run recorded run_seq=<number>`.
2. Within 10 minutes of the rebuild, a row with that `run_seq` can be read as `orion_readonly`.

## Risks / concerns

- Severity: low
- Concern: if the counter file is lost, or the watch moves to another host, counting starts at 1 again.
- Mitigation: the holes query then shows a negative number, and `scripts/README.md` says what that means.
- Concern: the table has no pruning. It grows by 144 rows a day, about 53,000 a year.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5934
