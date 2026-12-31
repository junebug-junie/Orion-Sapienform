## Why this exists

The job that clears old events out of the database every minute kept running out of time. After the deploy of 2026-12-30 it failed 10 times in its first 20 minutes, and it failed again whenever something else was reading the disk hard. When it fails, rows pile up past their 3-day limit.

## The broader arc

No broader arc found. Searched `docs/superpowers/specs/` for postgres, retention and database, and the issue list for retention, statement timeout and slow disk. This is one piece of finding out why the live database is slow at its own upkeep.

## What came before

- PR #1737 made this cleanup work again and set the batch to 1,000 rows, because looking up each row by its id was slow. This removes that lookup.
- PR #1759 moved the cleanup to a 60-second timer and a 3-day window. The timer and the window stay the same.
- PR #1780 made the timer the only cleanup path and capped a whole cycle. The caps stay the same.

## Related tickets

- The GPU pool holds its lock while it waits on slow database writes, and nobody knows why they are slow: issue #5195. It uses the same database. This change is not shown to help it.

No ticket was filed for the cleanup failures.

## What this changes

The cleanup should finish within its limit much more often, also while other jobs read the disk. Old events should leave on time. Orion sees no difference in what they can read.

## What this does not do

- It does not make the disk faster. Postgres is on one spinning disk, and other heavy readers stay slow.
- It does not speed up the check for hidden experiment labels, which can still run out of time after a deploy.
- It does not raise any timeout, batch size or cycle cap.
- It does not fix `substrate_reduction_receipts`, which has not been vacuumed since 2026-12-19 and holds about 8.3 million dead rows. That is a separate change.
- The new delete has not run on the live database. Its live speed is `UNVERIFIED`.

## Orion's review

Orion is for deleting by address. Their approval depends on the speed on the live database, which can only be measured after the deploy: [review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6096#issuecomment-8241230746).

## Summary

- `_batch_delete_sql` deletes rows by their address (`ctid`), taken from the `created_at` index, in place of looking each random id up again.
- All 14 tables that share this cleanup get the new form.
- Two new tests run against a real Postgres, and CI fails if they are skipped.
- Comments that described the old lookup as current are corrected.
- Each delete batch now logs how long it took (`batch_sec`), and a small script turns the log into a pass or a reopen.

## Outcome moved

Failure mode: `grammar_events_retention_failed ... canceling statement due to statement timeout`.

Read-only measurements on the live database, 2026-12-30, 1,000 rows each, timed as SELECTs:

| Step | Time |
|---|---|
| find rows by `created_at` | 5 to 12 ms (5 runs) |
| find rows, then look each up by id | 5.0, 14.3 and 17.0 s |
| the same, with the rows' own pages already in memory | 6.3 and 12.4 s |

The limit is 10 s. In one-second samples of the live delete, 195 of 196 were waiting on a disk read.

## Current architecture

`DELETE ... WHERE id IN (SELECT id ... ORDER BY created_at LIMIT n)`. The inner part used the `created_at` index. The outer part then read the primary key index once per row. The ids are random, so on `grammar_events` that was about 820 to 840 pages from disk per 1,000 rows.

## Architecture touched

`orion-sql-writer` cleanup SQL only.

## Files changed

- `services/orion-sql-writer/app/grammar_truth.py`: the delete, and `batch_sec` in its log line
- `services/orion-sql-writer/scripts/retention_report.py`, `services/orion-sql-writer/tests/test_retention_report.py`: the check after the deploy, and its tests
- `services/orion-sql-writer/app/settings.py`, `services/orion-sql-writer/.env_example`: comments only
- `services/orion-sql-writer/tests/test_retention_delete_pg.py`: new Postgres tests
- `services/orion-sql-writer/tests/test_grammar_truth.py`: SQL shape assertion
- `.github/workflows/orion-sql-writer-tests.yml`: runs the new tests, must not skip

## Schema / bus / API changes

None.

## Env/config changes

No key added, removed, renamed or changed. One comment line in `.env_example`.

## Tests run

```text
ORION_TEST_PG_URI=<throwaway postgres:15> pytest test_retention_report.py test_retention_delete_pg.py test_grammar_truth.py test_grammar_retention_periodic.py
87 passed

The same Postgres tests with the old SQL put back: 1 failed (test_the_delete_never_reads_the_random_id_index), 1 passed
```

## Evals run

None. There is no eval for the cleanup. The check after the deploy is below.

## Docker/build/smoke checks

Not run. No Dockerfile, requirement or compose change.

### Check after the deploy

The counts come from the system journal (`/var/log/journal`, read with `journalctl CONTAINER_NAME=orion-athena-sql-writer`). It keeps lines across a container rebuild, but only about the last 15 hours. So a day is saved as two 12-hour files, and `services/orion-sql-writer/scripts/retention_report.py` counts both. The command is at the top of that script.

It says `PASS` or `REOPEN`. The limits are a judgement, set before the new delete ran live:

| Measure, over a day (at least 1,000 runs) | Old delete, 15.2 h to 2026-12-31 03:20 UTC | Reopen above |
|---|---|---|
| `grammar_events` runs that failed | 133 of 790 (16.8%) | 2% |
| the same, while the label check ran | 20 of 46 (43.5%) | 10% |
| `grammar_events` seconds per batch, 95th percentile | not logged | 5 s |
| longest stretch with old `grammar_events` rows left over | 7,492 s | 600 s |
| the same for `grammar_edges`, `grammar_atoms`, `substrate_organ_emissions` | 236, 240, 342 s | 600 s |
| `grammar_edges` runs that failed | 1 of 790 | 1% |
| `grammar_atoms` runs that failed | 3 of 790 | 1% |
| `substrate_organ_emissions` runs that failed | 3 of 790 | 1% |

The old window holds a bad stretch: 67 of the 133 failures were between 12:00 and 14:00 UTC. The nightly database backup starts at 12:00 UTC and ran until 14:06 that day. The disk under Postgres read 11 to 18 MB/s in those two hours on each of the last five days, against 1 to 6 MB/s in the hours around them (up to 9 MB/s after 14:00 on 2026-12-30). So a `PASS` needs a run in every hour of the UTC day, and the script prints the window it counted. A timed-out batch rolls back, so a slow delete leaves old rows in place and loses nothing.

## Review findings fixed

- Finding: CI never ran the new Postgres tests.
  - Fix: a CI step with its own database that fails when they skip.
  - Evidence: the "Run retention delete Postgres tests" step on this pull request.
- Finding: three comments described the old lookup as current.
  - Fix: marked as measured before this change.
  - Evidence: `settings.py`, `.env_example`.
- Finding: the code comment read as if the new delete had been timed.
  - Fix: it now says the timings are SELECTs.
  - Evidence: `grammar_truth.py`.
- Not fixed, older than this change: the review found no declared index on `created_at` for `substrate_attention_schema`, `substrate_durable_run_state` and `self_signal_outcome_association`. Finding the oldest rows there does not use a `created_at` index. Live on 2026-12-31 that search took 3 to 52 ms on the three tables with their pages in memory, and their cleanup finished 107 of 107 times in about two hours, the slowest in 1.19 s. They are small (2 to 113 MB). The search gets slower as they grow.

## Restart required

`orion-sql-writer` has to be rebuilt. The usual pull after the merge does that, so it can ride with the next planned deploy.

## Risks / concerns

- Severity: low
- Concern: a row's address can change if the row is updated during the delete.
- Mitigation: the address is read and used in one statement, so it cannot point at another row. A row updated at that moment is deleted or left for the next cycle. VACUUM cannot free the address of a row the running statement can still see. Checked on a throwaway Postgres 15: with the delete held open, another session deleted three of its rows, ran VACUUM and inserted three new rows. VACUUM reported "3 are dead but not yet removable", the new rows got new addresses, and all three survived.

- Severity: low
- Concern: pages of old rows that are not in memory still have to be read, so a batch can still be slow.
- Mitigation: the check after the deploy will show it.
