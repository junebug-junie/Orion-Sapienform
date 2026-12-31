## Why this exists

The table of processing receipts had not been cleaned since 2026-12-19, and nobody could tell from the repo. It held about 20,000 rows in use and 8.56 million dead ones, in 8.7 GB, on a disk that is already busy. The cleaning (Postgres calls it a vacuum) had been left to a service that no longer has the right to do it.

## The broader arc

Slow database upkeep: the live Postgres sits on one spinning disk, and its clean-up jobs were running out of time. The arc is to make each job read less instead of giving it longer. No design spec exists for it; I searched `docs/superpowers/specs/` for receipt, retention and vacuum.

## What came before

- PR #6096 made the old-event clean-up delete by row address, so it stops running out of time. This is the second fault found on the same disk.
- A file from the June 2026 host freeze switched automatic vacuum off for this table. This replaces it.

## Related tickets

- The nightly Postgres backup runs out of time on the same disk: issue #6063. Related by cause only; this does not fix it.

## What this changes

- The repo now says what the live database does: automatic vacuum is on for this table.
- It records a calmer setting: a vacuum after 50,000 dead rows, not after about 4,000.
- `orion-substrate-runtime` stops asking for a vacuum that Postgres refuses every time, so that warning leaves the log.
- Orion sees no difference.

## What this does not do

- It does not change the live setting. Settings files are run by hand, and this one waits for Juniper's yes. Until then live keeps the busier setting.
- It does not shrink the 8.7 GB file. New rows reuse the space.
- It does not touch the blind check. PR #6109 does that.
- It does not prove that the frequent vacuums slowed anything. All automatic vacuums together read about 0.8 MB/s in the five minutes I measured.

## Summary

- New `manual_migration_substrate_receipts_autovacuum_on.sql`: autovacuum on, flat trigger of 50,000 for vacuum, insert vacuum and analyze, for the table and its TOAST table.
- The June guard file is marked "undo only", so no tool offers to run it.
- `receipt_pruner.py` no longer runs `VACUUM`.
- `tests/test_receipt_pruner.py` now runs in CI. It did not before.

## Outcome moved

Not measured yet: the setting is not on live. With the setting now on live there were 46 automatic vacuums in the first 3 hours, at times one a minute. The clean-up deletes about 550 rows a minute (43 runs, 118,712 rows, 05:25 to 09:00 UTC), so 50,000 should mean one about every hour and a half.

## Current architecture

The receipt clean-up deletes expired rows every 5 minutes and then ran `VACUUM`. All tables belong to `postgres`, and the service logs in with its own role, so Postgres skipped it with "only table or database owner can vacuum it". Automatic vacuum was off for the table. On 2026-12-31, on Juniper's yes, one vacuum by hand cleared the dead rows in 50 minutes and automatic vacuum went back on with the sibling tables' setting (5% plus 3,000).

That setting is wrong for a table with few rows and a very large file:

- 7,358 dead rows that an older snapshot could still see stayed over the trigger, so a new vacuum started every minute and could not clear them.
- ANALYZE counts dead rows on 30,000 of 1.1 million pages and scales up, so one row becomes 37. It reported 123,814 and 126,899 dead rows, far more than were deleted in that time.

## Architecture touched

`orion-substrate-runtime` (one statement removed) and the storage settings of one table.

## Files changed

- `services/orion-sql-db/manual_migration_substrate_receipts_autovacuum_on.sql`: the setting and why
- `services/orion-sql-db/manual_migration_substrate_receipts_autovacuum_guard.sql`: marked undo only
- `services/orion-substrate-runtime/app/receipt_pruner.py`: no `VACUUM`
- `tests/test_receipt_pruner.py`, `.github/workflows/substrate-neighborhood.yml`: the test, and running it

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the pruner issues no `VACUUM`
- Compatibility notes: none

## Env/config changes

None.

## Tests run

```text
pytest tests/test_receipt_pruner.py tests/test_receipt_retention.py tests/test_sql_migration_drift_gate.py
106 passed
The new pruner test fails with main's version of receipt_pruner.py.
scripts/check_migration_required_by.py: OK
```

## Evals run

```text
No eval covers table storage settings.
```

## Docker/build/smoke checks

```text
Throwaway Postgres 15: guard file, new file, new file again. All ran, and the 12 settings
landed on the table and its TOAST table. The only table lock was SHARE UPDATE EXCLUSIVE.
```

## Review findings fixed

- Finding: a comment edit in `manual_migration_autovacuum_high_churn_tables.sql` would hold back every later migration in the same pull.
  - Fix: edit taken out.
  - Evidence: the file no longer differs from main.
- Finding: the guard file, marked "superseded", would still be offered for running by hand, which switches automatic vacuum off again.
  - Fix: marked as not a migration.
  - Evidence: a dry run of the pull step skips it ("NOT-A-MIGRATION marker") and no longer says to apply it.
- Finding (CI): an older pruner test failed on a freshly started machine. The code took "never ran" as "ran at boot", so an emergency clean-up had to wait up to 5 minutes after the host starts.
  - Fix: the start value now means "never".
  - Evidence: a new test with the clock at 40 s after boot.
- A first version also changed the blind check. PR #6109 already does that, so it was taken out.

## Restart required

`orion-substrate-runtime`, by Juniper's normal pull. Then, only on her yes, the setting:

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_substrate_receipts_autovacuum_on.sql
```

## Risks / concerns

- Severity: low
- Concern: the pull never runs a settings-only file by itself. It will log `NEEDS-HUMAN` for the new file, and may repeat the notice for up to 72 hours, even after it has been run by hand. A later file in the same pull that uses this table would wait for it. No service is refused.
- Mitigation: run it on Juniper's yes, right after the pull.

- Severity: low
- Concern: automatic vacuum was switched off after a host freeze in June 2026.
- Mitigation: the usual cost limits stay on. Postgres used 10.8 of its 16 GB just after the large vacuum by hand. The guard file undoes the setting in one command.

- Severity: low
- Concern: 50,000 is reasoned from the delete rate, not measured.
- Mitigation: after it is applied, count the vacuums over a day.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
