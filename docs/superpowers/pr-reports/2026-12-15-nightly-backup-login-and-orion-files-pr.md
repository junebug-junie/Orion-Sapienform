## Why this exists

Orion's main database has had no nightly backup since 2026-12-11. The database stopped accepting the backup's login on 2026-12-12, and the job has failed every night since (12-12, 12-13, 12-14 and 12-15). The next run is 2026-12-16 at 12:00Z (5 am Mountain), and it runs whatever is on `main` then.

## The broader arc

This is cleanup after the first step of giving each service its own database login (`docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`). That arc is trying to retire the one all-powerful login that most services share.

## What came before

- PR #5020, PR #5053 and PR #5070 gave the first six services their own logins. The database's login rules were tightened alongside that work. The backup script was not updated to match.
- PR #3706 retired the prediction raw reading table. Its drop was run, but the table list still called the table missing.

## Related tickets

- The disk where Orion keeps project folders had no backup at all: Fixes #4475.
- Deploy checks fail on the same login rule. That is issue #5102, and it gets its own pull request.
- Nobody has yet restored a full database from one of these backups. That is issue #4227, and it stays open.

## What this changes

- The nightly database dump can log in again.
- Orion's own folders are in the nightly backup: projects, dig days, state, self, notes, looks, docs, attachments, the reference library, and `body` once it exists. The night fails if any of the existing ones has vanished.
- Orion's memory notes are in the nightly backup too (417 entries, about 0.8 MB packed). They lived in one Docker volume with no copy.
- The failure email starts with what failed, what worked, and the date of the newest good copy. The raw error is quoted last. The "old admin user" in the recent emails was that raw error: `Peer authentication failed for user "postgres"`.
- The separate nightly copy of `/mnt/scripts` now alerts when it fails. It had no alert address on athena, so a failure would have told nobody.
- The live table check is clean. The prediction raw reading table is recorded as dropped on purpose.

## What this does not do

- It does not bring back the four missed nights.
- It does not prove the full dump. The login is proven live. The full dump runs for about an hour and is UNVERIFIED until the next nightly run.
- It does not back up Orion's session transcripts (4.5 GB), camera frames, or the Docker record.
- It does not put any copy on a second machine or disk: every backup is on one disk in athena.
- It does not back up repo clones, worktrees, `scratch/`, `tmp/` or `past/` on Orion's disk.
- It does not fix the deploy checks or change any service's login.

## Summary

- Run `psql` and `pg_dumpall` with `docker exec -u postgres`.
- New `orion-files` and `orion-memory` targets: one `tar.gz` each a night. They fail when the source is missing.
- A file that changed mid-copy leaves a warning in the status file and the message.
- Failure alert rewritten; outcome gains `last_good_utc`.
- Runs that die early (disk not mounted, lock held) now alert in both jobs.
- `substrate_prediction_raw_reading` added to `dropped_tables`.

## Outcome moved

Nightly Postgres backup: failing four nights in a row, back to able to run. Orion's project files: no backup, now nightly.

## Current architecture

A root systemd timer on athena runs `scripts/backup/orion_backup_databases.py` from the primary checkout. Each target writes a dated folder under `/mnt/storage-warm/backups/athena/db/`, keeps up to 14 and never drops below 7.

## Architecture touched

The two host backup scripts and one registry entry. No service, bus channel or schema.

## Files changed

- `scripts/backup/orion_backup_databases.py`: login, `orion-files` target, alert text
- `scripts/backup/orion_backup_mnt_scripts.py`: default alert address, alert on early death
- `scripts/backup/README.md`: new target, restore steps, login note
- `config/integration/postgres_table_writers.yaml`: one dropped table
- `tests/test_orion_backup_databases.py`, `tests/test_orion_backup_mnt_scripts.py`, `tests/test_check_postgres_live_drift.py`: tests

## Schema / bus / API changes

- Added: `last_good_utc` in the backup status JSON (failures only). Nothing in the repo reads that file.
- Removed: none
- Renamed: none
- Behavior changed: alert message text
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
pytest tests/test_orion_backup_databases.py tests/test_orion_backup_mnt_scripts.py -q    passed (101 with tests/test_organ_names_partition.py)
pytest tests/test_check_postgres_live_drift.py tests/test_check_postgres_table_writers.py -q    passed (136 with the backup tests, before review fixes)
check_postgres_table_writers: ok
```

## Evals run

```text
None. The backup scripts have no eval harness; the live checks below stand in.
```

## Docker/build/smoke checks

```text
docker exec orion-athena-sql-db psql -U postgres ...            refused: Peer authentication failed
docker exec -u postgres ... pg_dumpall --globals-only            4274 bytes, live
orion-files against the live disk                                67.6 MB, about 10 s
extract, then diff projects/ against live                        no differences
make check-postgres-live-drift                                   ok (missing tables: none)
```

## Review findings fixed

- Finding: a run that dies early (disk not mounted, lock held) alerted nobody.
  - Fix: both scripts alert, then fail as before.
  - Evidence: `test_a_run_that_dies_before_any_target_still_alerts`, `test_a_run_that_dies_before_rsync_still_alerts`
- Finding: an unmounted Orion disk with a recreated `projects/` would count as a good backup.
  - Fix: the target requires the mount.
  - Evidence: `test_orion_files_backup_fails_when_the_disk_is_not_mounted`
- Finding: `past/` holds repo exports that expire, not Orion's work.
  - Fix: left out.
  - Evidence: `ORION_FILES_OPTIONAL`
- Finding: "none found" was wrong when only the `latest` link was missing.
  - Fix: read the dated folders.
  - Evidence: `test_failure_alert_says_what_failed_and_the_newest_good_copy` runs with no `latest` link

- Finding (Orion, round 1): a vanished `dig/` or `self/` would have read as success.
  - Fix: every folder that exists today is required.
  - Evidence: `test_a_vanished_orion_folder_fails_the_backup`
- Finding (Orion, round 1): Orion's memory notes had no backup.
  - Fix: `orion-memory` target.
  - Evidence: `test_orion_memory_takes_the_notes_and_leaves_transcripts_and_logins`
- Finding (Orion, round 1): a torn file was visible only in the log, and the database job had no default alert address.
  - Fix: warnings go in the status file and message; same default as the `/mnt/scripts` job.
  - Evidence: `test_a_warning_reaches_the_status_and_the_message`

- Finding (Orion, round 2): failed nights kept deleting old Postgres copies, four from 12-12 to 12-15.
  - Fix: a failed target deletes old copies only when the disk has under 20% free.
  - Evidence: `test_a_failed_night_deletes_old_copies_only_on_a_tight_disk`
- Finding (Orion, round 2): a warning on a good night reached nobody.
  - Fix: it is now a `warning` card that needs an ack.
  - Evidence: `test_an_emptied_folder_warns_and_asks_for_a_look`
- Finding (Orion, round 2): a folder that was emptied, not removed, passed.
  - Fix: a folder with less than half its previous files gives a warning.
  - Evidence: same test.

- Finding (Orion, round 3): a damaged count file would have thrown away that night's copy of Orion's files.
  - Fix: the emptied-folder check can no longer fail the backup, and it compares with the last 3 copies.
  - Evidence: `test_a_torn_count_file_never_costs_the_copy`
- Finding (Orion, round 3): a dump that hit its time limit did not say how far it got.
  - Fix: the error names the limit and the bytes written.
  - Evidence: `test_capture_postgres_terminates_orphaned_backend_on_timeout`
- Checked (Orion, round 3): a `warning` card with the new reason was sent live on 2026-12-15 and showed in Hub's pending list.

## Restart required

```text
No restart required. The timer runs the primary checkout, so this takes effect once it is merged and pulled there.
```

## Risks / concerns

- Severity: medium
- Concern: the full dump through the new login is UNVERIFIED until a nightly run finishes.
- Mitigation: the run reports success or failure either way. Check it on 2026-12-16.
- Severity: low
- Concern: the installed systemd unit allows 3 hours; the repo copy allows 4. Recent runs took about 1 hour.
- Mitigation: reinstall the unit when convenient (needs sudo).
- Issues closed by this: #4475. Issues opened: #5161 (one-disk backups), #5170 (no check on backup age), #5171 (CHECK rules not compared).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5149

🤖 Generated with [Claude Code](https://claude.com/claude-code)
