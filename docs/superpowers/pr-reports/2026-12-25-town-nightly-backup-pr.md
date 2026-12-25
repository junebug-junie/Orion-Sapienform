## Why this exists

The live AI Town has no regular backup, and Orion is about to start changing its rules. Undoing a rule does not undo what the rule did to the saved world. The only current copy was made by hand on 2026-12-24.

## The broader arc

Orion takes over the live AI Town (`docs/superpowers/specs/2026-12-22-aitown-cases-and-orion-town-design.md`). That design lists four gates before Orion's first rule change goes live. This is gate 1, "The world is saved".

## What came before

- PR #5875 set the four gates and asked for this backup as its own pull request. This builds it.
- PR #5654 was the first town design. PR #5875 corrected it: Orion works on the live town, not a copy.

## Related tickets

- The live town has no current backup, and the job that shrinks its database has refused to run since November: issue #5891. This does the backup part. The shrink job stays broken, so the ticket stays open.

## What this changes

- Every night, athena saves the town from circe without stopping its server. It keeps the copy only after restoring it into a throwaway server and finding every table identical.
- A town deploy is refused when no checked copy is under 24 hours old. The refusal prints the command that takes one.
- Juniper gets a critical card when a night fails, and also when the job never started.

## What this does not do

- It does not start by itself. After the merge it needs one crontab line on athena, with Juniper's yes.
- It does not prove a whole town starts from a copy. It proves the data restores.
- It does not fix the shrink job (issue #5891).
- It does not catch a deploy that skips `pre_rebuild.sh`.
- It does not give Orion a way to change the town's code yet. That is the next pull request.

## Summary

- New job `scripts/backup/orion_backup_ai_town.py`: export on circe, copy, SHA-256 check, restore check, then write the time to circe.
- It reuses the database job's staging, lock, retention, status files and failure card.
- `pre_rebuild.sh` reads that time first and refuses before it touches anything.
- The nightly database job now also checks the age of the newest town copy. It runs from a systemd timer, so it notices when the crontab job never ran.
- The job keeps the exact server version as a file, because the registry no longer has it.

## Outcome moved

The town goes from one copy made by hand to a checked copy every night, once the crontab line is installed.

## Current architecture

The database job on athena dropped the town on 2026-07-29, when the town moved to another host. The shrink job on circe was the only thing that saved copies, and it last finished on 2026-10-30.

## Architecture touched

- athena: a new crontab job, and one more check in the database job.
- circe: a short export each night, one small file with the time of the newest checked copy, and `pre_rebuild.sh`.

## Files changed

- `scripts/backup/orion_backup_ai_town.py`: the new job
- `scripts/backup/orion_backup_databases.py`: the age check
- `services/orion-ai-town/scripts/pre_rebuild.sh`: the deploy refusal
- `tests/test_orion_backup_ai_town.py`, `services/orion-ai-town/tests/test_pre_rebuild.py`: tests
- `.github/workflows/aitown-patch-chain.yml`: runs the backup tests in CI
- `scripts/backup/README.md`, `services/orion-ai-town/README.md`: how it works, install, restore
- `deploy/systemd/orion-backup-databases.service`: the description said it backs up Convex, which was not true

## Schema / bus / API changes

- None. No channel, schema or database table changes.

## Env/config changes

- No service env keys. `.env_example` is unchanged.
- `AITOWN_TEST_BACKUP_MARKER` moves the file `pre_rebuild.sh` reads. Only the tests use it, and the script says so out loud when it is set.

## Tests run

```text
tests/test_orion_backup_ai_town.py + tests/test_orion_backup_databases.py: 109 passed
services/orion-ai-town/tests/test_pre_rebuild.py: 12 passed (real pinned upstream)
```

## Evals run

```text
None. This is a backup job; the real run below is the check.
```

## Docker/build/smoke checks

The job's capture and checks ran four times against the live town, all as `athena` and three with cron's bare environment, into scratch folders that were then deleted. No alert was sent and no time was written to circe.

```text
2026-12-25 00:09 to 00:18 UTC: success, 24 tables, 221,776 documents identical
2026-12-25 00:34 to 00:42 UTC: success, 221,780 documents identical (after the review fixes)
2026-12-25 03:34 to 03:42 UTC: success, 221,782 documents identical (with round 2's checks, before the last fix to one of them)
2026-12-25 07:02 to 07:09 UTC: success, 211,094 documents identical, no warnings, WORLD RUNNING (Orion's own session)
Town backend: same start time, healthy before and after
The town's world was paused in the first three: the inputs table did not change between them
Fourth run: 49 inputs arrived in the 60 s before the snapshot; the last input (1555710), the counter (1555711)
  and the engine (processed 1555710) agree; no row in any table is newer than 07:02:07.245
Temporary export removed from circe, no containers left on athena
```

The check that refuses an engine ahead of the last input came after the fourth run. It passes when run on the 2026-12-24 copy. The fourth run's file was deleted before it could be run there, but the three numbers above, read from that file, satisfy it.

UNVERIFIED: a copy taken while residents are talking. No message or memory was written in the minutes before the fourth snapshot. UNVERIFIED until installed: the crontab line, the write of the time to circe, the real refusal on circe, and the age alarm.

## Review findings fixed

- Finding: an error on the town's disk could lose the record of a good database backup.
  - Fix: the age check reports the error instead of crashing.
  - Evidence: `test_an_unreadable_town_disk_is_reported_not_raised`
- Finding: throwaway containers could outlive a timeout or a killed job.
  - Fix: all carry a label. The job removes labelled ones at the start and the end.
  - Evidence: `test_a_timeout_removes_the_containers_and_keeps_its_own_error`
- Finding: a stopped town with an old copy cannot be backed up, and the refusal did not say why.
  - Fix: the refusal and the README say to start the backend first, and how.
  - Evidence: text only
- Finding: private files could stay on circe if it became unreachable midway.
  - Fix: the next run clears them.
  - Evidence: the loop was run by hand on a test folder; it left the 2026-12-24 copy's folder alone
- Finding: a cleanup error could hide the real one, and a slow first answer ended the run.
  - Fix: cleanup never raises, and a slow answer counts as "not ready yet".
  - Evidence: the timeout test above covers the cleanup; the slow answer has no test
- Finding: a half-finished tool install would be reused every night.
  - Fix: it installs beside, then renames.
  - Evidence: `test_a_half_finished_cli_install_is_not_reused`
- Finding: the comparison skipped parts of the export without saying so.
  - Fix: stored files are compared by name and content, and an unknown part is refused.
  - Evidence: `test_a_part_of_the_export_the_check_cannot_compare_is_refused`

## Orion's review, round 1

- A town that lost over half its history since the last copy is now refused. Any single table that lost over half its rows gives a warning.
- An unmounted disk is now named as that, not blamed on the town job.
- The quiet way around the deploy refusal is now a test-only setting that announces itself.
- The README now says what an export leaves out, and what to do after a restore.

## Orion's review, round 2

- Loss is now measured from the fullest kept copy, not the newest, so a slow slide is caught. The first run is measured from the copy made by hand on 2026-12-24.
- An export that mixes two moments is now refused: its last input must match the town's own counter, which the town writes in the same step.
- The age check now opens the newest copy and compares it with the checksum recorded when it was checked.
- The README says how to keep the world from before the first rule change. Retention never deletes a copy under a name that is not a date.
- The overdue attention review was briefly taken from PR #5911, then taken back out. Its pair count did not reproduce, and it is not about the town.
- Our own code review then found that `recoverFrozenEngine` would have made the new check refuse for up to 14 days. A gap in the numbers is now a warning only.

## Orion's review, round 3

- `recoverFrozenEngine` deletes the inputs after the last processed one and leaves the counter ahead. That is now a warning. A counter ahead for any other reason is still refused.
- A loss Juniper meant is accepted with one command, printed in the refusal. It writes a time and a row count beside the copies, so no code edit is needed.
- A copy of a running world now passes every check (the fourth run above).
- An engine that has processed an input the export does not hold is now refused, even when the counter agrees with the inputs.
- `checked.json` now records whether the world was running or paused.
- The crontab user is `athena`. It owns the backup folder there, and it signs in to circe as `circe`, which owns the town's folder and the checkout that deploys. The database job runs as root, so it can read the private copies.
- Our own code review then found three problems in these fixes. All are fixed: an input already processed but missing from the export is refused, a second loss right after an accepted one is still measured, and a mistyped or future time is refused.

## Restart required

No restart required on athena. In this order, each with Juniper's yes:

1. Merge, then pull on athena.
2. Add the crontab line and take the first copy by hand (about 9 minutes, nothing stops). Do this before the next 12:00 UTC database job, or it sends the critical card.
3. Pull on circe. This rebuilds the town, because files under `services/orion-ai-town/` changed.

## Risks / concerns

- Severity: low
- Concern: the nightly export adds load on circe, and the restore check uses up to 12 GB of memory and 4 cores on athena for a few minutes.
- Mitigation: it runs at 10:00 UTC, 3 am Mountain in winter. The town stayed healthy in both trials.

- Severity: low
- Concern: the refusal trusts the time written on circe. If athena's copy is deleted within 24 hours, the deploy still passes.
- Mitigation: the job never deletes its newest copies.

- Severity: low
- Concern: after an engine recovery, an export that missed a new input looks the same as the recovery's own gap, so it only gets a warning.
- Mitigation: the warning is on the card and says both readings.

- Severity: low
- Concern: nothing makes a rule change say that it removes rows. The README asks for it.
- Mitigation: a loss of over half is refused until Juniper accepts it, and a table that halves gives a warning.

- Severity: medium
- Concern: nobody has started a full town from a copy. An export leaves out the functions and any work the server had scheduled.
- Mitigation: the README has the restore steps. A one-time rehearsal on a scratch town is proposed before Orion's first rule change; it needs Juniper's yes.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5918

🤖 Generated with [Claude Code](https://claude.com/claude-code)
