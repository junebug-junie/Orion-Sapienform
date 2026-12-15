## Why this exists

Three things that run after every pull have been locked out of the database since 2026-12-12: the check on what Orion's read-only login can see, the check that its view is complete, and the script that applies new database migrations. Nothing reported it except a line in the deploy log. The database now accepts its admin login only from the `postgres` system user, and these scripts ran as `root`.

## The broader arc

This is cleanup after the first step of giving each service its own database login (`docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`). That arc is trying to retire the one all-powerful login that most services share.

## What came before

- PR #5020 wrote the new login rule and warned that plain `docker exec` would stop working. The rule went live; these scripts were not updated.
- PR #5149 fixes the same cause in the nightly database backup. The two can merge in either order.

## Related tickets

- The deploy checks cannot read the database: Fixes #5102.
- Once the check could read again, it failed for a real reason: Orion's read login can see a table no grant file names. That is issue #4918, still open, and it has today's output.
- About 60 replay scripts still use the refused login. That is issue #5150.

## What this changes

- The deploy checks read the database again, so a wrong grant shows up as a wrong grant.
- A new database migration can apply itself after a pull again. None is stuck today: the live check finds nothing missing.
- The apply commands that the tools print for a person work when pasted.
- The outage script can flush the database before a planned power-off again. It was failing quietly.

## What this does not do

- It does not fix what the read-login check found (issue #4918). After merge the deploy log will show that failure in place of "cannot read".
- It does not change the replay scripts or old SQL file headers (issue #5150).
- It does not change any service's login or any database setting.

## Summary

- `docker exec -u postgres` in nine deploy-path files.
- A test that refuses the old form in those files.
- One note in `docs/agent-contract/docker-deploy.md` with the working command.

## Outcome moved

Deploy log: `READONLY_VIEW failed reason=read_failed` and `BLIND_GATE failed reason=db_unreadable` become real results.

## Current architecture

The post-pull run on athena calls each script, which runs `psql` inside `orion-athena-sql-db`.

## Architecture touched

Host scripts, plus the printed command in `orion/sql_migration_drift.py`. No service behavior, bus channel or schema.

## Files changed

- `scripts/apply_post_pull_migrations.py`: applies migrations after a pull
- `scripts/check_orion_readonly_view_live.py`, `scripts/check_orion_readonly_blind_live.py`, `scripts/check_cortex_census_view_live.py`: deploy checks
- `scripts/rebuild_services_from_git_diff.sh`, `orion/sql_migration_drift.py`: printed apply commands
- `scripts/outage_power.sh`: flush before power-off
- `scripts/session_roundup_recon.py`, `scripts/claude_tools_consent_report.py`: hand-run reports
- `docs/agent-contract/docker-deploy.md`: working command
- `tests/test_postgres_superuser_exec_login.py`: new test; five existing tests updated

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none beyond the login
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
deploy, migration, read-role and rebuild tests (about 20 files)    pass
```

## Evals run

```text
None. These scripts have no eval harness; the live runs below stand in.
```

## Docker/build/smoke checks

```text
check_orion_readonly_view_live.py     ok: all 25 columns, orion_readonly can SELECT it
check_cortex_census_view_live.py      ok: rows=15 match=yes
check_orion_readonly_blind_live.py    reads the database; exit 1 on issue #4918's findings
check_sql_migrations_applied.py       every object the migrations declare is present
apply_post_pull_migrations.py         not run live; its exact login form works. Applying one is UNVERIFIED until the next migration.
```

## Review findings fixed

- Finding: the new test missed single-quoted lists and wrongly flagged `--user postgres`.
  - Fix: both handled.
  - Evidence: new cases in `tests/test_postgres_superuser_exec_login.py`
- Finding: a rebuild test still faked the old printed command.
  - Fix: updated.
  - Evidence: `tests/scripts/test_rebuild_services_from_git_diff.py`
- Finding: six hand-run tools and two comments still show the old form.
  - Fix: added to issue #5150.
  - Evidence: the issue text
- Finding (Orion, round 1): the migration step could fail every deploy and nobody would be told.
  - Fix: each deploy logs `MIGRATION_APPLY ok|deferred|failed`, and two same failures are reported at session start.
  - Evidence: `test_an_applier_that_cannot_log_in_twice_is_reported`
- Finding (Orion, round 1): the outage script hid the reason a database flush failed.
  - Fix: it prints the first error line.
  - Evidence: `bash -n` and `outage_power.sh down --dry-run`; the failing path was not run.
- Finding (Orion, round 2): a missing migration script logged nothing.
  - Fix: it logs `MIGRATION_APPLY failed reason=helper_missing`.
  - Evidence: `bash -n`; that path has no test.
- Finding (Orion, round 2): the new note could be read as "use the superuser login for anything".
  - Fix: the note now says when to use it, and to use the service's own login otherwise.
  - Evidence: `docs/agent-contract/docker-deploy.md`
- Issues opened from this review: #5177 (stuck deploy steps reach no person), #5178 (prove the applier on the first real migration), #5163 (nothing checks the live login rule), #5164 (the blind gate's fix line).

## Restart required

```text
No restart required. The rebuild planner lists no service for these files.
```

## Risks / concerns

- Severity: low
- Concern: a new deploy script could use the old form. The test covers a named list.
- Mitigation: issue #5150 widens the list in batches.
- Issues closed by this: #5102. Issues opened: #5150.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5151

🤖 Generated with [Claude Code](https://claude.com/claude-code)
