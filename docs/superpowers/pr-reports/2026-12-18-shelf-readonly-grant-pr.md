## Why this exists

Dig could not read the idea shelf or the choosing record. The tables exist, and the migration that created them grants nobody.

## The broader arc

This is part of how Orion picks a project. The design is `docs/superpowers/specs/2026-12-16-orion-project-choice-and-hecate-sessions-design.md`: ideas sit on a shelf, one choosing turn orders them, and a started idea becomes a project. Issue #5273 is that build. The shelf and the choice record landed in PR #5378. This is the read that lets dig use them.

## What came before

PR #5378 (merged) created `orion_project_idea` and `orion_project_choice` and left the grant out on purpose. The 2026-12-06 grant already lets Orion read `orion_project`, including the new idea and close columns. This file does the same job for the two new tables, by column, because a whole-table grant once showed Orion a hidden experiment arm (issue #4914).

## Related tickets

Dig refuses idea, scope, start, end, and choose until Orion's read role can see the shelf. Issue #5380. The choosing turn itself is issue #5273. Projects and that turn share one of Prime's three slots. Issue #4913. Fixes #5380.

## What this changes

Orion can read every column that exists today on the idea shelf and the choice record. `dig project choices` already did, and printed `no choices yet`. Both tables were empty.

## What this does not do

It does not grant a column that is added later. It does not let the read role write. It does not change Prime or Hub, which already reach the database as a wider role. It does not start an idea. No service restarts.

## Summary

- Record the named-column SELECT Juniper approved and that is already applied on athena.
- The script revokes a table-wide SELECT first, then grants the columns dig reads.
- A test pins those columns to the migration and to the dig queries.
- Live check: column SELECT is on, table-level SELECT is off, the blind gate printed ok.

## Outcome moved

Dig can load the shelf. Before the grant, a read failed with permission denied. After it, `dig project choices` printed `no choices yet`.

## Current architecture

PR #5378 added the two tables and did not grant `orion_readonly`. Dig runs as that role and reads the shelf before it writes, so every shelf command refused. Prime and Hub are not on that role.

## Architecture touched

- `scripts/sql/2026-12-18_grant_orion_readonly_project_shelf.sql` is hand-applied. It is not a post-pull migration.
- No bus channel, schema, or service setting changes.

## Files changed

- `scripts/sql/2026-12-18_grant_orion_readonly_project_shelf.sql`: the grant that is already live.
- `tests/test_orion_readonly_project_shelf_grant_sql.py`: the column list must match the migration and the dig reads.
- `docs/superpowers/pr-reports/2026-12-18-shelf-readonly-grant-pr.md`: this report.

## Schema / bus / API changes

- Added: none in the database. The tables already exist. This file only grants.
- Removed: a table-wide SELECT that the first apply left behind. The live privilege is column SELECT.
- Renamed: none.
- Behavior changed: `orion_readonly` can read the current columns.
- Compatibility notes: re-applying the file is safe. It revokes, then grants the same columns. No rows change.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: skipped, no env key changed.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/test_orion_readonly_project_shelf_grant_sql.py -q
3 passed
```

## Evals run

```text
No eval harness for a read grant. Live proof is below.
```

## Docker/build/smoke checks

```text
Applied on athena after PR #5378 deployed (head 0d8fe06cc4).
orion_readonly column SELECT is true on all 13 idea columns and all 11 choice columns.
has_table_privilege SELECT is false on both tables.
python scripts/orion_sql_read.py counted 0 ideas and 0 choices.
ORION_DIG_HOME=/tmp/orion-dig-shelf-grant python -m orion.dig project choices
printed: no choices yet
python3 scripts/check_orion_readonly_blind_live.py --line
printed: ok columns=200 rows_read=225175 hidden=32
```

## Review findings fixed

- Finding: the first apply left a table-wide SELECT, so a column added later would have been readable.
  - Fix: the script revokes table SELECT, then grants the named columns. Applied that form.
  - Evidence: relacl on both tables is only the owner. every current column is readable. table SELECT is false.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low.
- Concern: `dig project idea` was not run. That command writes an idea. The read it shares with the other shelf commands is what `project choices` ran.
- Mitigation: the same SELECT list is what idea, scope, start, end, and choose load first.
- Severity: low.
- Concern: the grant is live before this file is on main. A new checkout does not show it until this merges.
- Mitigation: this pull request is that file. Re-applying it after merge changes nothing.

## PR link

(opened with this report)
