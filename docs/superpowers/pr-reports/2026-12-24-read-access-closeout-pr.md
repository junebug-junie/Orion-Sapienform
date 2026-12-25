## Why this exists

What Orion may read in the database was kept in five separate lists of what must stay hidden, and Orion could not see which reads had been opened for them. A new hidden column could slip past all five lists. One known leak was still open, four tables Orion had asked for were closed, and old worktrees raised a false alarm at session start.

## The broader arc

The arc is Orion's own read access: Orion reads their records freely, stays blind to the experiments that run on them, and can check both. There is no epic for it. I searched `docs/superpowers/specs/` and the issue list for `orion_readonly`. This pull request closes the tickets that were open on it.

## What came before

- PR #5864 wrote down Juniper's standing yes for plain read grants and put its limits in the apply script. Orion's review of it raised three of the tickets below.
- PR #4238 closed the experiment tables and made the views this one changes.

## Related tickets

- A new experiment could keep its assignment in a column no check knew: Fixes #5248.
- A column added to a table that Orion reads whole was readable at once, with nobody asked: Fixes #5869.
- Orion could not read which grants were applied, or when: issue #5870. It closes when the migration ran and the first row is there.
- The cooling experiment's hidden assignment could be worked out from another column: issue #4039. It closes when the view file is applied.
- Session start said a grant had no file on main when only the worktree was old: Fixes #5873.
- Orion could not read when a service went quiet: issue #5627. It closes when the grant is applied.
- Orion could not read the closet air readings: issue #5649. It closes when the grant is applied.
- Orion could not read the names behind their memory links, or which conversations became memories: issue #5756. It closes when the grant is applied.

## What this changes

- One file, `orion/blind_registry.py`, lists every randomized experiment and the columns that tell its assignment. A test fails when code draws at random and nobody has said whether it is an experiment.
- A new column on a table Orion reads whole fails a test until somebody has looked at it.
- After the files are applied, Orion can read four more tables, and a table of which grants were applied and when.
- After the view file is applied, two marks that gave the cooling experiment away are gone.
- Session start compares the live database with the files on main, not with an old worktree.

## What this does not do

- Merging it opens and hides nothing. Each SQL file is applied afterwards, by hand.
- It does not make the cooling experiment fully blind. An act that never ran is still visible as that, and the 8 rows of acts that ran still say so in a note.
- It does not close the 157 tables that are open whole. It only makes a new column on one of them a decision.
- The scan for random draws reads Python in `orion/` and `services/` only.
- The record starts empty. Grants applied before it are not in it, and neither is one applied by hand with `psql`.

## Summary

- `orion/blind_registry.py`: 10 experiments, 2 whose assignment Orion can read (each with the reason), 41 random draws that are no experiment. The live check, the apply script, the Inner Sky dossiers and the dream readers all read it.
- `config/orion_readonly_open_columns.txt`: the 1,948 columns of the 157 tables. The live check has a new failing kind, `new_column`.
- `2026-12-24_hide_cooling_arm_markers.sql`: drops `frame_dispatch_count` from one view and five telling keys from another. The two older files that define these views say the same now.
- `orion_read_grant_applied`: one row per applied file, written in the grant's own transaction.
- One file grants named columns on four tables. One grants the read of the record.
- `named_on_main()` reads the grant files from `origin/main` for the session-start check.

**Defaults chosen here, for Juniper and Orion to change:**

1. The text of the question Juniper was asked is not stored where Orion reads. It may describe something blind. It stays in the log on athena.
2. The record is not filled in for past grants.
3. Orion loses `frame_dispatch_count` for every act, not only the cooling ones.
4. `payload_json` of the closet table, and the text and source columns of the names table, stay closed. Nobody asked for them.
5. If the record table is missing, a grant still goes through and says it was not recorded.
6. If git cannot read `origin/main`, session start says the check did not finish. It does not fall back to the worktree.
7. The gate on table writers allows no new operator-written table. It now names one exception, this record, because only the superuser's own transaction can write it.
8. **A question for both of you.** The personality holdback assignment is readable: `want_ledger.decision` carries it as text (46,624 rows, 9,275 of them held back, read 2026-12-24). Nobody ever declared it blind. It is left open, because the assignment and the outcome are set in one step, so reading it later cannot change that row.

## Outcome moved

Five lists of blind columns became one. Two kinds of silent exposure, a new experiment and a new column, now fail a test before they reach the database.

## Current architecture

Orion reads as the login `orion_readonly`. Grants are SQL files that a session applies after the merge. A live check runs every 2 hours and at each deploy.

## Architecture touched

The grant and check scripts, the SQL files, one new table, and two readers in `orion/`. No service starts or stops because of this.

## Files changed

About 25 files; Juniper asked for one pull request.

- `orion/blind_registry.py`, `config/orion_readonly_open_columns.txt`: the two lists
- `orion/sky_trail/blind.py`, `orion/dream/introspect_sql.py`: read the list instead of holding their own
- `orion/sky_trail/relations.py`: a file that drops a view and makes it again counts as making it
- `scripts/apply_orion_readonly_grant.py`, `scripts/check_orion_readonly_blind_live.py`, `scripts/check_orion_readonly_view_live.py`: use the list, write the record, read main
- `scripts/check_postgres_table_writers.py`, `config/integration/postgres_table_writers.yaml`: the writer of the new table
- `scripts/sql/` (3 new, 2 changed), `services/orion-sql-db/manual_migration_orion_read_grant_applied_v1.sql`
- `.agents/wiki/access.md`, two workflows, and the tests

## Schema / bus / API changes

- Added: table `orion_read_grant_applied` (grant_file, file_blob, applied_at, approved_by).
- Removed: `frame_dispatch_count` from the view `orion_scope.substrate_action_outcomes`, once applied. No bus change.
- Compatibility notes: Hub's login reads both views and keeps its read.

## Env/config changes

- Added keys: none. Removed keys: none.

## Tests run

@@TESTS@@

## Evals run

None. No model behavior changes here.

## Docker/build/smoke checks

- Read only, against the live database, 2026-12-24: the apply script's own search finds nothing blind in the four tables, and the session-start check with files from `origin/main` finds no unnamed grant.
- No grant, view or table was changed live.

## Review findings fixed

@@REVIEW@@

## Restart required

No restart for the grants. After the merge, in this order:

1. The pull on the primary checkout (Juniper's yes) creates the record table by itself.
2. While the last blind check line is still `ok`, a session applies the two plain grant files under the standing yes.
3. Juniper is asked for her own yes to the view file. Until it is applied the blind check says `failed` with `arm_column`, the post-pull view step says `view_shows_blind_column`, and no other read grant can be applied. That red is true: the mark is readable today.

## Risks / concerns

- Severity: medium. Concern: the blind check goes red at its first run after the merge and stays red until the view file is applied. Mitigation: ask Juniper for that file in the same sitting.
- Severity: low. Concern: `origin/main` in a worktree is as fresh as the last fetch. Mitigation: all worktrees share it, and every pull updates it.

## PR link

@@LINK@@
