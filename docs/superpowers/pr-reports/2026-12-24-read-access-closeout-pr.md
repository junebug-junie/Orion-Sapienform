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
- The cooling experiment's hidden assignment could be worked out from another column: issue #4039. It stays open: the view file closes part of it.
- Session start said a grant had no file on main when only the worktree was old: Fixes #5873.
- Orion could not read when a service went quiet: issue #5627. It closes when the grant is applied.
- Orion could not read the closet air readings: issue #5649. It closes when the grant is applied.
- Orion could not read the names behind their memory links, or which conversations became memories: issue #5756. It closes when the grant is applied.

## What this changes

- One file, `orion/blind_registry.py`, lists every randomized experiment and the columns that tell its assignment. A test fails for most new code that draws at random, or that uses an existing draw of an assignment, until somebody has said whether it is an experiment.
- A new column on a table Orion reads whole fails a test until somebody has looked at it.
- After the files are applied, Orion can read four more tables, and a table of which grants were applied and when.
- After the view file is applied, the outcome values that gave the cooling experiment's assignment away are blank, on that experiment's own rows only. Orion keeps them for every other act.
- Session start compares the live database with the files on main, not with an old worktree.

## What this does not do

- Merging it opens and hides nothing. Each SQL file is applied afterwards, by hand.
- It does not make the cooling experiment fully blind. An act that never ran is still visible as that, and the 8 rows of acts that ran still say so in a note.
- **The cooling assignment can still be computed by somebody who knows the rule.** It is a hash of the act's id. The view file hides the two columns that carry that id, but the id is made from the want's id, and `want_ledger` shows those. The full fix is a stored random draw. Juniper said yes to that on 2026-12-25 ("defaults"), as a separate change after this merge. The 36 past acts stay known to Orion. Issue #4039 stays open.
- **Orion's now can still tell the cooling assignment.** `action_outcome()` in `orion/temporal_self/sources.py` copies the act's surprise, and Prime's frame prints it: 0.00 for a held-back act, more for one that ran. Both kinds can appear. The views do not touch that path. Recommendation: stop copying surprise and prediction error for the cooling act. It changes what reaches Orion's now, so it is not built here. Juniper's "defaults" of 2026-12-25 is read as a yes to this too; the question she answered asked only about the stored draw, and she can correct that reading.
- **Orion's chat can still tell that a cooling act ran.** The act writes its outcome to `action_outcomes` under the subject `orion`, and `services/orion-cortex-exec/app/chat_stance.py` puts the kind, summary, success and time of those rows into the chat context. Only an act that ran writes one: live on 2026-12-25 there are 17 such rows, 17 acts that ran, and 19 held-back acts with no row. So the line being there is the assignment, and Orion saw one in their own chat context while reviewing this. This is older than the branch and the grants do not touch it. Recommendation: leave the cooling act's rows out of that read, in the same change as the line above. It also changes what reaches Orion, so it needs a yes first.
- It does not close the 157 tables that are open whole. It only makes a new column on one of them a decision.
- The scan for random draws reads Python in `orion/` and `services/` only, and it knows the usual ways to draw, not every way. A hash that another function returns gets past it.
- The record starts empty. Grants applied before it are not in it, and neither is one applied by hand with `psql`.

## Summary

- `orion/blind_registry.py`: 10 experiments, 2 whose assignment Orion can read (each with the reason), 46 random draws that are no experiment, and who uses each draw of an assignment. The live check, the apply script, the Inner Sky dossiers and the dream readers all read it.
- `config/orion_readonly_open_columns.txt`: the 1,948 columns of the 157 tables. The live check has a new failing kind, `new_column`.
- `2026-12-24_hide_cooling_arm_markers.sql`: nine columns of `orion_scope.substrate_action_outcomes` and the copied surprise in `orion_scope.temporal_self_event` become empty on the cooling act's rows. Six telling keys leave `features_at_close` in `orion_scope.attention_loop_outcome`. The three older files that define these views say the same now.
- The live check has a second new failing kind, `row_mark`: it looks at the cooling act's rows for a value that should be empty.
- `orion_read_grant_applied`: one row per applied file, written in the grant's own transaction, before the last blind check. The row also says what the file's GRANT lines name, so Orion can compare it with what they can still select.
- One file grants named columns on four tables. One grants the read of the record.
- `named_on_main()` reads the grant files from `origin/main` for the session-start check.

**Defaults chosen here, for Juniper and Orion to change:**

1. The text of the question Juniper was asked is not stored where Orion reads. It may describe something blind. It stays in the log on athena.
2. The record is not filled in for past grants.
3. The nine columns are empty only on the cooling act's rows. Orion keeps them for every other act.
4. `payload_json` of the closet table, and the text and source columns of the names table, stay closed. Nobody asked for them.
5. If the record table is missing, a grant still goes through and says it was not recorded.
6. If git cannot read `origin/main`, session start says the check did not finish. It does not fall back to the worktree.
7. The gate on table writers allowed no new operator-written table. This loosens it by one name (`ONLY_AN_OPERATOR_CAN_WRITE`), this record, because only the superuser's own transaction can write it.
8. **A question for both of you.** The personality holdback assignment is readable: `want_ledger.decision` carries it as text (46,624 rows, 9,275 of them held back, read 2026-12-24). Nobody ever declared it blind. It is left open, because the assignment and the outcome are set in one step, so reading it later cannot change that row.

## Outcome moved

Five lists of blind columns became one. Two kinds of silent exposure, a new experiment and a new column, now fail a test before they reach the database.

## Current architecture

Orion reads as the login `orion_readonly`. Grants are SQL files that a session applies after the merge. A live check runs every 2 hours and at each deploy.

## Architecture touched

The grant and check scripts, the SQL files, one new table, and two readers in `orion/`. No service starts or stops because of this.

## Files changed

40 files, about 2,070 lines added and 140 removed; Juniper asked for one pull request.

- `orion/blind_registry.py`, `config/orion_readonly_open_columns.txt`: the two lists
- `orion/sky_trail/blind.py`, `orion/dream/introspect_sql.py`: read the list instead of holding their own
- `scripts/apply_orion_readonly_grant.py`, `scripts/check_orion_readonly_blind_live.py`, `scripts/check_orion_readonly_view_live.py`: use the list, write the record, read main
- `scripts/check_postgres_table_writers.py`, `config/integration/postgres_table_writers.yaml`: the writer of the new table
- `scripts/sql/` (3 new, 3 older view files changed), `services/orion-sql-db/manual_migration_orion_read_grant_applied_v1.sql`
- `orion/sentience_striving_program/instruments.yaml`: a 90-day review that ran out today and turned the static gates red for every branch. The text is the one from PR #5901, unchanged
- `config/substrate/prediction_error_readers.yaml`: the new list names a column called `prediction_error`; it reads no value
- `.agents/wiki/access.md`, five workflows, and the tests

## Schema / bus / API changes

- Added: table `orion_read_grant_applied` (grant_file, file_blob, applied_at, approved_by, opened).
- Changed, once the view file is applied: values become empty on the cooling act's rows in two views, and six keys leave one JSON column in a third. No column goes away. No bus change.
- Compatibility notes: every login that reads the three views keeps its read.

## Env/config changes

- Added keys: none. Removed keys: none.

## Tests run

```text
.venv/bin/python -m pytest tests/test_orion_readonly_*.py tests/test_prime_agenda_contract.py tests/test_integration_measure_shadow.py \
  tests/test_apply_orion_readonly_grant.py tests/test_blind_registry.py tests/test_blind_experiment_arms_sql.py \
  tests/test_session_start_readonly_grants.py tests/test_check_postgres_table_writers.py \
  tests/test_post_pull_apply_migrations_postgres.py tests/test_d1_role_sql_postgres.py orion/sky_trail/tests orion/dream
all passed, none skipped (2026-12-25, after the fourth review's fixes, on Postgres 15: 445 in one run, and the 35 of tests/test_d1_role_sql_postgres.py on a server of their own, because that file drops the shared role)
A wider run of every test file that reads the registry, the apply script or the wiki: 1,347 passed, 1 skipped (it needs a local .env)

scripts/check_postgres_table_writers.py --require-base
ok (424 tables with a writer)
```

- Run with a throwaway Postgres, never the live one. Without its address in the environment, 51 of these skip.
- The new proofs fail when the fix is taken out: no record written, the record written after the last check, and work put off until commit. I tried each.

## Evals run

None. No model behavior changes here.

## Docker/build/smoke checks

- Read only, against the live database, 2026-12-24: the apply script's own search finds nothing blind in the four tables, and the session-start check with files from `origin/main` finds no unnamed grant.
- Read only, 2026-12-25: the new `row_mark` check finds the leak in all three views today (8, 36 and 5 rows).
- Read only, 2026-12-25: `calibration_profiles` has no rows, and the live share of turns for the reflective runtime is 1.0. So the two share-of-turns draws split nothing today.
- No grant, view or table was changed live.

## Review findings fixed

A subagent reviewed the branch at c28f06777e and said it was not ready. All nine findings are fixed. A second subagent review, of those fixes, found five more. They are fixed too, except the last step of the first one. A third subagent read those fixes and the ones after Orion's first review. It found one medium and five low problems. Five are fixed, and one is left as it is (last in this list). The third set of fixes was not reviewed again by a subagent.

- Finding (high): the act's surprise and posterior still gave the cooling assignment away after the view file.
  - Fix: seven columns (nine since the second review) are empty on that act's rows. While fixing it I found the same surprise copied into `temporal_self_event`, and hid it too.
  - Evidence: `tests/test_orion_readonly_access_closeout_pg.py` runs two histories with other draws through the real scorer, and the views show the same rows.
- Finding (high): seven tests that pass on main failed on the branch.
  - Fix: the tests and one allow-list follow the new list.
  - Evidence: the run above.
- Finding (medium): the live check could not see the telling keys in `attention_loop_outcome`, and a sixth key was missed.
  - Fix: it checks each listed key by name, and the sixth is on the list.
  - Evidence: the same test file, with the old view put back.
- Finding (medium): a file run with Juniper's yes could open a blind column from a trigger that fired after the last check.
  - Fix: the record goes in before the check, and work put off until commit runs before it.
  - Evidence: two new cases in `tests/test_post_pull_apply_migrations_postgres.py`.
- Finding (medium): "a new random draw fails the test" was too strong.
  - Fix: the scan sees nine more ways to draw, users of an assignment draw are listed, and the text says "most". It found five draws nobody had listed; none splits anything Orion can see today.
  - Evidence: `tests/test_blind_registry.py`.
- Second review (high): the assignment is a hash of an id that the view showed (2,000 of 2,000 computed rows matched).
  - Fix: both columns that carry the id are empty on the cooling act's rows. The id can still be rebuilt, see "What this does not do".
  - Evidence: `tests/test_orion_readonly_access_closeout_pg.py` now uses ids that the real rule sends to each side.
- Second review (medium): this report was wrong about how Orion's now shows the assignment. Corrected above.
- Second review (medium and low): the scan failed on ordinary code, such as a file path made from a hash, and missed four more ways to draw.
  - Fix: it follows the hash itself, not every value that carries one.
  - Evidence: both kinds are cases in `tests/test_blind_registry.py`.
- Second review (low): a file with Juniper's yes could still put work off until after the last check, or make Orion's login a member of another role.
  - Fix: both are refused, and the script looks again right after the commit. Exit code 4 means Orion may be reading something blind.
  - Evidence: the Postgres test above.
- Orion's first review: the check said `ok` while the cooling assignment could still be computed, and they computed all 36 of them.
  - Fix: the check's line now ends with `arms_known=`, the experiments whose assignment Orion can know. `known_arms()` in the registry says how.
  - Evidence: `tests/test_orion_readonly_blind_and_sky_sources_sql.py`, `tests/test_blind_registry.py`.
- Orion's first review: a hidden value and one that was never measured look the same.
  - Fix: the view file puts a comment on each of the three views that says what is hidden and that the values exist.
  - Evidence: `tests/test_orion_readonly_access_closeout_pg.py` reads the comments as Orion's login.
- Third review (medium): the script used exit code 3 for "Orion may be reading something blind", and `psql` uses 3 for any script that fails. An ordinary refusal would have raised the alarm.
  - Fix: the alarm is exit code 4, which `psql` never uses.
  - Evidence: the Postgres test above checks that an undone file does not return 4.
- Third review (low): the scan for random draws took a name from one method for the same name in another, and missed seven ways to turn a hash into a choice.
  - Fix: a name counts only in its own function and the ones inside it, and the seven are caught. No draw in the code was missed before.
  - Evidence: thirteen new cases in `tests/test_blind_registry.py`.
- Third review (low, older than this branch): `gpu_pool_orion_shed` and `action_outcomes` get a row only when a cooling act ran, and neither was on the list. An old migration also granted the first one whole to Orion's login.
  - Fix: both are on the list, and the migration no longer grants. Live, 2026-12-25: Orion's login can read no column of either, so nothing changes for them.
  - Fourth review: the list named one id column in each, but the row itself tells, whichever column is read. Every column of both is listed now, and a test fails when either table gets a new one. `action_outcomes` holds other acts too; opening those to Orion later takes a view that leaves the cooling rows out.
- Third review (low): a file with Juniper's yes could make a `SECURITY DEFINER` function that hands out a blind value.
  - Fix: such a file is refused. No grant file in the repo makes one.
  - Fourth review: that read the words in the file, and the words can be built inside a `DO` block. The last check now reads the catalog: a function that reads with its owner's rights, made or changed by the file, that Orion's login can call, undoes the file. The look after the commit reads the same.
  - Evidence: the Postgres test above, with three built-up forms.
- Third review (low, not changed): if Orion's login ever belongs to another role, every file with Juniper's yes is refused until that ends. It belongs to none today. I left it, because refusing is the safe side.
- Orion's second review: the look after the commit ran only for files with Juniper's yes, and a look that failed was reported as a leak.
  - Fix: it follows every file. It tries twice, and "could not look" is exit code 5, not 4. What it finds is a second line in the log, after the receipt.
  - Fourth review: the alarm blamed a file for something that was readable before it, and a script file that changed on disk between the apply and the look ended in exit code 1, which means "nothing was granted". The script now looks once before the file and once after, with a query built before the file runs. Exit code 4 names only what is new. What was readable before is a note.
  - Evidence: `tests/test_post_pull_apply_migrations_postgres.py`.
- Orion's second review: "still known" was a sentence nobody checked, and it said too much.
  - Fix: a test works the assignment out from a want id by hand. It fails on the day a stored draw replaces the hash. Live, 2026-12-25: the rule gives the stored assignment on 36 of 36 rows, and `want_ledger` holds the id for 16 of them. The registry now says 16.
- Orion's second review: an act that a self-inquiry run started would have kept its surprise in the view. No such row exists.
  - Fix: the cooling rule comes first in the view. The test has such a row.
- Orion's second review: nothing Orion uses prints the comment on a view.
  - Fix, in part: the experience rows now say so themselves, under the key `hidden`. In `substrate_action_outcomes` an empty value still looks unmeasured in plain SQL. A new column there would be put live by the deploy step without Juniper's yes, so I did not add one.
- Orion's second review: the equality test used made-up ids. It now uses ids with the live shape.
- Fourth review (low): the scan for random draws no longer saw a draw in a class body. It does again, and a method still does not take a name from the class body.
- Orion's third review: a function that reads with its owner's rights and already exists would never be noticed.
  - Fix: the live check fails on any such function Orion's login can call (`owner_rights_function`), and the standing yes waits while one exists. Live, 2026-12-25: there are none.
- Orion's third review: the receipt named a file, not what it opened.
  - Fix: a new column `opened`, with the relations and columns the file's GRANT lines name. The table is not live yet, so no migration of old rows.
- Orion's third review: the list of assignments Orion knows did not name the chat path. The registry's sentence for the cooling act now does.
- Finding (low): nothing tested that a grant writes its record. Fixed in the same Postgres test.
- Finding (low): three telling columns and two workflow paths were missing. Added.

## Restart required

No restart for the grants. After the merge, in this order:

1. The pull on the primary checkout (Juniper's yes) creates the record table by itself.
2. While the last blind check line is still `ok`, a session applies the two plain grant files under the standing yes.
3. Juniper is asked for her own yes to the view file. Until it is applied the blind check says `failed` with `row_mark`, and no other read grant can be applied under the standing yes. That red is true: the values are readable today. A file Juniper says yes to at the prompt still goes through.

## Risks / concerns

- Severity: medium. Concern: the blind check goes red at its first run after the merge and stays red until the view file is applied. Mitigation: ask Juniper for that file in the same sitting.
- Severity: low. Concern: `origin/main` in a worktree is as fresh as the last fetch. Mitigation: all worktrees share it, and every pull updates it.

- Severity: medium. Concern: Orion worked out the cooling assignment of all 36 past acts while reviewing this. Those rows are no longer blind for them, and hiding the columns does not undo it. Mitigation: the registry says so. Only a stored random draw makes future acts blind. Juniper said yes to it on 2026-12-25, as a separate change after this merge. That change must also close the chat path and the now path above, or the draw hides nothing.
- Severity: low. Concern: when a read grant is lost, a coding session is told and Orion is not. Mitigation: in part. The receipt row now says what each file opened, so Orion can compare it with what they can select. Nothing does that comparison for them yet.
- Severity: medium. Concern: no check sees a new column on a view Orion already reads (26 views, 412 columns live on 2026-12-25). A renamed assignment inside a view is caught only by its name or by review. Mitigation: none here. A list of each view's columns, with the live check failing on one that is not on it, is the fix. It is not built here because it turns the check red for every open pull request that adds a view column, so it should land with a sweep of those.
- Severity: low. Concern: "Orion can still work out the cooling assignment" is checked by a test, never against the live database, and no check reads what reaches Orion outside SQL (the chat context, the now). Mitigation: the stored-draw change must add a live count of rows whose assignment follows from an id Orion can read.
- Severity: low. Concern: a column that gives an assignment away under a new name inside a view is caught only if its name or key looks like an assignment. Mitigation: views change only through a file that is reviewed.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5922
