## Why this exists

A `git pull` on the live machine kept failing because a service's database login lacked one right, or because an index file could not get its lock. On 2026-12-23 at 03:02Z both happened in one pull: Hub was refused for one missing SELECT, and an index that timed out held back an unrelated column for another service. The pull already applied migrations by itself, but not grants (`scripts/apply_post_pull_migrations.py`).

**What Juniper's merge approves from now on:** after this is live, merging a pull request is the yes for the database rights it adds to a **service's own login**. It is never a yes for `orion_readonly`, Orion's own read login. Those still need her yes one by one. This is her decision of 2026-12-23.

## The broader arc

Every service now logs in to Postgres with its own limited role instead of the superuser. The design is `docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md`. Its price is that a new table in a service needs a grant, and until now a person had to run it. This removes that step.

## What came before

- PR #2703 made the pull apply safe migrations before the rebuilds. This adds the grants beside them.
- PR #2769 made the pull wait for a running backup instead of failing on its lock. This adds a retry for index files behind any session.
- PR #5480 moved fourteen services to their own logins, which is why missing grants now stop pulls.

## Related tickets

- When the pull refuses one of two services that depend on each other, the other is still replaced. A missing grant caused the case in the ticket, and that cause goes away here. The general problem stays: issue #5355.
- Nothing checks that merged read grants for Orion are live. The pull now lists the ones merged in the last 60 days that are not live. The ticket asks for more, so it stays open: issue #4040.

## What this changes

- A pull gives each service it is about to rebuild the rights the merged registry lists and its login lacks. Nobody runs a command.
- An index that times out is tried again, and its half-built leftover is dropped.
- A migration that is stuck holds only the files that depend on it. A held file stays held in the next run too, until the file it waits for is applied.
- A pull that leaves a service undeployed ends with each service, the reason, and one command that finishes the job.
- The pull lists merged read grants for Orion that are not live yet. It does not apply them.

## What this does not do

- It never grants anything to `orion_readonly` or `postgres`.
- It leaves these to a person, and names them: TRUNCATE, membership in a role, a missing table, a login that does not exist or is switched off, a login with special powers or members, and a login that owns a view or function that lends its rights to `orion_readonly`.
- It does not apply destructive or data-changing migrations.
- It is not live. **UNVERIFIED on the running system.** What is unverified is the write: no grant has landed on the live database through this code (issue #5793). The reading half has run there. On 2026-12-23 Orion ran `role_problem()` for all 31 registry logins: only `orion_readonly` is skipped, as intended. A dry run at 07:50Z read 5 services and 762 rights, and nothing was missing.
- The first live pull should print `READONLY_GRANTS waiting=3`: `retro_line`, `prediction_joint_surprise`, and the graph compression file (`stale_queue`, `compression_jobs`). It is fewer if Juniper applies one first.

## Summary

- New `scripts/apply_service_grants.py`: grants what the deploy gate finds missing, from the same list, then reads the login again. One transaction per service. One service's problem never stops the next.
- `scripts/apply_post_pull_migrations.py`: holds by dependency, across runs; retries index-only files; drops their INVALID leftovers; adds files that failed in an earlier pull.
- `scripts/rebuild_services_from_git_diff.sh`: grants run after migrations and before builds, and again after the deferred pass. A failed run ends with reasons and one command.
- `scripts/check_rebuild_log.py`: reports a grant step that fails the same way twice.

## Outcome moved

A missing service grant no longer refuses a deploy. One stuck migration no longer refuses services that do not depend on it.

## Current architecture

Before: the pull applied safe migrations, the first stuck file held every later one, a file that failed was not tried again by a later pull, and a missing grant ended in a refused service and a `psql` command.

## Architecture touched

The post-pull deploy path on the primary checkout, and the role gate's code (`scripts/check_service_role_ready.py` now returns the missing rights as data). No service code.

## Files changed

- `scripts/apply_service_grants.py`: new, the grant step and the report on Orion's read login
- `scripts/apply_post_pull_migrations.py`: what holds what, index retry, `--unapplied-for`, `--with-reason`
- `scripts/rebuild_services_from_git_diff.sh`: runs the grant step, prints the ending
- `scripts/check_service_role_ready.py`: `missing_items()`, shared with the grant step
- `scripts/check_rebuild_log.py`: watches `SERVICE_GRANTS`
- `orion/postgres/role_ready.py`: refusal text
- `.agents/wiki/deployments.md`, `.agents/wiki/access.md`: the new rule
- `.github/workflows/post-pull-migrations.yml`: runs the new tests
- five test files

## Schema / bus / API changes

None. The grants a pull makes are the ones `config/integration/postgres_table_writers.yaml` already lists.

## Env/config changes

- Added, both optional and read only by the script: `ORION_POST_PULL_SERVICE_GRANTS=0` turns the step off, `ORION_APPLIED_GRANTS_LOG` moves its log.
- They are not service env keys, so no `.env_example` changes and there is nothing to sync.

## Tests run

```text
576 passed: applier (unit and real Postgres), grants, check_rebuild_log, rebuild script, catch-up,
  deploy migration gate, drift gate, superuser login, wiki. Run in one go on the final code.
53 passed: the role SQL and role gate suites, on a throwaway Postgres, before the last three commits, which do not touch what they test.
```

After Orion's third round (one printed line and four test cases more): 254 passed (applier and grants, unit) and 31 passed (applier and grants, real Postgres). The other suites were not run again by hand.

Each review fix was then taken out again, one at a time: 55 ways, and each made a test fail.

## Evals run

No eval harness covers the deploy scripts. The real-Postgres tests run the real rebuild script from pull to build.

## Docker/build/smoke checks

No image changes. Nothing was built.

## Review findings fixed

First review (8 found, 1 more by the author). All fixed, each with a test:

- Finding: the finishing command applied a held migration out of order, because its list no longer had the stuck file.
  - Fix: a file waits for every unapplied file that landed before it, listed or not.
  - Evidence: `test_a_held_file_is_not_applied_out_of_order_by_the_finishing_command` runs the real script twice.
- Finding: one service without a login stopped every later service's grants.
  - Fix: each service is handled alone.
  - Evidence: `test_a_service_without_a_login_does_not_stop_the_next_one`
- Finding: a grant to a service could widen what `orion_readonly` reads, through a view that service owns.
  - Fix: a login that owns a view or SECURITY DEFINER function is left for a person.
  - Evidence: `test_an_unusual_login_is_left_for_a_person`, also two views away.
- Finding: a grant that went live had no log line when the second read failed.
  - Fix: it is logged as UNVERIFIED.
  - Evidence: `test_a_grant_that_cannot_be_read_again_is_still_logged`
- Smaller: the leftover index was looked up in every schema, its drop was untested, some SQL was read as harmless, a column REVOKE hid a whole table from the report, and nothing tested the `SERVICE_GRANTS` watch.

Second review, of those fixes (6 found). All fixed, each with a test:

- Finding: two related files whose name order and landing order differ held each other for good.
  - Fix: a run goes in landing order.
  - Evidence: `test_two_related_files_apply_in_the_order_they_landed_whatever_their_names`
- Finding: only the first blocker was logged, so a held file could run before the second one.
  - Fix: every blocker is logged.
  - Evidence: `test_every_file_a_held_file_waits_for_is_remembered`
- Finding: a drop that never ran read as done when a later file creates the table again.
  - Fix: a destructive file is judged by its own effects.
  - Evidence: `test_a_drop_that_never_ran_is_not_called_done_when_a_later_file_makes_the_table_again`
- Smaller: SQL keywords counted as shared tables, `EXISTS (` read as an unknown call, old log lines held files for no reason, and the view rule above missed a chain of views.

Third review (3 found), a fourth of those fixes (5 found) and a fifth of the fourth's (2 found). All fixed, each with a test. The fifth confirmed that the fourth's five are closed. Its own two fixes were checked with its probes, not by a new reviewer:

- Finding: a finished drop read as missing again once a later file made the table again, so the pull asked for a second drop. A hold behind it could also last for good.
  - Fix: the first run that sees a drop done writes a DONE line with a hash of the file's text. That ends the holds behind it.
  - Evidence: `test_a_finished_drop_stays_done_when_the_next_file_got_only_half_way`, `test_a_hold_behind_a_drop_ends_when_the_drop_is_seen_done`
- Finding: a destructive file that never ran could read as done, in five shapes: it drops and creates one object, it has a statement the schema cannot show, the file that makes its object has not run yet, a later drop in the repo made the checker call it superseded, or its new index is half built.
  - Fix: each of these now reads as not done or unknown.
  - Evidence: `test_a_destructive_file_the_catalog_cannot_vouch_for_is_not_called_done`, `test_a_drop_is_not_done_while_the_file_that_makes_its_object_has_not_run`, `test_a_table_rebuild_that_never_ran_holds_what_uses_the_new_table`, `test_a_half_built_index_is_not_done`
- Finding (fifth review): a finished drop could stay "missing" for good, because dropping a column takes its index along and that makes the file that made both look unapplied.
  - Fix: a run logs SEEN when it finds what a drop file drops still live. If it is gone later, the drop ran.
  - Evidence: `test_a_drop_that_makes_its_maker_look_unapplied_is_still_seen_done`
- Finding (fifth review): a line of `\echo` could hide a TRUNCATE after it.
  - Fix: only a plain `\echo` line counts as harmless.
  - Evidence: `test_an_echo_line_cannot_hide_a_statement`
- Finding: a hold message could lead a person to run a data-losing file twice.
  - Fix: it says "may already have run" when that is unknown, and "do NOT run it again" when a second run can lose data.
  - Evidence: `test_a_hold_behind_a_file_that_must_not_run_twice_says_so`

From Orion's review, fixed here:

- Finding: the report on Orion's own read access looked back 14 days, so it missed four merged files that are not live, and it called a table missing that Orion reads through its `orion_scope` view.
  - Fix: it looks back 60 days, counts the view, and logs `READONLY_GRANTS waiting=<n>`.
  - Evidence: `test_a_read_through_the_orion_scope_view_is_not_reported_as_waiting`
- Finding: when a finished drop file is edited, it is judged again and can hold later files, and nothing said so.
  - Fix: the run prints one line that names the file and how to see the edit.
  - Evidence: `test_an_edited_drop_is_judged_again`, `test_an_edited_drop_that_is_not_in_this_pull_is_named_until_it_is_seen_done_again`
- Question: is a login refused when `orion_readonly` is a member of it? Yes, it already was. Two cases now pin it, direct and two steps away, in `test_an_unusual_login_is_left_for_a_person`.

## Restart required

```text
No restart required. The scripts take effect on the first pull after the merge.
```

## Risks / concerns

- Severity: medium
  - Concern: a merge now writes to the live database's rights.
  - Mitigation: only rights in the merged registry, only from the clean main checkout, one log line each in `~/.orion/applied_grants.log`, and a switch to turn it off. Name each new right near the top of a pull request.
- Severity: low
  - Concern: an index file that keeps timing out makes a pull wait about 4 minutes before it gives up.
  - Mitigation: only files that are nothing but `CREATE INDEX CONCURRENTLY IF NOT EXISTS` are retried.
- Severity: low
  - Concern: a file held behind one whose state the schema cannot show stays held until a person applies it by hand.
  - Mitigation: the ending names both files.
- Severity: low
  - Concern: this conflicts with PR #5762 (`scripts/rebuild_services_from_git_diff.sh`) and PR #5758 (`scripts/check_service_role_ready.py`). Both were test-merged on 2026-12-23.
  - Mitigation: whichever merges second needs a merge from main and a rerun of those tests.

Filed from the reviews: issue #5790 (a step that keeps failing is seen only by a Claude session), issue #5791 (a merged migration can be edited), issue #5792 (a drop written with `ALTER TABLE IF EXISTS`). The rest of Orion's points on their read report are on issue #4040.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5778
