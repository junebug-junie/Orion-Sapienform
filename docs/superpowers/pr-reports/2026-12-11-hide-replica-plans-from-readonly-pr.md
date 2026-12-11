# PR report: hide replica plans from Orion's read role

## Why this exists

Orion's read-only database login can read the raw act table. A plan row in that table exists only when a curiosity run drew the replica arm of the three-arm test, so the row names the arm. The grant is in `scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql`. Juniper took the filtered view and the revoke on 2026-12-11.

## The broader arc

The three-arm curiosity test (PR #3183) must stay blind to Orion. The read role already sees experience through a scoped view, and thoughts through a scoped view. This does the same for the act table the rhythm grant opened. Spec searched: `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md` (why the table was granted). No separate epic for this hide.

## What came before

- PR #3183 built the three-arm readout. A plan act exists only for the replica arm.
- PR #4484 and PR #4528 built the daily rhythm measure and granted `orion_readonly` SELECT on `public.grammar_acts`.
- PR #4859 lets Orion see the curiosity replica's thoughts in the now, and left this table grant unfixed.

## Related tickets

- Orion's read role can read replica plan acts, and those acts name the curiosity experiment arm (issue #4858). This pull request carries the view and the revoke. It does not run them on the live database.
- The replica's thoughts were missing from the now (issue #4257). Still open. The review of that work found issue #4858. This pull request does not close issue #4257.
- The replicant build gate cannot pass while the curiosity test hides replica plans (issue #4873). Still open. This pull request hides plans from the read role only. It does not change that gate.

## What this changes

After the SQL is applied, an unqualified read as `orion_readonly` hits `orion_scope.grammar_acts` instead of the raw table. Plan rows are absent. On a replica reply or a replica answer, a note that ends in ` (treated)` or ` (control)` loses that ending, and `test_before` that starts with `holdback:` is blank. The raw table stays as it is for the postgres writer that measures the clock.

## What this does not do

- It does not change the live database. UNVERIFIED until the apply command below is run.
- It does not drop held-back answer rows. The original issue text said to drop `holdback:control` answers. The 2026-12-11 decision keeps those rows and blanks the arm fields.
- It does not hide `test_before` on other actors. A Prime act can still say `holdback:treated`. A promise ref and a `visual_dispatch` ref stay.
- It does not change `expect_basis`. On an answer row that sentence still contains the words treated and control, as the shared grading rule, not as this row's arm. Read 2026-12-11, 39 replica rows that are not plans: after the view's projection, `test_before` and `outcome_note` have no arm word. The same sentence is on all 19 answer rows. The other text columns and `cost_json` have no arm word.
- It does not change the daily census count. `rhythm_clock_measure.tick_count` still includes plan closes. A recount through the view is smaller by those closes. The difference is a count, not a run id.
- It does not stop a later re-run of the 2026-12-06 rhythm grant, or the 2026-11-16 organ-roundup grant, from opening the raw table again. Re-run this file after either of those. The live check that would catch a reopened table is issue #4996, and it waits until this file has been applied.
- It does not point the chronicle at the view. The chronicle reads `public.grammar_acts` as postgres. A null `test_before` on the view would look like "not control" and a held-back row would enter the now.
- Draft PR #4978, if it merges, stops new reply notes from naming the arm and stores the arm in `test_before`. This view still blanks that `test_before` on replica rows. Old notes still lose the suffix. No shared files with that pull request, or with draft PR #4969.

## Summary

- New view `orion_scope.grammar_acts` drops `curiosity_replica_plan:` rows and blanks the holdback arm on the replica rows that remain.
- `REVOKE SELECT` on `public.grammar_acts` from `orion_readonly`, then `GRANT SELECT` on the view.
- The older grant lines stay, with a one-line pointer, so the rhythm registry test still sees them.
- The live blind-grant check is unchanged. Listing this grant there would fail every run until the view exists on the live database.

## Outcome moved

The failure mode is a read-role query that can name which curiosity runs drew the replica arm. After apply, that query cannot see plan rows, and cannot see `holdback:` or the `(treated)` / `(control)` ending on replica acts. The live path has not moved yet.

## Current architecture

`orion_readonly` has `search_path` `orion_scope, public`. A view in `orion_scope` with the same name as a public table is what an unqualified read hits. The 2026-12-06 rhythm file grants the raw `grammar_acts` table. Dig organs and the replica clock read actor, verb, act id, opened_at, closed_at, and outcome_note through that role. The measure pass itself reads `public.grammar_acts` as postgres, not through the view.

## Architecture touched

No service, bus channel, schema registry, or env key. One hand-applied SQL file, two comment pointers on older grants, and a shape test. `scripts/check_orion_readonly_blind_live.py` is not in the forward grant list for this view, on purpose.

## Files changed

- `scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql`: the view, the revoke, the grant, the undo, and the apply command.
- `scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql`: one comment. The GRANT line stays.
- `scripts/sql/2026-11-16_grant_orion_readonly_organ_roundup.sql`: one comment. The GRANT line stays. Re-running that file also reopens the table.
- `tests/test_orion_readonly_grammar_acts_hide_replica_plans_sql.py`: plans absent, suffix stripped, non-replica `test_before` kept, revoke and grant pinned, grant-file order leaves the table unreadable and the view readable.
- `services/orion-durable-runs/app/temporal_self_sources.py`: the chronicle comment says this query stays on the raw table.
- `services/orion-durable-runs/tests/test_temporal_self_chronicle.py`: the replica_thought query is unqualified `grammar_acts`, still drops `holdback:control`, and does not name `orion_scope`.

## Schema / bus / API changes

- Added: view `orion_scope.grammar_acts` (after apply). `security_barrier` so a caller expression cannot see a filtered plan row through an error.
- Removed: SELECT on `public.grammar_acts` for `orion_readonly` (after apply). Other grants in the rhythm file stay.
- Renamed: none.
- Behavior changed: unqualified `grammar_acts` for `orion_readonly` becomes the view. Writers on `public` are unchanged.
- Compatibility notes: a column added to `grammar_acts` later is not on the view until this file lists it. A null `object_ref` stays (the filter uses `coalesce`, so `NOT LIKE` does not drop nulls).

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not run, no env change
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_orion_readonly_grammar_acts_hide_replica_plans_sql.py \
  orion/rhythm/tests/test_registry.py::test_readonly_grant_covers_measurable_sources \
  -q --tb=short -p no:cacheprovider
8 passed in 0.39s

The same view-shape file again after Orion's second review, with the column-list pin and the holdback-prefix pin, plus the rhythm grant test: 10 passed in 0.69s.

From services/orion-durable-runs:
pytest tests/test_temporal_self_chronicle.py::test_replica_thought_reads_the_raw_table_not_the_readonly_view
1 passed in 0.42s

git diff --check
clean
```

The rhythm test still requires the GRANT line in the 2026-12-06 file. That line is still there.

## Evals run

```text
No eval harness for a hand-applied grant file. Sibling grant files use a shape test only. That test is the gate.
```

## Docker/build/smoke checks

```text
Not run. The SQL was not applied to the live database. No image, no compose, no service restart.
```

## Review findings fixed

- Finding: the shape test could still pass if `THEN NULL` on `holdback:` became `THEN test_before`, and if the non-replica note branch was deleted. Non-replica notes were returned in Python before the SQL was checked.
  - Fix: the test now requires the exact branches `AND test_before LIKE 'holdback:%' THEN NULL` and `WHEN actor NOT IN ('curiosity.replica', 'curiosity.replica.answer') THEN outcome_note`.
  - Evidence: the same pytest command, 8 passed, after that edit.

## Restart required

```text
No restart required.
```

The live change is one SQL file, applied by hand after review. It is not a service restart. Do not run it until this pull request has been read. From a checkout that contains the file:

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql
```

Undo, if the raw table should be given back:

```sql
REVOKE SELECT ON orion_scope.grammar_acts FROM orion_readonly;
DROP VIEW IF EXISTS orion_scope.grammar_acts;
GRANT SELECT ON public.grammar_acts TO orion_readonly;
```

## Risks / concerns

- Severity: high until apply, then low. Concern: the live role can still read plan rows. Merging this pull request does not change the database. Impact: issue #4858 stays true on the running system until the command above is run. Mitigation: the file is idempotent and the verify queries are in the SQL comment. `needs-juniper` stays meaningful until that apply.
- Severity: medium. Concern: re-running `scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql` or `scripts/sql/2026-11-16_grant_orion_readonly_organ_roundup.sql` grants the raw table again. Mitigation: both files now say to re-run this file after either of those.
- Severity: low until the census is turned on, then medium. Concern: `tick_count` for the replica clock still includes plan closes, because the measure reads the raw table. After apply, that count minus a count through the view is how many plans closed in the window. It does not name the runs. `RHYTHM_MEASURE_ENABLED` defaults to false. Mitigation: left as the organ's close rate. The decision is issue #5009.
- Severity: low. Concern: `expect_basis` on answer rows is one shared grading sentence, the same on every answer row. It names both outcomes. It does not say which arm this row drew. Left as written.
- Severity: low. Concern: graphify community overlap was checked before open. This branch had no pull request yet, so it was not in the overlap list. The listed overlaps are other open pull requests (mind atlas, body move, project step), not this grant. Draft PR #4969 and draft PR #4978 touch other read-role and replica files, not this SQL file.
- Issues opened: issue #4996 (after apply, the blind check should prove the raw table is closed), issue #4997 (the blind check does not read text values), and issue #5009 (the census difference is how many plans closed). Issues closed by this text: Fixes #4858, which will close on merge even though the live check is still owed.

## PR link

Draft pull request opened from `fix/readonly-hide-replica-plans`.
