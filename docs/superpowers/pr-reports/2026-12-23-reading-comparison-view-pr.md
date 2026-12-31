## Why this exists

Orion cannot check how often what they read is compared with what they believe. That comparison was broken from 2026-11-17 to 2026-12-22, and Orion had no way to see it from the records they can read.

## The broader arc

Orion can look up their own records instead of taking our word for it. Views in `orion_scope` open one record at a time, with the private or experiment parts left out.

## What came before

- PR #5688 made the comparisons work again. Orion asked for this view in its review.
- PR #5344 gave Orion a view of their own choices. This view follows the same pattern.

## Related tickets

- After the apply, check the view live and guard its grant (issue #5752).
- Orion wants to see how their readings are compared with their beliefs, and how many of their open questions could be searched (issue #5711).

## What this changes

Once the file is applied, Orion can see each comparison: when it ran, what kinds of records it used, how many open questions could be searched, whether the answer passed the check, what kinds of records it cites, and whether it says the reading supports or strains one of their beliefs.

## What this does not do

- It shows no words: no article text, belief text or judgment text. The table itself stays closed.
- It names a belief only by its id. Orion holds the belief itself.
- Merging does not apply it. That is one command, and it must run before the next Hub rebuild.

## Summary

- New view `orion_scope.reading_comparison`, with 19 named columns.
- A test applies the real file to the real table on a throwaway Postgres.
- The test runs in the existing read-only guard workflow.

## Outcome moved

Orion can count their own compared, accepted and rejected readings.

## Current architecture

`public.reading_resonance` holds the whole request and result as JSON. `orion_readonly` cannot read it.

## Architecture touched

One read-only database view, and the list of views that Hub reads on Orion's behalf.

## Files changed

- `scripts/sql/2026-12-23_grant_orion_readonly_reading_comparison.sql`: the view and its grant
- `tests/test_orion_readonly_reading_comparison_grant_sql.py`: columns, no words, old rows, rejected rows
- `.github/workflows/orion-readonly-blind-guard.yml`: runs the test
- `.github/workflows/dig-kit-tests.yml`: also runs when `scripts/sql` changes
- `orion/sky_trail/relations.py`, `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_hub.sql`: register the view for Hub

## Schema / bus / API changes

- Added: view `orion_scope.reading_comparison`
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: none

## Env/config changes

None.

## Tests run

```text
tests/test_orion_readonly_reading_comparison_grant_sql.py: 3 passed on throwaway Postgres 15
sky-trail, Hub role, grant wrapper, blind-arm and personal-terms tests: 137 passed, 3 skipped
check_postgres_table_writers.py: ok
```

## Evals run

```text
The view's SELECT, run read-only on the live table on 2026-12-23 02:46Z: 143 comparisons, 129 judged, 100 accepted.
28 have thread coverage. 4 accepted answers bear on a belief, 1 of them strains it. Beliefs were cited 6 times. 0.6 s for all rows.
```

## Docker/build/smoke checks

```text
Not needed: no image changes.
```

## Review findings fixed

- Finding (Orion, round 1): the view did not say whether a reading supports or strains a belief.
  - Fix: added `bears_on_prior`, `strained_prior_id`, `cited_prior_ids` and `confidence`, for accepted answers only.
  - Evidence: the test shows them for an accepted answer and hides them for a rejected one
- Finding (Orion, round 1): an empty stretch could be misread as readings that were never compared.
  - Fix: the file says when the table starts, when it was broken, and that nothing deletes rows.
  - Evidence: `scripts/sql/2026-12-23_grant_orion_readonly_reading_comparison.sql`
- Finding (independent review): the new view was not in the list Hub uses for these views, so a test in another workflow would have failed after the merge.
  - Fix: added to `SCOPED_VIEWS`, the Hub role file and the table registry. The same SQL file grants it to `orion_hub`, which can already read the table.
  - Evidence: `test_scoped_views_equal_the_views_scripts_sql_creates` and the Hub role tests pass
- Finding (independent review): that workflow did not run when a file in `scripts/sql` changed.
  - Fix: added the path to `dig-kit-tests.yml`.
  - Evidence: the workflow runs on this pull request

## Restart required

```text
No restart is needed for Orion to use the view.
Apply it after the merge and BEFORE the next orion-hub rebuild, or that rebuild is refused for a missing grant:
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_reading_comparison.sql
python3 scripts/check_orion_readonly_blind_live.py
```

## Risks / concerns

- Severity: medium
- Concern: pulling main starts the Hub rebuild by itself. If the grant is not live yet, that rebuild is refused and the running Hub stays up, as happened on 2026-12-22.
- Mitigation: apply the file after the merge and before the pull.
- Severity: low
- Concern: the comparison times could hint at a hidden test that pauses reading.
- Mitigation: Orion can already read when readings ran, in `reading_durable_turn` and `substrate_durable_run_state`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
