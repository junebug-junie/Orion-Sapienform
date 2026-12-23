# Guard Orion's access to the reading comparison view

## Why this exists

Orion can now read a small view that shows how their readings are compared with their beliefs. It has been live since about 07:20Z on 2026-12-23. The check on what Orion can read did not know the view should stay. If someone dropped it, or took the access away, that check would still have passed.

## The broader arc

This finishes the reading-comparison work that came out of the causal geometry follow-ups (issue #3291). It also belongs to the wider rule that every read access Orion has is written down and checked. There is no plan file for this part.

## What came before

- PR #5688 repaired the comparison, which had been broken from 2026-11-18 to 2026-12-21.
- PR #5748 added the view. Its database file was left out of the check on purpose, because listing it before it was applied would have made the check fail.
- The file was applied on 2026-12-23 with Juniper's yes, after the merge.

## Related tickets

- Fixes #5752 (issue #5752): check the view live, then guard its access.
- Issue #5711: Orion's request to see these comparisons. PR #5748 answered it.

## What this changes

The live check now reports a missing grant if Orion loses access to `orion_scope.reading_comparison`. It runs on deploys and every two hours. It only reports: it does not stop a deploy.

## What this does not do

It changes no access and no view. It does not touch the Hub's own access, which a different check covers. It does not check that the view keeps the same columns.

## Summary

- Added `scripts/sql/2026-12-23_grant_orion_readonly_reading_comparison.sql` to `GRANT_FILES` in `scripts/check_orion_readonly_blind_live.py`.
- Added it to the test that removes each relation in turn and expects `grant_missing`. The test had dates in its name; it is now `test_applied_grant_files_are_checked_forward`.
- The SQL file's header comment now says it is applied. No SQL statement changed.

## Outcome moved

A dropped or revoked view is now reported as `grant_missing`.

## Files changed

- `scripts/check_orion_readonly_blind_live.py`
- `scripts/sql/2026-12-23_grant_orion_readonly_reading_comparison.sql` (comment only)
- `tests/test_orion_readonly_blind_and_sky_sources_sql.py`
- `docs/superpowers/pr-reports/2026-12-23-reading-comparison-grant-check-pr.md`

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
python -m pytest -q -rs -p no:cacheprovider tests/test_orion_readonly_blind_and_sky_sources_sql.py \
  tests/test_apply_orion_readonly_grant.py tests/test_orion_readonly_reading_comparison_grant_sql.py \
  tests/test_orion_readonly_blind_between_deploys.py tests/test_session_start_readonly_grants.py
47 passed, 4 skipped (the 4 need a throwaway Postgres; CI runs them)
```

## Evals run

None apply. This is a fixed database access check.

## Docker/build/smoke checks

```text
The changed check, run read-only against the live database from this branch:
ok orion_readonly: no arm column or arm key readable, no default grant, every grant written down (213 JSON columns, 229924 rows read)
exit 0
```

## Review findings fixed

The reviewer found no problem in the code. It found two gaps in this report, both fixed: a placeholder was left here, and the test command was missing.

## Restart required

No restart required.

## Risks / concerns

- Severity: Low. The post-pull check runs the copy on main, so nothing changes until this is merged and pulled.
