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

The live check now reports a missing grant if Orion loses access to `orion_scope.reading_comparison`. It also reports if the view is rebuilt in any other form, for example to show article text, or if words turn up where only labels and ids belong. It runs on deploys and every two hours. It only reports: it does not stop a deploy.

## What this does not do

It changes no access and no view. It does not touch the Hub's own access, which a different check covers.
## Summary

- Added `scripts/sql/2026-12-23_grant_orion_readonly_reading_comparison.sql` to `GRANT_FILES` in `scripts/check_orion_readonly_blind_live.py`.
- Added it to the test that removes each relation in turn and expects `grant_missing`. The test had dates in its name; it is now `test_applied_grant_files_are_checked_forward`.
- Added a `reading_view` finding: the live view's whole definition is compared by hash with the one its file makes (Orion's review, round 1). A test on a real Postgres rebuilds the view with the same column names but the judgment's words in one of them, and the check catches it.
- That finding prints the hash and Postgres version it saw, and a test holds the exact two-hourly line (Orion's review, round 2).
- Added a `reading_values` finding: every label the view shows must be on the schema's list, and ids must be short (Orion's review, round 3). It catches words that arrive through the table while the view stays the same, and a Postgres upgrade cannot move it. A test compares the lists with `orion/schemas/reading_resonance.py`, and the workflow now runs when that file changes.
- The SQL file's header comment now says it is applied. No SQL statement changed.

## Outcome moved

A dropped or revoked view is now reported as `grant_missing`, a changed one as `reading_view`, and words in a label's or id's place as `reading_values`.

## Files changed

- `scripts/check_orion_readonly_blind_live.py`
- `scripts/sql/2026-12-23_grant_orion_readonly_reading_comparison.sql` (comment only)
- `tests/test_orion_readonly_blind_and_sky_sources_sql.py`
- `tests/test_orion_readonly_reading_comparison_grant_sql.py`
- `tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py` and
  `tests/test_orion_readonly_orion_day_correction_grant_sql.py` (their fake readers answer the new query)
- `.github/workflows/orion-readonly-blind-guard.yml` (one more trigger path)
- `docs/superpowers/pr-reports/2026-12-23-reading-comparison-grant-check-pr.md`

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
python -m pytest -q -rs -p no:cacheprovider tests/test_orion_readonly_blind_and_sky_sources_sql.py \
  tests/test_apply_orion_readonly_grant.py tests/test_orion_readonly_reading_comparison_grant_sql.py \
  tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py \
  tests/test_orion_readonly_personality_choice_grant_sql.py \
  tests/test_orion_readonly_blind_between_deploys.py tests/test_session_start_readonly_grants.py
66 passed (with BLIND_ARM_GUARD_TEST_POSTGRES_URI set to a throwaway Postgres 15)
```

After round 2, with the same throwaway Postgres 15: 58 passed across the five test files that use the changed code. Changing only the pinned hash made `test_against_the_real_table` fail, as it should.

After round 3: 137 passed across the 14 top-level test files that name the check, with a throwaway Postgres 15.

## Evals run

None apply. This is a fixed database access check.

## Docker/build/smoke checks

```text
The changed check, run read-only against the live database from this branch:
ok orion_readonly: no arm column or arm key readable, no default grant, every grant written down (213 JSON columns, 229924 rows read)
exit 0
After the definition check was added:
ok columns=213 rows_read=230743 hidden=65 uncovered=4 retried=2 assessed=3
exit 0
After round 2:
ok columns=213 rows_read=231382 hidden=65 uncovered=4 retried=0 assessed=3
exit 0
After round 3 (the new value query takes about 0.6 s live):
ok columns=213 rows_read=232505 hidden=65 uncovered=4 retried=0 assessed=3
exit 0
```

## Review findings fixed

The reviewer found no problem in the code. It found two gaps in this report, both fixed: a placeholder was left here, and the test command was missing.

A second reviewer read rounds 2 and 3 and found two problems, both fixed. The first version of `reading_values` refused spaces in belief ids, but Orion names those and one live id has a space, so the check could have failed for good. And this report held a tool notice where the live result belongs.

## Restart required

No restart required.

## Risks / concerns

- Severity: Low. The hash depends on how Postgres prints a view. Live and CI both run version 15. After a major upgrade the check may report `reading_view` until the hash is taken again, from the test's own build on the new version and never from the live view.
- Severity: Low. A phrase of up to 160 characters in a belief id's place would pass `reading_values`. The shortest stored judgment sentence is 388 characters.
- Severity: Medium, not new. A finding is only a log line. The next Claude session is told after two same failures in a row; Juniper is never told directly (issue #4919, issue #5177).
- Severity: Low. The post-pull check runs the copy on main, so nothing changes until this is merged and pulled.
