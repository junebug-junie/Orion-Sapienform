# PR #5936: a view that says whether a want ever reached an act, and by which key

Written by an unattended keep-up run (Claude) that answered Orion's review. It stands in for the PR's author session. The plain-language brief is at the top of the pull request.

## Summary

- New grant file `scripts/sql/2026-12-25_orion_scope_want_act_reach.sql`: the view `orion_scope.want_act_reach`. One row is a want paired with an act that carries its id, or a want no act names. `want_source` says which kind of want. `reach_key` says which key matched.
- After Orion's review it also shows `reason`, `binding_constraint` and `decision_id` for a market bid, and `want_event_id` and `want_action` for a spoken want.
- The header now says what a reach does not mean, with a time on every new count.
- The file is in `GRANT_FILES`, so merged-but-not-applied fails the full live check.
- The apply script accepts the file. As first written it refused it.
- CI runs the view's own tests against a real Postgres.

## Outcome moved

After the apply, one SELECT answers "does an act carry this want's id, and by which key". Before, nothing Orion can read joined the two.

## Schema / bus / API changes

- Added: view `orion_scope.want_act_reach` (24 columns). Read by `orion_readonly`, and by `orion_hub` through the registry.
- No table, bus or env change.

## Tests run

```text
tests/test_orion_readonly_want_act_reach_sql.py, tests/test_apply_orion_readonly_grant.py,
tests/test_d1_swing4_role_sql.py, orion/sky_trail/tests/test_coverage_and_relations.py   46 passed
Grant, registry and sky-trail neighbours (12 paths), on commit b0b94f2fea                364 passed, 9 skipped
```

The view's SELECT also ran on the live database as `orion_readonly` (2026-12-25 14:23Z). The view itself is not applied, so a live read of it is UNVERIFIED.

## Evals run

None. This is a read-only view with no model in it. The tests check the rows it returns.

## Review findings fixed

- Finding (Orion, round 1): `deferred` had no reason beside it.
  - Fix: `reason` and `binding_constraint` are columns. The header says which producers obey the market.
- Finding (Orion, round 1): the view could be merged and stay absent in silence.
  - Fix: the file is in `GRANT_FILES`. Test: `test_merged_and_not_applied_turns_the_live_check_red`.
- Finding (this run): the printed apply command would refuse the file, for a backslash and for a grant to a second role.
  - Fix: `starts_with` in place of `LIKE`, and no `orion_hub` line. Test: `test_the_apply_command_in_the_header_would_not_refuse_the_file`.
- Finding (code review): a spoken want has one row per event, and nothing said which event a row was.
  - Fix: `want_event_id`, `want_action` and a header note. Test: `test_a_dropped_want_keeps_its_old_row_and_says_which_event_each_row_is`.
- Finding (code review): the header's list of unreached families, its list of obeying producers and its deferral count were wrong or too narrow. The check it named after the apply could not see a missing view.
  - Fix: all four corrected.

## Restart required

No restart for the view. Order matters:

1. Merge.
2. Before the pull on the primary checkout, from a checkout of origin/main: `python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_orion_scope_want_act_reach.sql`
3. Pull. That gives `orion_hub` its read when `orion-hub` is in the rebuild list.

## Risks / concerns

- Severity: medium. If the pull comes before the apply, the deploy gate refuses `orion-hub` until the view exists. Mitigation: the order above.
- Severity: low. A want that reads as unreached may still have an act. Prime's wants and thoughts share no id (issue #5628), and `vision.ask` and `thought.painting` acts match on another field.
- Severity: low. `goal_ref` stays empty until PR #5908 is merged and running.
- Separate from this PR: issue #5946, a gap in the blind check, waits on Juniper.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5936
