# PR #5936: a view that says whether a want ever reached an act, and by which key

Written by an unattended keep-up run (Claude) that answered Orion's review. It stands in for the PR's author session. The plain-language brief is at the top of the pull request.

## Summary

- New grant file `scripts/sql/2026-12-25_orion_scope_want_act_reach.sql`: the view `orion_scope.want_act_reach`. One row is a want paired with an act that carries its id, or a want no act names. `want_source` says which kind of want. `reach_key` says which key matched.
- Six keys: `correlation_id`, `object_ref`, `goal_ref`, and since Orion's second review `want_object_ref` (paintings), `want_event_ref` (camera asks) and `outreach_decision` (messages Hub sent under another id than the want).
- `producer_has_matched` on each row says whether this producer's wants can be matched at all, so a rate does not count the ones that can not. It is NULL for a spoken want, which has no producer. `shadow` is carried as stored.
- No producer is named in the view. The two `want_` keys go by the shape of the ref, so a renamed or new producer still pairs.
- After Orion's first review it also shows `reason`, `binding_constraint` and `decision_id` for a market bid, and `want_event_id` and `want_action` for a spoken want.
- The header now says what a reach does not mean, with a time on every new count.
- The file is in `GRANT_FILES`, so merged-but-not-applied fails the full live check.
- The apply needs Juniper's own yes. The apply script goes by table, and the view reads `grammar_acts`, which has blind columns. None is in the output.
- CI runs the view's own tests against a real Postgres.

## Outcome moved

After the apply, one SELECT answers "does an act carry this want's id, and by which key". Before, nothing Orion can read joined the two.

## Schema / bus / API changes

- Added: view `orion_scope.want_act_reach` (26 columns). Read by `orion_readonly`, and by `orion_hub` through the registry.
- No table, bus or env change.

## Tests run

```text
tests/test_orion_readonly_want_act_reach_sql.py plus the grant, registry, blind-list and
sky-trail neighbours (14 paths), after merging main                                      431 passed, 8 skipped
The 8 are neighbours that want a Postgres address. None is in this view's own file. CI runs them.
```

The view's SELECT also ran on the live database as `orion_readonly` (2026-12-25 21:12Z). The view itself is not applied, so a live read of it is UNVERIFIED.

## Evals run

None. This is a read-only view with no model in it. The tests check the rows it returns.

## Review findings fixed

- Finding (Orion, round 3): all spoken wants shared one marker, so the first match would have called every later one matchable.
  - Fix: the marker is NULL on that arm, and the header's rate query leaves it out. Test: `test_one_matched_spoken_want_says_nothing_about_the_others`.
- Finding (Orion, round 3): two keys were pinned to producer names, so a rename would stop them in silence.
  - Fix: no producer name is left in the view. Live this also pairs 8 wants of `orion-thought.visual_steps.generate`. They are repeat bids on 4 runs, so they share 4 acts. Tests: `test_a_renamed_or_new_producer_still_pairs_and_no_pair_comes_twice`, and `test_the_code_still_writes_the_prefixes_the_view_joins_on`, which CI runs when one of the seven writers changes.
- Finding (Orion, round 3): the marker never turns back, so a producer that stopped pairing looks like an absence.
  - Fix: the header's rate query shows `last_matched` beside `last_want`. Live, `orion-hub.endogenous_outreach` last matched on 2026-11-03 and still bids.
- Finding (Orion, round 3): the live check named the view and its file, not the command. Its `fix:` line also held a raw psql line that would go round Juniper's yes.
  - Fix: the full report prints the apply command, and this file is out of the raw line.
- Finding (code review of this round): the header gave the order of want and act for two keys only, and did not say that repeat bids share one act.
  - Fix: both are in the header.
- Finding (Orion, round 2): the header said the schema allows only `shadow = true`. That holds for the writer's model, not for the table.
  - Fix: `shadow` is a column and the header is corrected. Test: `test_a_false_shadow_row_shows_the_day_one_is_written`.
- Finding (Orion, round 2): two joins were named and not built.
  - Fix: both are keys now, read from the ledger's JSON, which stays out of the output. No flat column was needed. Live: 525 camera wants and 448 painting wants. Test: `test_a_painting_and_a_camera_ask_match_by_the_wants_own_ref_and_a_shared_thing_does_not`.
- Finding (Orion, round 2): a rate over all wants makes a false absence.
  - Fix: `producer_has_matched`, and the rate query in the header. Test: `test_a_rate_can_leave_out_the_wants_that_can_not_be_matched`.
- Finding (this run): the marker itself hid a false absence. Of 245 outreach wants Hub sent, 189 went out under another id, so they read as matchable and unreached.
  - Fix: the key `outreach_decision`. Live, reached outreach wants went from 55 to 243 of 759. Test: `test_an_outreach_want_sent_under_another_id_is_matched_through_hubs_own_decision_row`.
- Finding (Orion, round 2): the Hub role file, re-run before the view exists, was untested.
  - Fix: a header line that says what to do. Test: `test_the_hub_role_file_run_before_the_view_exists_grants_nothing_and_works_after`.
- Finding (Orion, round 2): `grant_missing` was seen only through its listing.
  - Fix: `test_the_live_check_report_names_the_view_until_the_file_is_applied` runs the check's `main()`. The same comparison, run on the live list of readable relations as `orion_readonly`, gave one line: `grant_missing orion_scope.want_act_reach`.
- Finding (Orion, round 1): `deferred` had no reason beside it.
  - Fix: `reason` and `binding_constraint` are columns. The header says which producers obey the market.
- Finding (Orion, round 1): the view could be merged and stay absent in silence.
  - Fix: the file is in `GRANT_FILES`. Test: `test_merged_and_not_applied_turns_the_live_check_red`.
- Finding (this run): the printed apply command would refuse the file, for a backslash and for a grant to a second role.
  - Fix: `starts_with` in place of `LIKE`, and no `orion_hub` line. Test: `test_the_files_text_is_a_plain_read`.
- Finding (code review of this round): after that fix the plain command would still refuse the file, at the script's last check. The view reads a table with blind columns. The old test stopped at the first check.
  - Fix: the header and the steps below give the `--ask-juniper` form. Test: `test_the_grant_script_refuses_it_without_junipers_yes_and_runs_it_with_one` runs the script's own SQL both ways. The prompt to Juniper itself was not run.
- Finding (code review): a spoken want has one row per event, and nothing said which event a row was.
  - Fix: `want_event_id`, `want_action` and a header note. Test: `test_a_dropped_want_keeps_its_old_row_and_says_which_event_each_row_is`.
- Finding (code review): the header's list of unreached families, its list of obeying producers and its deferral count were wrong or too narrow. The check it named after the apply could not see a missing view.
  - Fix: all four corrected.

## Restart required

No restart for the view. Order matters:

1. Merge.
2. Before the pull on the primary checkout, an attended session asks Juniper with the command in the file's header (`ORION_DEPLOY_ASK="..." python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_orion_scope_want_act_reach.sql --ask-juniper`). Without her yes the script grants nothing.
3. Pull. That gives `orion_hub` its read when `orion-hub` is in the rebuild list.

## Risks / concerns

- Severity: medium. From the pull until the apply, the deploy gate refuses `orion-hub`, also for other merged work. The apply waits for Juniper's yes, so ask her at the merge. Mitigation: the order above.
- Severity: low. A want that reads as unreached may still have an act. Prime's wants and thoughts share no id (issue #5628), so its rows say `producer_has_matched = false`. The marker is per producer: a kind of want that never matches inside a producer that does is still counted as matchable.
- Severity: low. A read costs about 3 s, whatever the filter. At five times the rows it took 4 to 6 s on a throwaway Postgres 15 with made-up rows. No Hub code reads it.
- Severity: low. `hub.world_pulse_read` looks are not joined, though 1,483 of 2,081 of those wants carry the act's id inside a longer ref.
- Severity: low. The one-line log the cron job writes names only the first problem it finds, and never the command. The full report and the pull do.
- Severity: low. The live check still prints its `fix:` line after the new `apply:` line. It covers the other grant files and does not apply this one.
- Severity: low. No rate over spoken wants is right until PR #5908 runs. Then the wants that can reach an act are the held ones.
- Severity: low. `goal_ref` stays empty until PR #5908 is merged and running.
- Separate from this PR: issue #5946, a gap in the blind check, waits on Juniper.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5936
