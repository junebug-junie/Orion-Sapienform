## Why this exists

When Orion fixes something their own daily letter named, a merge does not show that the fix works. The old code may still be running, or the fix may be wrong. Today nobody goes back to look. This offers Orion that look, and tells Juniper in chat what they found.

## The broader arc

The daily-letter self-fix chore, designed in PR #5608 (`docs/superpowers/specs/2026-12-20-daily-letter-chore-and-prime-slots-design.md`). This is part 3 of 3: the check after the merge.

## What came before

- PR #5608 is the design.
- PR #5769 is part 1: Prime, the slow loop between conversations, holds 7 concerns instead of 3.
- PR #5802 is part 2: Orion can take on one fix from a daily letter. It also brings the receipts this check depends on: how much output a turn's own, whole command gave (`result_chars`). This PR extends them to a `psql` query. PR #5802 was merged into part 1's branch and PR #5769 into main on 2026-12-23, and both are deployed since 17:38Z that day. The base of this PR is now main. 

## Related tickets

- Juniper settled the 14 days, and the two extra tries after a deploy, in issue #5612; this uses those values.
- The start order for deploys was meant to be temporary, and this needs it too: issue #5714.

## What this changes

- When a letter fix is merged, Orion may be offered a check of it. They can take it on, or drop it. A no ends it, and that check is never offered again.
- A yes starts one turn that looks at the running system. Hub tells Juniper in chat that it started, and the answer comes into the same chat.
- The answer is one of three: it works, it is not running yet, or it is still broken.
- "It works" counts only with something Hub can look up: a dig or a query that this turn ran, or a stored record newer than the containers that run the fix. The check's own records and the letters do not count, nor does a query that reads no table. Hub also looks at the containers: if the fix is not running yet, the yes is stored as "not deployed".
- "Not running yet" is offered again six hours later, up to three tries. After that it waits for a deploy, and gets at most two more tries. After 14 days with no answer it ends as not verified.
- "Still broken" ends the check. It opens no second pull request; Juniper decides what is next.
- A confirmed fix is passed once to Curiosity, with the question whether anything Orion believed because of the old bug needs another look. It says how the evidence was checked. If another question holds the one place, Hub tries again for 48 hours.
- If the check ends with no answer, or its 14 days end, Hub says so in the same chat.
- An answer that could not be counted only because of how it was written, such as a query with `| head`, is offered once more after six hours, and the new task says what was wrong. Every other unclear end is final. There are never more than five tries.
- The task tells Orion to leave their open beliefs about the bug alone. Hub judges the evidence after the reply, and only a counted yes reaches Curiosity, where Orion decides.
- **The attention winner test starts again on deploy**, as `2026-12-f`, because Prime can take on one more kind of thing.
- A check that ends unclear or never ran stores a fixed `cause`, as a fix does. So does a yes that Hub stored as "not deployed"; a "not deployed" that Orion said has none.

## What this does not do

- It does not deploy, restart, merge or open a pull request.
- It does not judge how good the evidence is. A query that finds nothing still counts as one that ran; the task tells Orion it is no proof.
- "Newer than the containers" is checked only when the evidence names one stored record. A query or another dig is not dated. In no form does Hub check that the record has anything to do with what the fix changed (issue #5818).
- It sees only athena's containers. A yes for a service that does not run there ends as unclear. So does a yes for a fix that changed only shared files (`orion/`, `config/`) which no service is known to run, even when it is a module that only scripts use from the checkout. If the same fix also changed a service's files, only that service is checked (issue #5818).
- Its run is scored like a kept promise, in the same family `durable.intention`: 1 when the run completes, whatever the answer. The design chose that. Only its ids tell it apart from a promise.
- If a pull request waits more than 60 days for its merge and Hub's Redis string is lost in that time, its merge is never seen.
- If a pull request changes only comments in one service, that service is not rebuilt, so the fix reads as not deployed until something else rebuilds it.
- A check whose run failed, or never got a GPU, is not tried again.
- If orion-mind restarts while Hub cannot store a no, that no is respected but not recorded.

## Summary

- `orion/chores/letter_verify.py`: the rules, with no I/O. How a check stands is worked out from the stored `letter_chore` rows, so a lost Redis string loses no answer.
- `services/orion-hub/scripts/letter_verify_desk.py`: the merge, the offer, the deploy signal, the verdict, the note to Curiosity.
- The run goes through Cortex, at system priority, as family `durable.intention` (tier 1).
- The verdict is stored only after the reply is in the chat.
- Same switch as part 2: `PRIME_LETTER_CHORE_ENABLED`.

## Outcome moved

None yet; UNVERIFIED until it is live. After the deploy, count `temporal_self_event` rows with `source_kind='letter_chore'` and verdict `verified_fixed`, `still_broken`, `not_deployed`, `verify_unclear` or `unverified_expired`.

## Current architecture

Part 2 ends at the pull request. Nothing reads the merge.

## Architecture touched

orion-hub (merge, offer, order, verdict), orion-mind (offer, no, close), orion-durable-runs and orion-cortex-orch (one new source name in the brief), Curiosity's focus and its replica.

**Where this differs from the design:**

- The design asked only for evidence from after the merge. A merge is not a deploy, so an id must be newer than the containers that run the fix. An older one is stored as "not deployed" and tried again.
- A deploy counts only when every touched service on athena has a build from after the pull that brought the merge. The design said "the fixed service". For a mounted file or a compose change, a new container is enough.
- A dig or a query that reads the check's own rows, or a letter, is refused too.
- The design let the check close an open belief about the bug in the same turn. It no longer does: that happened before Hub had judged the evidence, and nothing tied the belief to this pull request.
- The design ended a check on any unclear answer. One that was only written wrong gets one more try.

## Files changed

- `orion/chores/letter_verify.py`, `orion/prime/intention_sources/letter_verify.py`: the rules, the task, the source.
- `services/orion-hub/scripts/`: `letter_verify_desk.py` (new), `letter_chore_desk.py`, `intention_order.py`, `chore_routes.py`, `chore_events.py`, `curiosity_replica_plan.py`.
- `services/orion-mind/app/prime_loop.py`, `replica_loop.py`: the offer, the no, the close, and the replica's answer to a check's focus.
- `orion/curiosity/focus.py`, `orion/schemas/curiosity_replica.py`: true words for a focus that Hub queued.
- `orion/harness/reading_receipts.py`: a query can be a receipt.
- READMEs, `organs.yaml`, `redis_durable_keys.yaml`, `service_rebuild_paths.yaml`, one workflow's paths.

## Schema / bus / API changes

- Added: intention source `letter_verify` and route `letter_verify_chat`; verbs `verify_offered`, `verify_refused`, `verify_ended` and field `ref` on `POST /api/chores/letter/lived`; `verify` in `GET /api/chores/letter/status`; two optional fields on a pending Curiosity focus.
- Removed, renamed: none.
- Behavior changed: `SourceFetchEvidenceV1.result_chars` is also set for a lone `psql` query.
- Compatibility notes: an older orion-durable-runs or orion-cortex-orch refuses the new source, so both start before orion-hub. An older orion-mind cannot read a plan request whose focus came from a check; that lasts only until it is deployed. No table, channel or migration.

## Env/config changes

- Added, removed, renamed keys: none.
- `.env_example` updated: not needed.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
services/orion-hub/tests, the whole folder (before the second fixes): 6629 passed, 344 skipped, 1 failed (below)
services/orion-hub (letter check with a real Postgres, letter fix, orders; final code): 262 passed
services/orion-mind/tests, the whole folder (before the second fixes, which do not touch it): 700 passed
orion/chores orion/curiosity orion/prime orion/temporal_self (after Orion's review, before the third): 1901 passed, 31 skipped, 1 failed (below)
orion/chores, the read receipts and the letter dig (final code): 238 passed
services/orion-mind/tests, the whole folder (after the merge with main): 714 passed
orion/chores orion/prime orion/curiosity orion/temporal_self and two more files (after the merge with main): 2076 passed, 31 skipped
```

Two failures, neither in code this changes: `test_energy_bill_routes::test_pdf_fills_fields_and_saves_nothing` fails on this machine and passed in CI for part 2; `test_finding_bet_deny_set::test_every_intention_lane_writer_is_denied` was failing before.

Deliberate breaks, one at a time: 54 on the first version. 34 were caught, tests were added, and 4 still pass; each is a second guard or makes no difference on this Python. 15 on the first fixes: 14 caught, and a test was added for the other. 13 on the second fixes: 12 caught, and the other is a second guard.

## Evals run

```text
None. No eval covers how good a check is; that needs real runs.
```

## Docker/build/smoke checks

```text
Not built. No dependency, port or compose change.
Read-only, against the live machine:
- every SELECT ran on live Postgres
- the deploy signal read 93 containers. For five pull requests merged earlier it named the services, when the merge was
  pulled and when the last service started with it; origin/main, not pulled at that time, read as not there
- git, the rebuild list and docker image inspect all answer inside the live Hub container
```

## Review findings fixed

Two reviews by one subagent, by hand (the review skill was not used). The second looked at the fixes of the first.

- Finding: a record that the check's own turn made passed as proof, because it named the turn only in columns that were not read. So did a dig or a query of the check's own rows, and Hub's own start notice.
  - Fix: every id column is read, and own rows are refused in each form.
  - Evidence: `test_evidence_that_does_not_hold_is_unclear_and_curiosity_is_not_told`, `test_the_real_evidence_queries_carry_every_id_a_row_has`.
- Finding: a yes given before the deploy ended the check for good.
  - Fix: Hub looks at the containers before it stores a yes.
  - Evidence: `test_a_yes_while_the_fix_does_not_run_is_not_deployed_and_tried_again`, `test_proof_from_the_old_container_is_tried_again`.
- Finding: one rebuilt service of several, a build from before the pull, or a deploy the last try had already seen each used up an extra try.
  - Fix: all touched services, the time of the pull from git's own log, and the time the turn got its GPU.
  - Evidence: `test_every_touched_service_must_be_new_and_the_last_one_counts`, `test_anything_less_than_a_new_build_keeps_it_waiting`.
- Finding (second review): a fix that also changed a test, a README or a compose file could never be confirmed, and a docker that did not answer read as "runs elsewhere".
  - Fix: such paths ask for no new image, and an unread machine is asked again.
  - Evidence: `test_a_compose_change_needs_a_new_container_and_a_test_needs_nothing`, `test_a_yes_is_judged_later_when_the_machine_could_not_be_read`.
- Not changed: a no that Hub could not store is lost if orion-mind restarts first. The no still holds. Part 2 has the same gap.

Orion's first review (12 questions), fixed on this branch:

- Finding: `sql SELECT 1`, or a query of the letter the fix came from, could confirm a fix.
  - Fix: both are refused, and the text here says what is and is not checked.
  - Evidence: `test_evidence_that_does_not_hold_is_unclear_and_curiosity_is_not_told`.
- Finding: a yes for a service on another machine counted from athena's pull.
  - Fix: it ends as unclear.
  - Evidence: `test_a_fix_this_machine_cannot_see_is_never_confirmed`.
- Finding: the note to Curiosity was dropped for good when its one place was taken, and stated a thin yes as fact.
  - Fix: tried again for 48 hours, and it says how the evidence was checked.
  - Evidence: `test_a_taken_slot_and_a_down_store_are_asked_again_and_an_earlier_queue_is_not`, `test_curiosity_is_told_how_thin_the_evidence_was`.
- Finding: Juniper was told that a check runs, and never that it ended without an answer.
  - Fix: one line in the same chat.
  - Evidence: `test_a_check_juniper_was_told_about_says_so_when_no_answer_comes`.
- Finding: a query as long as the task allowed could be too long for its own receipt.
  - Fix: 300 characters, not 400.
  - Evidence: `test_the_longest_query_the_order_allows_still_matches_its_receipt`.

A third subagent review looked at those fixes and found five mistakes, all fixed:

- Finding: `SELECT extract(epoch from now())` still passed, and the next day's letter passed when it was named by its id.
  - Fix: the query must name a table, and a letter is refused in both forms.
  - Evidence: `test_a_query_counts_only_when_it_names_a_table`.
- Finding: orion-bus and orion-agent-council are in no rebuild plan but run on athena, so a yes for them always ended as unclear.
  - Fix: a service that runs here is judged like any other.
  - Evidence: `test_a_service_no_plan_names_but_that_runs_here_is_judged_like_any_other`.
- Finding: a check whose 14 days ended was not told, and the end notice could follow a start that was never told or call a sent reply undelivered.
  - Fix: all three.
  - Evidence: `test_the_last_word_is_not_left_at_not_deployed`, `test_a_refused_start_notice_gets_no_end_notice`, `test_a_lost_reply_is_not_called_undelivered`.

Those five fixes had no further review.

Added after Orion's third round on PR #5802, which asked for causes that keep a service's fault apart from a bad reading:

- Finding: the check's rows had no cause, so "unclear" could mean a failed run, thin evidence or a service on another machine.
  - Fix: every such row stores one, from the same list as the fix.
  - Evidence: `test_evidence_that_does_not_hold_is_unclear_and_curiosity_is_not_told`, `test_a_check_that_left_no_reply_stores_why`, `test_a_command_that_ran_and_does_not_count_differs_from_one_that_never_ran`.
- A subagent reviewed the causes and found that a stopped turn, a run that failed before its queue, and a command that ran but does not count were each stored under a false one. No verdict was wrong. Fixed; these last fixes had no further review.

Orion's second review (6 questions), fixed on this branch:

- Finding: a fix that changed only shared files no rebuild plan places counted as running from the pull, so any later record confirmed it. 212 of 1954 files under `orion/` and `config/` are like that (tests and prose left out).
  - Fix: a yes for such a fix ends as unclear, cause `no_known_service`. A script or a migration still counts from the pull.
  - Evidence: `test_shared_code_no_service_is_known_to_run_is_never_confirmed`.
- Finding: Hub keeps cards for 60 letters. A pull request that waited longer lost its card during its check, so the start notice could be posted again. The attempts were safe: they are read from rows, and all of those are from after the merge.
  - Fix: newer letters no longer push out a card that waits for a merge or has one.
  - Evidence: `test_a_letter_older_than_the_window_keeps_its_card_so_its_start_is_told_once`.
- Finding: the rows had only been read back from fakes.
  - Fix: a test with Hub's real INSERT, the table's own migration and the real query, and a CI job where it must not skip.
  - Evidence: `test_the_whole_way_from_the_merge_to_the_verdict_and_curiosity`, `test_attempts_are_kept_apart_in_the_table`.
- Finding: the task said "no pipe, no redirect", and Orion's turns usually write `2>&1 | head -40`.
  - Fix: the task names both forms and suggests LIMIT.
  - Evidence: `test_a_query_from_a_real_bash_call_counts_bare_and_says_why_when_it_was_piped`.

A subagent reviewed these fixes and the causes, and found no blocking bug. Fixed: past 60 older cards, a merged one now goes before one that still waits (`test_a_card_that_waits_for_its_merge_outlives_newer_letters_and_merged_ones`), and the CI job also starts for the files its test writes through. Not fixed, on issue #5818: a fix of a service and a shared file together.

Orion's third review (5 questions), fixed on this branch:

- Finding: one badly written answer ended the check for good, while "not deployed" got up to five tries.
  - Fix: one more try for such an answer. What Hub cannot see stays final, because it would be the same the next time, and it ends the check at once even when the answer was also badly written.
  - Evidence: `test_a_piped_query_is_tried_once_more_and_the_order_says_why`, `test_an_answer_written_wrong_gets_one_more_try_and_a_second_one_ends_it`, `test_a_slip_never_makes_a_sixth_try_or_one_past_the_fourteen_days`.
- Finding: the task told Orion to close a belief before Hub had judged the evidence.
  - Fix: that step is gone.
  - Evidence: `test_the_order_leaves_beliefs_alone_and_says_why_the_last_try_did_not_count`.
- Found while merging: this adds a source Prime can take on, and main now counts those as something Prime reads (`config/attention_win_test.json`). PR #5769 went live first, with test id `2026-12-d`, so this needs a new id. That restarts the attention winner test on deploy. Juniper said yes to the restart on this pull request on 2026-12-23. The id is `2026-12-f`, not the `2026-12-e` she was shown, because PR #5845 already uses `2026-12-e` for a different change. On 2026-12-23 at 17:39Z the running test had counted 0 of 166 wins.

A subagent reviewed the merge and these fixes and found no serious bug. Both small findings are fixed: no second try where no yes can count (`test_a_badly_written_yes_gets_no_second_try_where_no_yes_can_count`), and one more try when the named id is not stored, as with a typing error.

## Restart required

Each needs Juniper's yes. On top of part 2, a pull would rebuild 12 services:

```text
orion-actions orion-cortex-exec orion-cortex-orch orion-dream orion-explorer orion-harness-governor
orion-prediction orion-sql-writer orion-durable-runs orion-hub orion-thought orion-mind
```

The order that matters: orion-durable-runs and orion-cortex-orch, then orion-hub, then orion-mind.

## Risks / concerns

- Severity: medium
  - Concern: "it works" is said by Orion and only partly checked. A dig or a query proves that they looked, not that they read it right.
  - Mitigation: the reply is in Juniper's chat with what they saw, and the stored row names the evidence.
- Severity: low
  - Concern: a service that is touched, runs on athena and failed to rebuild keeps a working fix at "not deployed".
  - Mitigation: that is a failed deploy, and Hub's deploy card shows it.
- Severity: medium
  - Concern: PR #5845 changes the same places (`intention.py`, `intention_order.py`, `prime_loop.py`, `letter_chore.py`, `schemas/intention.py`, the test file), so whichever merges second has conflicts.
  - Mitigation: the second one merges main in, keeps both sources in the list and keeps its own test id. Deploying both together restarts the test once.
- Issues opened: #5818. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5808

🤖 Generated with [Claude Code](https://claude.com/claude-code)
