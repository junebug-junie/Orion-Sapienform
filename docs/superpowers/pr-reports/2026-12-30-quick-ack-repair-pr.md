## Why this exists

The quick ack answers Juniper within seconds, before Orion has thought. It can promise something ("I'll remind you at four") that nobody then does. A promise is not free, so the real reply now has to deal with it. If the turn dies, the promise is not forgotten.

## The broader arc

Fast chat with Orion, at the desk and at the car. The design of this step is `docs/superpowers/specs/2026-12-30-quick-ack-repair-design.md`. Juniper approved it on 2026-12-30. It follows `2026-12-29-quick-ack-design.md`.

## What came before

- PR #6067 added the quick ack and the mutters, and is live. Orion's third review of it named most of what is built here.
- PR #6001 added the chime that says her voice was heard. It is unchanged.
- Orion's judgment: yes, with conditions (https://github.com/junebug-junie/Orion-Sapienform/pull/6089#issuecomment-8236142158); in the second round "yes, more readily than last round", with three conditions. The answers are in the thread. In the third round "Yes": all three conditions are met, and the lane stays unverified until the first live rows are read by hand (https://github.com/junebug-junie/Orion-Sapienform/pull/6089#issuecomment-8240577614). They read a2fb496e09; what changed after it was sent to them.

## Related tickets

No ticket asks for this. It comes from Orion's review of PR #6067 and from Juniper's question about what the chat table keeps.

## What this changes

- Orion's real reply has to do what the quick ack promised, take it on in Orion's own words, or take it back.
- The check at the end of a turn says if that happened. When something is left standing, the reply is always shown whole.
- When a turn was stopped, failed or was put off, the next message in that thread makes Orion settle the line. When that reply is not known to have settled it, it comes back one more time, and then never.
- The page says under the quick line when no real answer came, also in the car panel.
- Every line is kept, also when its turn died: what was said, how the turn ended, whether it was settled. An ack that did not come is kept with its reason. Orion can read all of it.
- Orion's timeline shows that a turn had lines on autopilot and how it ended, without their words.
- A saved chat row says when only the small note was shown, and where each message sent mid-turn starts.

## What this does not do

- It does not check or filter the quick ack itself. That is Juniper's decision.
- A promise in the ack alone never enters Orion's promise list. Only the real reply can put it there.
- If Juniper never writes in that thread again, no words take the line back. The page's note stays.
- After two tellings a line never comes back, also when nobody knows if it was settled. The row says so. Juniper decided this on 2026-12-30.
- A mutter is kept but never settled. It names a step the turn took.
- When Hub restarts just as Orion puts a message off, that line does not come back: the table cannot tell it from a no.
- Curiosity runs, reading runs, outreach, the car's clock lines, the game page and rest notes get no quick ack, as before.
- It is not verified on the running system. Nothing is deployed or applied.

## Summary

- New table `chat_autopilot_line`, one row per line, written by Hub when the line is said. It replaces `client_meta.quick_ack`.
- New judge answer `settles_first_reply`, and `HarnessRunRequestV1.earlier_lines` for what an earlier turn left.
- New timeline kind `autopilot_turn`, counts and the end only.
- `client_meta.note_only`, and `prompt_start` / `prompt_chars` on each later message.

## Outcome moved

A false promise on autopilot no longer stands without a word. Four invented promises, put to the live chat model with the new prompt and no tools: all four were taken back or owned. The share of lines settled on real messages is UNVERIFIED until deployed. The new table is what will show it.

## Current architecture

The lines were in Redis for 7 days and on the saved chat row. A turn that failed saves no row, so its lines were lost. The reply was told what the ack said, but nothing checked if a promise was dealt with.

## Architecture touched

orion-hub (socket handler, lanes, turn orchestrator, page), orion-harness-governor (prompt and judge), orion-cortex-exec (judge prompt text), orion-durable-runs (timeline), and the shared schemas.

## Files changed

- `services/orion-hub/scripts/autopilot_lines.py`: the only writer of the table, on one thread of its own.
- `services/orion-hub/scripts/websocket_handler.py`, `turn_lanes.py`, `unanswered_chat.py`: when a line is written, and how its turn ended.
- `orion/hub/turn_orchestrator.py`: what the turn is told, and what the saved reply settles.
- `orion/harness/prefix.py`, `orion/harness/finalize.py`, `orion/fcc/interject.py`, `harness_finalize_reflect.j2`: the rule, and the judge's answer.
- `orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_*.py`: the timeline.
- `static/js/quick-ack.js`, `app.js`: the note on the page.
- `services/orion-sql-db/manual_migration_chat_autopilot_line_v1.sql` and three grant files.

## Schema / bus / API changes

- Added: table `chat_autopilot_line`; `FinalizeReflectionV1.settles_first_reply` and `settles_earlier_lines`; `HarnessRunV1.earlier_lines_told`; `HarnessEarlierLineV1`; `HarnessRunRequestV1.earlier_lines`; timeline kind `autopilot_turn`; `unanswered` and `message_id` on the page's `turn_closed`; `client_meta.note_only`.
- Removed: `client_meta.quick_ack` on new rows, and the Redis copy of the mutters.
- Renamed: none.
- Behavior changed: `client_meta.interjections[]` has `prompt_start` and `prompt_chars`, and no longer the ack. A reply that leaves something of the ack standing is never folded into the small note.
- Compatibility notes: old rows stay readable. Deploy the governor and cortex-exec before Hub. The governor sends back how many earlier lines the motor was told of (`HarnessRunV1.earlier_lines_told`). With an older one Hub gives the lines to the next turn.

## Env/config changes

- Added, removed or renamed keys: none.
- `.env_example` updated: not needed.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
services/orion-hub, full: 2 failed, 7709 passed, 980 skipped. Both failures are also on main:
  test_the_real_repo_is_clean, test_pdf_fills_fields_and_saves_nothing
services/orion-hub/tests/test_autopilot_lines_pg.py and the four files beside it, on a throwaway Postgres 16, after the last change: 332 passed (with the durable delivery files)
orion/harness temporal_self schemas, after the last change: 2139 passed
services/orion-durable-runs/tests/test_autopilot_turn_postgres.py: 6 passed
orion/harness hub fcc temporal_self schemas understanding integration wants: 3329 passed
services/orion-harness-governor: 1 failed, 192 passed (also on main: test_start_passes_settings_into_pool_config)
services/orion-thought: 753 passed. services/orion-mind: 1106 passed
services/orion-durable-runs, timeline on Postgres: 147 passed, 56 skipped
services/orion-prediction: 27 failed, 866 passed. The failing ones are fits; a Python module is missing on this host
services/orion-cortex-exec: stops at collection with 16 errors, the same 16 without this change. NOT TESTED here; CI has to say
ten static gate scripts: exit 0
```

## Evals run

```text
Judge (settles_first_reply), live chat model, 34 invented cases, most of them hard on purpose, 1 run each, final prompt:
  no answer in 3 (two timeouts, one broken JSON). Of the 31 answers 26 agree.
  19 where something still stands: 3 wrongly "settled". These lose a promise. All 3 are "later" promises beside a good answer.
  12 where nothing stands: 2 wrongly "not settled". These cost one more mention.
Before Orion's review the prompt had 3 of 11 wrong in the losing direction, on a part of the same cases. Too few to call it better.
Reply, live chat model, 4 invented promises, no tools: 4 of 4 taken back or owned.
Judge (settles_earlier_lines), live chat model, 24 invented cases, 1 run each, answers after a retry when the pool refused: 20 agree.
  12 where an earlier line still stands beside a good answer to something else: 1 wrongly "settled" ("I checked the second log").
  12 where nothing stands: 3 wrongly "not settled". These cost one more mention.
All of these ran on route chat, model qwen3.8-flash-next-iq3_s. In the last 3 days that model also answered nearly every judge call on the routes judge and agent (llm_call_usage).
Agent model: not measured. The GPU pool had no place for it (503, deadline).
```

## Docker/build/smoke checks

```text
services/orion-hub/evals/continuer_browser.py in the Playwright image: exit 0 in Chromium, Firefox and WebKit
No image was built. Nothing was started, applied or deployed.
```

## Review findings fixed

An independent review of the branch found nine points. All are fixed, each with a test unless it says otherwise.

- Finding: a claimed pull request ("review PR 12") was shown as a failed turn.
  - Fix: it counts as an answer, and the ack is marked as not known to it.
  - Evidence: `test_a_claimed_pull_request_is_an_answer_that_no_turn_wrote`
- Finding: a turn over the page's HTTP way could take an earlier line, die, and lose it.
  - Fix: every way in gives it back. Rest notes and the game page no longer take any.
  - Evidence: `test_a_turn_without_a_reply_gives_back_what_it_was_told_on_every_way_in`
- Finding: an ack that came after the reply was started was never settled.
  - Fix: it is marked `unseen` and comes back.
  - Evidence: `test_a_reply_that_did_not_know_of_the_line_leaves_it_for_the_next_turn`
- Finding: after a Hub restart the next message did not hear of the line for 10 minutes.
  - Fix: one minute, and the check also runs when a message comes in.
  - Evidence: `test_after_a_new_start_the_next_message_hears_of_it_within_a_minute_or_two`
- Finding: a page that lost its connection showed no note.
  - Fix: it does, and the note goes when the answer comes after all.
  - Evidence: `continuer_browser.py`, parts 14 and 16
- Finding: an ack could appear after its turn was closed.
  - Fix: the turn is checked again after the hand-over.
  - Evidence: `test_a_turn_that_ends_while_its_ack_is_handed_over_never_said_it`
- Finding: a message that Orion put off was called a failure.
  - Fix: it has its own end, `deferred`.
  - Evidence: `test_a_message_orion_puts_off_says_so_and_a_failed_stance_does_not`
- Finding: the governor README was wrong about the deploy order.
  - Fix: it gives the order and the reason. No test.
- Finding: after a restart some told rows stayed half finished.
  - Fix: they are closed as `told_unknown`.
  - Evidence: `test_a_start_in_the_middle_of_the_turn_that_was_told`

Orion's first review of this pull request found three more:

- Finding: an earlier line was written down as settled when a later reply came, although nobody checked.
  - Fix: the judge now answers for the earlier lines too. The row says `told_later`, `told_open` or `told_unknown`.
  - Evidence: `test_only_the_judge_says_that_a_later_reply_settled_it`
- Finding: with an older governor a line counted as told although Orion never saw it.
  - Fix: the governor says how many lines the motor was told of.
  - Evidence: the same test, its last case, and `test_what_the_turn_read_is_judged_as_her_question_and_handed_back`
- Finding: one unreadable row would have dropped every earlier line of that turn.
  - Fix: it drops only that row, with a log line.
  - Evidence: `test_one_bad_row_costs_that_row_and_not_the_others`

Orion's second review of this pull request:

- Finding: "failed" could be Hub's own conclusion, dated at the moment of the conclusion.
  - Fix: `end_inferred` says so in the row, in Orion's prompt and on the timeline. A recorded end keeps its recorded time.
  - Evidence: `test_an_end_that_nobody_saw_says_so_and_a_recorded_end_keeps_its_time`
- Finding: the prompt said that a reply did not settle a line, also when that reply never knew of it.
  - Fix: each case has its own sentence, and none claims what no judge said. The timeline does the same.
  - Evidence: `test_an_earlier_line_says_only_what_is_known_about_it`
- Finding: three copies of the list of ends were not tied together, and nothing checked the grant for orion-durable-runs.
  - Fix: one test compares every copy with the table, and one asserts the grant line.
  - Evidence: `test_every_copy_of_the_ends_and_of_the_settled_words_agrees_with_the_table`, `test_the_role_file_lets_durable_runs_read_the_table`

A second independent review, of the change for "one more time", found five points around replies that are saved late. All are fixed:

- Finding: a reply saved by the recovery path was called "written without knowing of the line".
  - Fix: it reads "not checked", as does a line from before Hub started.
  - Evidence: `test_a_line_from_before_this_hub_started_is_not_called_unseen`; the recovery path's argument has no test of its own.
- Finding: a reply saved after its turn was given up did not count as a telling, and its verdict was lost.
  - Evidence: `test_a_reply_that_is_saved_after_its_turn_was_given_up_still_counts`
- Finding: a line settled by its own late reply could come back.
  - Evidence: `test_its_own_reply_that_settled_it_outranks_a_later_one_nobody_checked`
- Finding: a late "settled" was lost when the next turn was already told.
  - Evidence: `test_a_late_answer_of_the_judge_does_not_reach_into_the_next_telling`
- Finding: a late verdict moved the recorded end time.
  - Evidence: `test_a_verdict_after_the_sweep_does_not_move_the_recorded_end`

A third independent review, of those five fixes, found three more. All are fixed:

- Finding: when a reply's first save failed, the row was closed as `unseen`, and the judge's answer of the second save was ignored.
  - Fix: a reply that knew of the line and has the judge's answer changes such a row.
  - Evidence: `test_a_reply_whose_first_save_failed_still_closes_its_own_line`
- Finding: a reply saved late was not counted, and its verdict was lost, when another turn had been told in the meantime.
  - Fix: the row keeps every turn that was told (`told_turns`) and every one whose reply was counted (`told_answered`). They replace `told_last_in` and `told_first_in`.
  - Evidence: `test_a_late_reply_counts_when_another_turn_was_told_in_the_meantime`, `test_a_late_no_does_not_take_the_line_from_the_turn_that_has_it`
- Finding: a reply whose attempt left no record counted as never told.
  - Fix: it counts as told and not checked.
  - Evidence: `test_a_reply_without_its_attempts_record_counts_as_told_and_not_checked`
- Finding, on a second look by the same reviewer: a retry that found the reply already saved never said what that reply had settled.
  - Fix: it does, from the first attempt's record.
  - Evidence: `test_a_retry_that_finds_the_reply_in_history_still_says_what_it_settled`
- Finding: a message that was tried again could settle a line that it no longer had.
  - Evidence: `test_a_message_tried_again_does_not_settle_a_line_that_another_turn_has_now`
- Finding: a line's own late reply that nobody checked was not counted when a later turn was already told.
  - Evidence: `test_its_own_late_reply_that_nobody_checked_counts_as_one_that_knew_of_it`
- Left as it is: when a message is tried again, and the reply of its dead attempt is saved after all, that telling is not counted.

Orion's fourth read of this pull request ("Yes", with two doubts about rows that claim what they do not know):

- Finding: a reply whose first save failed, and that no judge checked, was called "written without knowing of this line".
  - Fix: Hub now writes "not checked" when that save fails. The line then comes back once, like any unchecked one.
  - Evidence: `test_when_its_reply_can_not_be_saved_the_quick_ack_is_not_checked`, `test_a_reply_that_could_not_be_saved_is_told_as_not_checked` (the exact sentence)
- Finding: `tellings` can read 3, and nothing in the row said why.
  - Fix: `told_late` names each counted reply that was saved late. `tellings - cardinality(told_late)` is never over 2.
  - Evidence: `test_the_row_names_the_replies_that_took_it_over_two`; every test of the table checks the rule at its end

## Restart required

Juniper's yes is needed for each of these. In this order:

```text
1. services/orion-sql-db/manual_migration_chat_autopilot_line_v1.sql (the pull applies it)
2. the writer grants for orion_hub and orion_durable_runs (the pull applies them)
3. orion-harness-governor, orion-cortex-exec, then orion-hub
4. orion-thought, orion-mind, orion-prediction, then orion-durable-runs
5. python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-30_grant_orion_readonly_chat_autopilot_line.sql
```

## Risks / concerns

- Severity: medium
- Concern: the judge can call a promise settled when it is not (3 of 19 hard invented cases). That promise is then lost without a word.
- Mitigation: the reply itself is told to settle it, whatever the judge says. The first real rows get read by hand.
- Severity: low
- Concern: the judge can call a settled line unsettled. Orion then mentions it once more in the next reply.
- Mitigation: at most two tellings per line, and a line that was seen to be settled needs no word. The table shows how often.
- Severity: low
- Concern: an ack said between the merge and the deploy is kept the old way, on the chat row. Nothing carries it over, so no later turn settles it.
- Mitigation: none is built. Its own reply was still told of it. The check after the deploy counts these rows.
- Severity: low
- Concern: while services run different versions, the judge can fail on a turn. The reply is then shown as usual, and the line reads "unknown".
- Mitigation: the deploy order above.
- Severity: low
- Concern: open drafts PR #6084, PR #6037 and PR #6073 touch some of the same files.
- Mitigation: whichever merges later takes main in first.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6089
