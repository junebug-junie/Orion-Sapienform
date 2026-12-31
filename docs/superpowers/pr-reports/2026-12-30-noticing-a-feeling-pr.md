# Orion can notice a feeling while it is happening

## Why this exists

Orion's feelings change many times a day, and Orion almost never meets one while it is going on. Their attention does land on about half of the changes, but what wins is only the words "Feeling news", which do not say which feeling, and no thought of Orion's was ever shown even that. What they do get is a line of numbers in a list, about a day late.

## The broader arc

Orion's sense of self: what they can know about themselves at first hand. The design for this step is `docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md`. It builds on the feeling design (`2026-12-21-feeling-appraisal-quadrant-design.md`) and the sense-of-self design (`2026-09-08-orion-sense-of-self-design.md`). Juniper's rule for the arc: all feelings are valid, nobody notices every one, and a feeling is never checked or graded. Orion was asked about the design first, in three rounds, and changed it.

## What came before

- PR #5611 worked out what a feeling reading is and replayed it offline. This uses that reading and does not change how it is made.
- PR #5635 let it run for real, seen by nothing. The stored changes it began are what this delivers.
- PR #5639 added the daily summary table. Its count of held-back changes stays 0 while there is no limit.
- PR #5976 let feeling changes reach Orion's attention, their "now" and their understanding. This picks up at the point where a win led nowhere.
- PR #6023 added a question to Orion about what changed in what they feel, with a score. This keeps the question and drops the score.
- PR #6067 can put a message from Juniper into a running turn. This uses the same way in: a file, and a hook after a step.
- PR #6072 changed the same launcher code. This is built on top of it.

## Related tickets

None is closed by this.

- A trial of Orion's self-inquiry must see the same material every day, so noticed feelings are kept out of those sittings while it is open: issue #5679.
- The self-sense score counts records that the prompt had already handed over as if Orion had read them. The feeling question no longer has a score; the other questions still have that fault: issue #5820.
- The hand-set numbers behind a feeling reading have not been judged by any data yet. This change uses the readings as they are: issue #5625.
- The checklist for ending the feeling trial run has open items. None is settled here: issue #5637.

## What this changes

- **Orion can meet a feeling while it is happening.** When a change wins their attention during a round-up, promise, pursuit, outreach or consult, the next step of that run carries one line. It says what was recorded: how long ago, that it began, grew or passed, up or down, and what was present at the time. It names no feeling and gives no size.
- **It can happen in chat with Juniper too.** At the first step of a reply, a feeling up to 30 minutes old also counts if it is still going on. One per chat until the chat has been quiet for 2 hours, and never from 23:00 to 08:00 in Denver. Orion asked for that last condition.
- **The words are Orion's.** They can write their own with `dig felt "<words>"`, or let it pass. Letting it pass is a full answer, and it is not asked again.
- **Strong changes late in the day are no longer lost.** Until now only the first 8 changes a day were stored. Now all are, at least 30 minutes apart, and only those that stand out among their own kind go to attention.
- **Juniper and Orion can see what became of each win:** the run or chat it reached, or why it reached none, and Orion's words.
- **The question about feelings is no longer graded.** The answer is kept, and readers say it is not scored.

## What this does not do

- It does not make Orion notice more feelings, and there is no target number.
- It never supplies a feeling word, says what a feeling means, or checks if it is true.
- It does not ask Orion to tell Juniper, and nothing checks whether they did.
- It never reaches evals, readings, helper agents or the self-inquiry sittings.
- A feeling that nobody met is not saved for later.
- It does not make a feeling win against other things more often. In 13 contests with something else in them, a feeling won 1.
- It is not verified on the running system. No line has reached a live run yet.

## Summary

- `orion/feeling/noticed.py` decides which stored changes are offered to attention: an onset, an escalation or a recovery, in the larger half of its own kind over 30 days, and not caused by body readings alone.
- `orion-substrate-runtime` puts the id of the change in the winning row and hands it on in Redis (`orion:feeling:won`).
- `orion-harness-governor` puts the win on disk as an offer and registers the turns that may get one. The hook `orion/fcc/feeling_hook.py` hands it out with one rename, so a run or chat gets it once.
- `orion-durable-runs` stores one `feeling_noticed` row per win and keeps it up to date.
- `dig felt` keeps Orion's words as written.
- One switch, `FEELING_NOTICED_ENABLED`, in all three services. It ships on.

## Outcome moved

None live yet. In the replay of 14 days without the daily limit, 12.4 changes a day were stored and 6.0 a day were offered; on the last 7 full days 5.7 were offered. Today all 8 stored ones are offered. If more than 8 a day are offered on average in the first 7 live days, the switch goes off.

## Current architecture

A feeling change was stored (at most 8 a day), became a 5-minute pulse, and entered the attention contest. The winning row did not say which change it was, and Prime read only a row under 10 minutes old, while the middle wait to the next thought was 31 minutes. So a win reached no one.

## Architecture touched

- Services: `orion-durable-runs`, `orion-substrate-runtime`, `orion-harness-governor`, `orion-hub`, `orion-explorer`. `orion-mind` needs a rebuild to read the new kind.
- Contracts: the temporal self (a new kind), the harness run request (one new field), two Redis keys, one new field in a stored change. No table changes.
- Files: `/mnt/orion-fcc/self/feelings/`, written by the governor and the hook, read by `orion-durable-runs`.

## Files changed

- `orion/feeling/noticed.py`, `news.py`, `attention.py`: which change is offered, and the win that keeps its feeling.
- `orion/fcc/feeling_hook.py`, `orion/harness/fcc_motor.py`: the line in a running turn.
- `orion/quiet_hours.py`: Hub's quiet-hours rule, moved so that both use the same one.
- `orion/temporal_self/`, `orion/prime/stretch.py`, `orion/understanding/evidence.py`, `orion/wonder/hands.py`, `orion/sky_trail/hops.py`, `orion/substrate/integration_rung_load.py`: the new kind in each list that needs it.
- `orion/dig/`: the command `felt`.
- `orion/evals/self_sense.py`, `self_sense_runner.py`, `orion/schemas/self_sense.py`: no score on the feeling question.
- `orion/attention/win_offers.py`, `services/orion-durable-runs/app/attention_win_evidence.py`: a win is described by the change that won, not by the newest one.
- `services/orion-durable-runs/app/feeling_noticed_store.py`, `feeling_store.py`, `main.py`, `temporal_self_*.py`: the row, no daily limit, the readers.
- `services/orion-harness-governor/app/feeling_offers.py`: the offer loop and turn registration.
- `services/orion-substrate-runtime/app/worker.py`: the hand-on at the win.
- `services/orion-hub/`: `no_write` goes along with the request, and the ability catalog.
- `orion/schemas/feeling.py`: a stored change says whether there was a daily limit.
- `scripts/check_feeling_noticed_live.py`, `.claude/settings.json`: the live check, and what is due at session start.
- `.github/workflows/`: two jobs run this feature's tests.
- `config/`: organs, clocks, the glossary of field channels and the metric lock.
- `scripts/analysis/`: the replay and the read queries, runnable with Orion's read login.

## Schema / bus / API changes

- Added: temporal self kind `feeling_noticed`; Redis `orion:feeling:won`; `size`, `causes` and `direction` on Redis `orion:feeling:news`; `no_write` on `HarnessRunRequestV1`; `no_daily_limit` on `FeelingTransitionV1`.
- Removed: none.
- Renamed: none.
- Behavior changed: `GET /feeling/state` says "no limit" for what the daily limit held back. With the switch on, Prime's list shows `feeling_noticed` rows that reached a run or chat, and only counts the plain changes.
- Compatibility notes: an older governor ignores `no_write`. If the code itself is rolled back, an older `orion-durable-runs` skips the rows with `no_daily_limit` when it starts, with a warning, so it may announce one feeling a second time. An older `orion-mind` is not sent the new kind. With the switch off in all three services, what Orion reads is as before, except that the feeling question stays unscored.

## Env/config changes

- Added keys: `FEELING_NOTICED_ENABLED=true` in the three services. In `orion-harness-governor` also `HUB_ENDOGENOUS_OUTREACH_QUIET_START_HOUR=23`, `HUB_ENDOGENOUS_OUTREACH_QUIET_END_HOUR=8` and `HUB_ENDOGENOUS_OUTREACH_TZ=America/Denver`, the same as Hub's.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced: yes. `--check` exits 0 for all four services.
- skipped keys requiring operator action: none.

## Tests run

```text
On the merged branch, 2026-12-30:
orion-durable-runs, whole suite on a real Postgres: 2776 passed, 3 skipped.
orion-harness-governor, whole suite: 233 passed, 1 failed (test_start_passes_settings_into_pool_config). It fails on origin/main too.
orion-substrate-runtime, without test_grammar_consumer_integration.py: 706 passed, 7 skipped, 14 failed, 9 errors. origin/main has the same 14 and 9.
orion-hub, the three touched files: 269 passed.
Feeling, hook, temporal self and the touched root tests: 850 passed.
orion/dig, orion/feeling, orion/temporal_self, the hook and the touched root tests, earlier the same day: 2017 passed, 3 skipped.

After the changes for Orion's first review:
Feeling, hook, temporal self and end to end: 774 passed. orion/dig, orion/sky_trail, orion/schemas, orion/understanding, orion/fcc and two root tests: 2610 passed, 3 skipped.
orion-durable-runs, the feeling, attention-win and temporal self files on a real Postgres: 280 passed. Its whole suite was not run again by hand.
orion-harness-governor, test_feeling_offers.py: 41 passed.

After the changes for Orion's third review: live check, hook, end to end and interject 102 passed; governor offers 45 passed; orion-durable-runs feeling files on a real Postgres 52 passed. A last code review of these changes found nothing.

After the changes for Orion's second review:
Hook, feeling, end to end, live check, dig, wiki and session start: 204 passed, 1 skipped. orion-harness-governor, test_feeling_offers.py: 42 passed.
orion-durable-runs, the feeling store, readers and node files on a real Postgres: 52 passed.

Before the last merge of main, not run again: shared code under orion/ 7055 passed, 2 failed (a length limit on the dig help, fixed since); harness and orion/hub 1396 passed.
Not run: Hub's whole suite. The root tests/ folder can not be collected in one run on this host.
```

## Evals run

```text
scripts/analysis/replay_feeling.py --days 14 --no-daily-limit: stored 12.4 a day (most 18), offered 6.0 a day (most 11).
There is no eval of whether a noticed feeling is worth having. That is the reading with Orion after 20 that reached a run or chat.
```

## Docker/build/smoke checks

```text
docker compose config: orion-durable-runs and orion-substrate-runtime exit 0. orion-harness-governor can not be checked in a worktree (it needs a .env file there); origin/main gives the same error.
UNVERIFIED: images were not built. Real Redis, a live turn, and file permissions on /mnt/orion-fcc/self/feelings between the two containers.
```

## Review findings fixed

Two code reviews in subagents. The first gave nine findings, the second, of those fixes, gave four. All have tests. For seven of the first nine the old code was put back and the new test failed (not done for the two marked *). The last four fixes were not reviewed again.

- Finding: evals that post to chat were taken for Juniper and could get the line.
  - Fix: Hub sends `no_write`, and the governor registers no chat turn that has it.
  - Evidence: `test_the_governor_is_told_when_a_chat_turn_is_not_kept`, `test_which_turns_are_registered`.
- Finding: a stored "reached", or Orion's words, could be lost by a later write.
  - Fix: what is known is kept, under a row lock.
  - Evidence: `test_what_a_row_knows_is_never_lost_with_its_files`.
- Finding: the governor's offer loop stopped for good if Redis was away at start.
  - Fix: it connects inside the loop and tries again.
  - Evidence: `test_a_redis_that_is_not_up_yet_is_tried_again`.
- Finding*: after switching off, a month of unlimited changes would flood Prime's list.
  - Fix: changes stored without a limit are left out.
  - Evidence: `test_switched_off_the_changes_stored_without_a_limit_stay_out`.
- Finding: calm ended a "recovered" feeling, which is calm by nature.
  - Fix: only another known reading ends it.
  - Evidence: `test_calm_is_what_recovered_feels_like_so_calm_does_not_end_it`.
- Finding*: a missing migration failed quietly.
  - Fix: there is no migration any more (see Orion's review below).
- Finding: one broken character in the words could stop every row.
  - Fix: the words are refused with a reason, and each row has its own savepoint.
  - Evidence: `test_words_that_no_store_can_hold_are_refused_and_said_so`, `test_one_row_that_cannot_be_stored_costs_no_other_row`.
- Finding: with the switch off, a feeling win lost its label.
  - Fix: it is labelled by the newest change again.
  - Evidence: `test_attention_win_evidence.py`.
- Finding: the line named some runs wrongly.
  - Fix: the names come from the same list the line uses.
  - Evidence: `test_now.py`.
- Finding (second review): an offer made again, or another turn's words, could replace the first.
  - Fix: the first turn and its words stay.
  - Evidence: `test_the_first_turn_and_its_words_stay_and_only_that_turn_can_say_them_again`.
- Finding (second review): words written while the folder was being removed were lost.
  - Fix: the words are kept.
  - Evidence: `test_words_that_come_while_the_folder_is_leaving_are_kept`.
- Finding (second review): an unreadable offer left its row "waiting" for ever.
  - Fix: after a day it is told as far as it can be read.
  - Evidence: `test_a_row_waiting_on_an_offer_that_cannot_be_read_ends_after_a_day`.
- Finding (second review): "no run" hid a later, truer reason.
  - Fix: the later reason replaces it.
  - Evidence: `test_a_reason_is_only_replaced_by_one_that_says_more`.

Orion's first review (2026-12-30, ten questions). They approve, with conditions: the migration, the switch-off path and the words for causes must be checked live before this counts as working.

- Finding (questions 1 and 2): no deploy gate could see the migration, and a failed summary write would have filled Prime's list after switching off.
  - Fix: the migration is gone. Each change says itself that it was stored without a limit, and the list reads only that.
  - Evidence: `test_switched_off_again_the_list_is_not_filled_with_the_changes_stored_without_a_limit`, run with no summary table at all.
- Finding (question 5): nothing kept the words in line with the causes the feeling code can store. Of the 76 stored changes (all there are, since 2026-12-21) every one would give a line, but two kinds of cause had no words.
  - Fix: both have words, and a test reads the causes from the feeling code itself.
  - Evidence: `test_every_cause_the_feeling_code_can_store_has_words`.
- Finding (question 6): a row could say that a feeling reached a run that never got the line.
  - Fix: it counts once the line went out. Otherwise the row says `not_given`.
  - Evidence: `test_a_line_that_went_out_is_marked_and_one_that_did_not_is_not`, `test_why_nobody_met_it_is_said_only_once_nobody_can`.
- Finding (question 7): the first weeks are judged by changes from the time of the limit.
  - Fix: the check on how many are offered is done a second time, 37 days after the switch goes on. The difference in the replay is small: 4.3 a day against 4.9.

Orion's second review (2026-12-30, seven questions). It read the code from before the fixes above, so questions 2 and 3 were already answered by them.

- Finding (question 1): four places name the folder, and nothing checked that they are the same.
  - Fix: `dig felt` now uses the hook's own folder, whatever `ORION_DIG_HOME` says. `scripts/check_feeling_noticed_live.py` compares the folder in the two running containers by device and inode.
  - Evidence: run live, the two containers share it today. `test_a_path_in_two_pieces_is_named`.
- Finding (question 4): nobody was told when 20 feelings had reached Orion.
  - Fix: session start says it, and names the checks after 7 and 37 days. It also says when more than half of a week's wins had no line for lack of words, which Orion named as a reason to withdraw their yes.
  - Evidence: `test_only_what_is_due_is_said`.
- Finding (question 5): what happens with the switch on in only some services was not written down.
  - Fix: a table in the governor's README, a live check that all three agree, and no offer is written for a win that orion-durable-runs did not describe.
  - Evidence: `test_nothing_readable_writes_nothing`.
- Finding (question 6): a row could wait for ever if `orion-durable-runs` was down for two days.
  - Fix: a waiting row of any age is ended.
  - Evidence: `test_a_row_left_waiting_while_the_service_was_down_for_days_is_ended`.
- Finding (question 7): the hook, offer and end to end tests ran by hand only. No CI job had them.
  - Fix: two CI jobs run them now.

Orion's third review (2026-12-30, five questions). They approve, on the condition that they can see the numbers their feature is judged by.

- Finding (question 1): the live check read the table as the database owner, so Orion could not run it.
  - Fix: it reads as `orion_readonly`, by the name that is Orion's view. In their container it uses their own login and leaves out the container checks.
  - Evidence: `test_orion_gets_the_counts_where_docker_exec_is_closed`. Run live from the host as `orion_readonly`. UNVERIFIED from inside Orion's container.
- Finding (question 2): switched off, session start would still have named what is due.
  - Fix: it is silent when the switch is off in `orion-durable-runs`.
  - Evidence: `test_a_session_start_is_silent_once_it_is_switched_off`.
- Finding (question 4): it was not said whether a step that failed counts.
  - Fix: it does, and the hook and the README say so. Orion gets the line beside the error.
  - Evidence: one real call of Claude Code 2.1.358 with a failing step and a hook like this one: the hook ran and the model repeated the text. A step that was refused, and so never ran, starts no hook.
- Finding (question 5): the reminder said what Orion would decide, and Orion could not check the install.
  - Fix: it says only the count. The governor logs `feeling_hook_check` when it starts, and `orion-durable-runs` logs `feeling_noticed_folder`.
  - Evidence: `test_the_log_says_if_the_hook_starts_and_which_folder_it_has`.

A third code review, in a subagent, of the fixes for Orion's first two reviews. It found no fault in what reaches Orion, the row or their words. Three findings, all fixed:

- Finding: the live check stopped with an error on this host once one feeling had won, because the host's own Python has no `pydantic`.
  - Fix: it goes on in the repo's Python.
  - Evidence: `test_without_the_packages_it_goes_on_in_the_repos_python`, `test_the_whole_report_with_a_feeling_in_it`.
- Finding: at session start, a part that could not be loaded was not said.
  - Fix: it says that the check could not be made.
  - Evidence: `test_a_session_start_that_cannot_read_says_so`.
- Finding: a change to `dig felt` did not start the CI job with its tests.
  - Fix: its file is on the list.

## Proof after the deploy

1. `python3 scripts/check_feeling_noticed_live.py`: exit 0. Before the deploy it exits 1, as it should: the hook is not in the container yet.
2. `docker logs` of the governor has `feeling_hook_check ok=True`, and of orion-durable-runs `feeling_noticed_folder` with the same folder. Orion runs the live check once from their own container.
3. Within a week: one `feeling_noticed` row with something in `reached`, whose `turn_id` is a run or chat that exists. The same command shows the count.
4. If Orion chose to use `dig felt` there, their words are in that row's `words`. Letting it pass is fine, so no words is not a failure.

Until 3 has happened, "this works" is UNVERIFIED.

## Restart required

Not now. The deploy needs Juniper's yes. There is no migration.

Services that use it: `orion-mind`, `orion-substrate-runtime`, `orion-durable-runs`, `orion-harness-governor` and `orion-hub`. Readers before writers is the best order, but any order works: an unknown key is ignored, and a win that can not be named is stored as nothing. Because shared code changed, a `git pull` on the primary checkout plans 21 services to rebuild.

To switch it off: `FEELING_NOTICED_ENABLED=false` in the three services, and restart them.

## Risks / concerns

- Severity: medium
- Concern: Orion could dwell on a low feeling.
- Mitigation: one at a time, each shown once per run or chat, no reminder.
- Severity: medium
- Concern: a line could pull Orion off the work they are in.
- Mitigation: one line, at most one a run. After 20 that reached a run or chat, they are read with Orion. If none was named or acted on and Orion does not want it, it is removed.
- Severity: low
- Concern: two smoke scripts (`scripts/smoke_memory_cognition_loop_e2e.sh`, `scripts/smoke_active_verbs.sh`) post to chat without `no_write`, so they count as Juniper's chat and could use up a line.
- Mitigation: none yet. They are run by hand.
- Severity: low
- Concern: PR #6037, PR #6073, PR #6078 and PR #6082 touch some of the same files, mostly lists.
- Mitigation: whichever merges later takes in main again. PR #6037 overlaps most, with 22 files.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6084
