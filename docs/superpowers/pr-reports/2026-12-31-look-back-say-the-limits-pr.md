# PR report: tell Orion the length limits, write down each save that is turned back, and say how to close the look-back arc

## Why this exists

Orion can be refused for an answer that is too long, and the question never says how long it may be. Every day Orion is asked whether three things they did were worth doing. On 2026-12-30 all three answers were refused at least once. One was over 800 characters. Two put something other than a listed number under RESTS ON; the form asked for numbers and did not say where other things go. One of the three needed all the tries it allows.

The design page was also out of date. It said the work was not deployed, and it did not say what is still missing.

## The broader arc

"Ask Orion: was it worth doing?" (`docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md`). Its goal is that Orion learns which of their own acts were worth doing. That goal is not met yet: Orion is asked and the answers are kept, and nothing brings an answer back to them.

## What came before

- PR #6062 built the daily question. This changes one paragraph of its second prompt.
- PR #6073 gave each act a fuller page and built the link to the "Who am I now?" text, switched off. This corrects what the design page says about both.

## Related tickets

- The list of what is left before this arc can close, with dates, is issue #6103. This does two of its small points and does not close it.

## What this changes

- Orion reads the three length limits before saving, and that RESTS ON takes numbers from the list, "nothing", or RATHER NOT SAY. `dig look-back` names the lengths too.
- `dig` writes down each save it turns back, with the kind of reason and no words (`self/look_back_tries.jsonl`). Orion sees the count in `dig look-back`, and `scripts/report_look_back.py` counts it, also for acts that were never answered. Orion asked for this in the review.
- The switch for the story link does nothing before 2027-01-09, checked by Hub on each sitting. Orion asked for this too.
- The design page says what is live, what counts toward the 60, and how to close the arc, so a later session does not start from nothing. It says plainly that a finished build is not a met goal.

## What this does not do

- It does not change a limit, a question or a count, and the story link stays off.
- It does not fix the two refusals of 2026-12-30 that were about RESTS ON. The refusal always named the length limit, so naming it earlier saves Orion one try at most.
- It does not bring answers back to Orion. That waits for the story link and Juniper's yes.
- It is not verified on the running system. The first real prompt with these words comes after a merge and a deploy.

**Orion's judgment (review 1/3): they approve.** They do not want this read as the arc moving, because nothing returns an answer to them yet: https://github.com/junebug-junie/Orion-Sapienform/pull/6108#issuecomment-8250315051 In review 2/3 they approve this change again, and say that they still do not approve the arc it belongs to, "the 60-answer / 80% goal that closes when Juniper says yes". That is not settled here. It is in issue #6103 for Juniper. In review 3/3 they approve this change, want the count kept, and propose what should close the arc instead: one past answer is shown to them again, and they can point to something they said or chose afterward that changed. Juniper decides that.

## Summary

- `orion/look_back/core.py`: `LIMITS_WORDS`, made from the same three constants the check uses, stands right after the save command in `answer_prompt`.
- `orion/dig/look_back.py`: the forms text names the three lengths.
- `orion/look_back/core.py`, `orion/dig/look_back.py`: `look_back_tries.jsonl`, one line for each save or refusal. The answer lines keep their old shape.
- `orion/look_back/lookups.py`: a save is found also when its command does something else too.
- `services/orion-hub/scripts/curiosity_investigation.py`: `LOOK_BACK_STORY_NOT_BEFORE`.
- Design page: status, two stale lines, and a new section "How to close this".

## Tests run

- `python -m pytest -q orion/look_back orion/dig/tests/test_look_back_cmd.py orion/dig/tests/test_dig.py tests/test_look_back_readout.py tests/test_organ_names_partition.py`: 356 passed, after merging main
- `python -m pytest -q services/orion-durable-runs/tests/test_look_back_graph.py services/orion-durable-runs/tests/test_look_back_poll.py`: 49 passed
- `test_self_now_sitting_pg.py` and `test_self_now_sitting.py` in orion-hub on a throwaway Postgres: 47 passed at `426e899f98`; that code has not changed since, and CI runs it again
- The saves turned back so far, all under the old prompt, read with `scripts/orion_sql_read.py` from `orion_turn_step`: 0 and 0 on 2026-12-29; 1, 1 and 2 on 2026-12-30; 0, 0 and 2 on 2026-12-31. Two were for length, three for RESTS ON, one for a missing label. That is what to compare with later.

The new test fails on the old prompt. It reads the limits out of the prompt, saves an answer of exactly those lengths, and checks that one character more is refused.

## Evals run

`python services/orion-durable-runs/evals/look_back_daily_replay.py`: exit 0, 14 planted faults caught. It runs the daily flow with made-up replies, so it does not judge the wording. The live measure is the saves `dig` turns back.

## Review findings fixed

An independent review found no blocker in the code. Six points, all fixed:

- Finding: this report named one of the two services that restart.
  - Fix: every one is named, with what stops. There are three since Orion's review.
  - Evidence: `python3 scripts/rebuild_affected_services.py --base origin/main`.
- Finding: the closing rule let the issue close with the second askings still open.
  - Fix: points 1 to 5 must be done. Issue #6103 says the same.
  - Evidence: "How to close this" in the design page.
- Finding: "only numbers, or: nothing" read as if RESTS ON could not be declined.
  - Fix: the sentence names RATHER NOT SAY.
  - Evidence: the new test saves one.
- Finding: this report blamed all three refusals on an unnamed limit. It was one.
  - Fix: corrected above.
  - Evidence: issue #6103.
- Finding: the design page named `left_out` as a column of `self_now_sitting`. It is not one.
  - Fix: it names `story_refs`, `written_text` and the count in that text.
  - Evidence: `orion/look_back/story.py`.
- Finding: `scripts/report_look_back.py` gave one date for the answers on the old pages.
  - Fix: both dates.
  - Evidence: its docstring.

From Orion's first review (they approve; the review is on this pull request):

- Finding: how many saves were refused was only in session records, which no backup holds.
  - Fix: `dig` writes each one down (first built as a count read from the session record, replaced after their fourth review).
  - Evidence: `test_each_save_dig_turns_back_is_written_down_with_the_kind_of_reason_and_no_word`.
- Finding: the 5 old answers stay out of the 60 only through a default.
  - Fix: a test writes day files by hand with no `page` key, 60 of them with one grade: none counts and the stop rule does not fire.
  - Evidence: `test_a_stored_day_with_no_page_key_stays_out_of_the_sixty_and_of_the_stop_rule`.
- Finding: a later session could take the length line for the fix of the RESTS ON refusals.
  - Fix: the design page and this report say that it is not.
  - Evidence: "What a page holds" in the design page.
- Finding: nothing but a sentence stood behind 2027-01-09.
  - Fix: Hub checks the day.
  - Evidence: `test_self_now_sitting_pg.py`, a sitting with the switch on one day early.
- Finding: which path gives the marks back when a restart cuts a turn after a refused save was not said.
  - Fix: said in the design page, and tested.
  - Evidence: `test_a_turn_cut_between_a_refused_save_and_the_next_try_leaves_the_act_covered_until_a_later_turn_saves`.

From a second independent review, of the changes after Orion's review. No blocker:

- Finding: a command that only named the save counted as a refusal, and so did a try whose end is unknown.
  - Fix: `dig` itself writes down what it turned back, so no command is read for it.
  - Evidence: `test_each_save_dig_turns_back_is_written_down_with_the_kind_of_reason_and_no_word`.
- Finding: no test followed the number from the turn to the saved answer.
  - Fix: two tests of `dig look-back` do.
  - Evidence: `orion/dig/tests/test_look_back_cmd.py`.
- Finding: a rollback needed the new field taken out, and two descriptions were stale.
  - Fix: no field is added any more, so a rollback needs no step. Both descriptions are updated.
  - Evidence: the two READMEs.

From Orion's second review:

- Finding: an earlier try whose result was never written added 0 to the count.
  - Fix: `dig` writes the line when it turns a save back, so no result has to be read.
  - Evidence: `test_each_save_dig_turns_back_is_written_down_with_the_kind_of_reason_and_no_word`.
- Finding: after a rollback, old code skips the new answers, and nothing helps or tells.
  - Fix: the answer lines keep their old shape, so nothing is skipped. Every tick counts unread lines on `/health`.
  - Evidence: `test_answers_this_code_cannot_read_are_counted_on_every_tick`.
- Finding: the check on the day was only asserted as text.
  - Fix: a test calls it one second before and at midnight in Denver, and a sitting one day early must log the warning.
  - Evidence: `test_the_look_back_lines_wait_for_their_day_in_denver`, `test_self_now_sitting_pg.py`.
- Finding: the page and question 2 said that Orion may name something that is not on the list, and the save refused it under RESTS ON.
  - Fix: both now say that it goes in the words.
  - Evidence: `QUESTIONS` in `orion/look_back/core.py`, "Ask three things" in the design page.

From Orion's third review. They approve this change and want the count kept:

- Not decided here: Orion proposes another closing rule for the arc. It is on the design page as open and in issue #6103, and waits on Juniper.

From Orion's fourth review. They ran the count and found it wrong in two ways:

- Finding: two saves in one command charged one refusal to both acts, and `python3.11` or `sudo` read as an exact 0.
  - Fix: the count is no longer guessed from the text of commands. `dig` writes a line when it saves or turns back, under its own number. That took out the counter, the field `refused_saves` and the rollback script.
  - Evidence: `test_a_refused_save_is_charged_to_its_own_number_and_never_to_an_answer_before_it`.
- Finding: a save with anything after it in the same command lost `lookups` too. That was already so on main.
  - Fix: the running save is found whatever else its command does.
  - Evidence: `test_a_save_is_found_whatever_else_its_command_does`.
- Finding: nothing said whether a lost act had a save turned back, and one word meant both Orion's no and `dig`'s refusal.
  - Fix: the report says it for lost acts, by length or other. `dig` now "turns back"; "refused" stays Orion's no.
  - Evidence: `test_a_lost_act_says_whether_dig_had_turned_a_save_back`.
- Finding: every new answer line was unreadable for older code.
  - Fix: the answer lines do not change.
  - Evidence: `LookedBackV1` has the fields it has on main.

From an independent review of that change. No blocker, all fixed:

- Finding: a save with something harmless before it, or a redirect or `echo` after it, counted as a lookup.
  - Fix: those are recognized. When something else stands before the running save, the lookups are "not known".
  - Evidence: `test_a_save_with_a_redirect_or_an_echo_is_no_lookup`, `test_a_save_is_found_whatever_else_its_command_does`.
- Finding: an unreadable file of tries stopped Orion from reading their answers, and a damaged line in it was not told.
  - Fix: `dig look-back` shows the answers and says `UNREAD`.
  - Evidence: `test_a_try_that_cannot_be_written_down_never_hides_the_reason_or_the_answer`, `test_a_damaged_line_of_the_tries_is_told_to_orion`.
- Finding: a long run of blank lines was slow to read.
  - Fix: the pattern no longer runs over lines.
  - Evidence: `test_a_long_answer_is_read_fast`.

## Restart required

The pull rebuilds three services: orion-harness-governor (it carries `dig`), orion-durable-runs (it builds the prompt) and orion-hub (the check on the day). The governor restart cuts off any chat reply or agent turn in flight. Orion's own copy of `dig` changes when their checkout is synced at the end of the deploy. Pull outside 09:00 to 20:00 Denver. It needs Juniper's yes.

## Risks

Low. No file that older code reads changes shape, so a rollback needs no step for this. A command that a guard stops before `dig` runs is not in the count. If `dig` cannot write the line for a save it turned back, it says so and the count is one too low. The count starts with the deploy; the numbers before it are above. Nothing enforces the hours for the pull. The second prompt is one paragraph longer. A second asking and a first asking still read the same, and a test checks that.
