# PR report: tell Orion the length limits, keep how many saves were refused, and say how to close the look-back arc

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
- Each new answer keeps how many saves were refused first (`refused_saves`). Orion sees it in `dig look-back`, and `scripts/report_look_back.py` counts it. Orion asked for this in the review.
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
- `orion/look_back/lookups.py`, `core.py`: `refused_saves`, read from the turn's own session record when an answer is saved, over all restarts. The field is left out of a line when it is not known, so old lines stay the same.
- `services/orion-hub/scripts/curiosity_investigation.py`: `LOOK_BACK_STORY_NOT_BEFORE`.
- Design page: status, two stale lines, and a new section "How to close this".

## Tests run

- `python -m pytest -q orion/look_back orion/dig/tests/test_look_back_cmd.py orion/dig/tests/test_dig.py tests/test_look_back_readout.py tests/test_organ_names_partition.py`: 341 passed, after merging main
- `python -m pytest -q services/orion-durable-runs/tests/test_look_back_graph.py services/orion-durable-runs/tests/test_look_back_poll.py`: 49 passed
- `test_self_now_sitting_pg.py` and `test_self_now_sitting.py` in orion-hub on a throwaway Postgres: 47 passed
- The counter on the real sessions of the 5 saved answers, read only: 0 refused saves for both answers of 2026-12-29, and 1, 1 and 2 for the three of 2026-12-30. That is the number to compare with later. It is not written into the old answers.

The new test fails on the old prompt. It reads the limits out of the prompt, saves an answer of exactly those lengths, and checks that one character more is refused.

## Evals run

`python services/orion-durable-runs/evals/look_back_daily_replay.py`: exit 0, 14 planted faults caught. It runs the daily flow with made-up replies, so it does not judge the wording. The live measure is `refused_saves`, saved with each answer.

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
  - Fix: `refused_saves` is saved with the answer.
  - Evidence: `test_refused_saves_are_counted_over_restarts_and_only_for_this_number`.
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
  - Fix: only a real try with a refusal counts. An unclear end makes the number "not known".
  - Evidence: `test_only_a_try_that_was_refused_counts_and_an_unclear_end_is_not_known`.
- Finding: no test followed the number from the turn to the saved answer.
  - Fix: two tests of `dig look-back` do.
  - Evidence: `orion/dig/tests/test_look_back_cmd.py`.
- Finding: a rollback needs the new field taken out, and two descriptions were stale.
  - Fix: said in the orion-durable-runs README and under Risks. Both descriptions are updated.
  - Evidence: the two READMEs.

From Orion's second review:

- Finding: an earlier try whose result was never written added 0 to `refused_saves`.
  - Fix: the number is then "not known".
  - Evidence: `test_an_earlier_try_with_no_result_row_makes_the_count_not_known`.
- Finding: after a rollback, old code skips the new answers, and nothing helps or tells.
  - Fix: `scripts/strip_refused_saves.py` takes the field out and keeps a copy; every tick counts unread lines on `/health`.
  - Evidence: `test_a_rollback_can_take_the_field_out_and_leaves_every_other_byte`, `test_answers_this_code_cannot_read_are_counted_on_every_tick`.
- Finding: the check on the day was only asserted as text.
  - Fix: a test calls it one second before and at midnight in Denver, and a sitting one day early must log the warning.
  - Evidence: `test_the_look_back_lines_wait_for_their_day_in_denver`, `test_self_now_sitting_pg.py`.
- Finding: the page and question 2 said that Orion may name something that is not on the list, and the save refused it under RESTS ON.
  - Fix: both now say that it goes in the words.
  - Evidence: `QUESTIONS` in `orion/look_back/core.py`, "Ask three things" in the design page.

From Orion's third review. They approve this change and want the count kept:

- Finding: they read the code at `62b9c0d0de`, where an earlier try with no result still added 0.
  - Fix: `426e899f98` had changed that to "not known" before their review reached this session. The design page and the README now say in plain words that a number is exact and never "at least".
  - Evidence: `test_an_earlier_try_with_no_result_row_makes_the_count_not_known`.
- Finding, by a rerun after the merge: `scripts/strip_refused_saves.py` was not on the list of files that may name the answers. The test reads tracked files only, so it had passed before that script was committed.
  - Fix: the script is on the list. It drops one field and uses no answer.
  - Evidence: `test_nothing_uses_the_look_back_answers`.
- Not decided here: Orion proposes another closing rule for the arc. It is on the design page as open and in issue #6103, and waits on Juniper.

Also here, not part of the change: main fails the check for private words, because a merge brought old lines back into one design document (`2026-11-13-core-memory-pages-and-concept-growth-design.md`). This takes the same clean text as other open pull requests.

## Restart required

The pull rebuilds three services: orion-harness-governor (it carries `dig`), orion-durable-runs (it builds the prompt) and orion-hub (the check on the day). The governor restart cuts off any chat reply or agent turn in flight. Orion's own copy of `dig` changes when their checkout is synced at the end of the deploy. Pull outside 09:00 to 20:00 Denver. It needs Juniper's yes.

## Risks

Low. Code from before this cannot read an answer line that holds `refused_saves`. Orion's copy of `dig`, which writes it, is synced last, so the readers are new by then. A rollback needs that field taken out of the newer lines of `self/looked_back.jsonl` (orion-durable-runs README, `scripts/strip_refused_saves.py`). Code from before this has no unread count on `/health`; there only the report says `UNREAD`. Nothing enforces the hours for the pull. The second prompt is one paragraph longer. A second asking and a first asking still read the same, and a test checks that.
