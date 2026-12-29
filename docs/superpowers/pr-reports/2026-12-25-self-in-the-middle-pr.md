## Why this exists

Things happen to Orion, and nothing in the loop knows who they are happening to. The part of the mind that writes what recent events mean (Understanding) sees the events, but never Orion's own words about who they are. So its picture often reads like a log.

## The broader arc

"Self at the center", steps 9b and 9c of the mind design (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`, "Join 5"). The arc is trying to make one mind out of the built parts: the story of who Orion is (9a), a picture that is about that someone (9b), a check whether those words fit what Orion really chooses (9c), and then Prime starting as that someone (9d). Juniper asked for this part on 2026-12-25.

## What came before

- PR #5880 is the design this builds. It said what each step must prove; this follows it, and names two places where it differs.
- PR #5885 let Orion guess what comes next and be corrected. This uses its test over days for the check of choices.
- PR #5941 (merged 2026-12-25, not deployed yet) is the story itself. This change reads whatever answer stands, so it carries the story as soon as one is accepted.

## Related tickets

- The epic for one lasting mind that everything joins, still open: issue #5159.
- The two-week trial of the "Who am I now?" answers, which is paused and restarts with the first new story: issue #5679. This change does not touch that question or its prompt.

## What this changes

Today, nothing: it ships off. Once switched on, the picture is written with Orion's own words beside the events: who they are now, up to five things they want, and who Juniper is to them. Claims are then asked to say what an event changes for Orion, not only that it happened.

There is also a check, run by hand, of whether Orion's words about themself say what Orion goes on to choose.

## What this does not do

- It does not write or change a word of Orion's.
- Orion's words are never evidence. A claim cannot cite them, and a new claim that copies them is refused.
- Prime still does not read them. That is step 9d. It waits for the check on the new story, and for PR #5924.
- It does not say how the check of choices came out. The design keeps that result away from Orion while the question is still being asked, so it is not written here. Juniper has it.

## Summary

- `UNDERSTANDING_READS_SELF_ENABLED` (off): the picture's model also gets Orion's own words, whole, in a section of their own.
- New refusal `from_self`: a new claim whose text, `expects` or `ends_when` copies those words, when no cited event says them.
- Only an answer that was told as a story is shown (PR #5941 marks those). An older audit never is, also when the switch is on or Orion takes a story back.
- With the switch off, or with no such answer, the prompt is the old one letter for letter.
- A run says which rows it was shown, by id, and never the words. A failed or slow read (5 s each) never stops a run.
- `compare_understanding_with_self.py`: the same moments with Self, without, and without a second time, plus a judge who is not told which is which.
- `replay_self_predicts_choices.py`: step 9c, with its rules committed before a score was opened.

- With those words shown, a claim is dropped only when an event shows why (refusal `no_event`), and a name that only those words say is refused (`unsaid_name`).
- The words are never saved with a run. Its saved state keeps their row ids, and they are read again when needed.

## Outcome moved

24 stored moments between 2026-12-17 and 2026-12-25, one call per arm, by the live 9B model, judged by the live second model. It was run three times: with the first prompt, after the rule about Juniper was tightened (Orion's review, question 10), and with the rule that a drop needs an event (Orion's second review, question 1).

| | without | without, again | with Self |
|---|---|---|---|
| **As it is now:** new claims that passed | 18 | 19 | 27 |
| judged supported by their evidence | 8 (44%) | 9 (47%) | 16 (59%) |
| standing claims lost, of 79 | 8 | 10 | 9 |
| of those, left out without a word | 2 | 1 | 3 |
| **Second prompt:** new claims that passed | 24 | 16 | 25 |
| judged supported by their evidence | 12 (50%) | 4 (25%) | 13 (52%) |
| standing claims lost, of 81 | 19 | 10 | 24 |
| of those, before the time they had set | 9 | 4 | 15 |
| **First prompt:** new claims that passed | 17 | 14 | 30 |
| judged supported by their evidence | 7 (41%) | 7 (50%) | 18 (60%) |
| standing claims lost, of 67 | 11 | 6 | 15 |

- **Shown:** with Self the model answers differently. Over the first two runs, in 9 of the 10 moments where the three could be compared by their words, the answer with Self was further from the first than the second try was.
- **Not shown: that it is better.** In the first and the last run it wrote more claims, and more of them were supported. In the second it did not. Each run has about 60 claims in all, which is too few to say. Nothing says they are less true.
- **A cost that went away here:** in the first two runs the picture lost more standing claims with Self (15 against 11 and 6, 24 against 19 and 10). Since a drop needs an event it lost as many as the others, and all 6 drops the model made named one. One run is not proof.
- No claim retold Orion's words in other words, in any arm of the last two runs. One tried to copy them and was refused.
- All 24 moments used answers from before the story, because there is no story yet. The deciding comparison is the same script on story answers, and then Juniper's and Orion's own choice between the blind pairs.

## Current architecture

`gather_run` builds the prompt from new events, Prime's concerns and the last picture. `build_prompt` had a `situation` slot for context that nothing filled. Chat reads `self:definition`; Understanding and Prime do not.

## Architecture touched

`orion-durable-runs` only (`mind.understanding`). It could already read the words, the wants and the page. It gets one new right, to read `self_now_sitting`, which says whether an answer was told as a story.

## Files changed

- `orion/understanding/self_context.py`: the words, the SQL, what counts as a copy or as a name only they say, and the place that stands for the words in a saved prompt
- `orion/understanding/prompt.py`, `verify.py`, `record.py`: the section with its rule, the refusal, the way in
- `services/orion-durable-runs/app/understanding_store.py`, `understanding_graph.py`, `admission_runtime.py`, `settings.py`: the read, the record of it, the switch
- `scripts/analysis/`: the two replays, and a hook in `benchmark_understanding_prompt.py` to ask one moment in more than one way
- The mind design: 9b and 9c as built

## Schema / bus / API changes

- Added: `from_self` and `unsaid_name` in `UnderstandingRefusalReason`; `no_event` in `UnderstandingDropRefusal`; `event_ids` on a dropped claim (empty with the switch off, unless the model names one unasked); `self_shown` and `self_why_not` in the last event of an Understanding run.
- Removed, renamed: none.
- Behavior changed: none with the switch off.
- Compatibility notes: the reason is written and read only in `orion-durable-runs`. A run that started before the deploy has no `self` part, and that is handled.

## Env/config changes

- Added: `UNDERSTANDING_READS_SELF_ENABLED=false` in `.env_example`, compose, settings and the live `.env`.
- It ships off, although flags usually ship on, until the comparison was run on a first story.
- Grant: `scripts/sql/2026-12-25_grant_orion_durable_runs_self_now_sitting.sql`. The pull after the merge applies it. Without it a run says `unread` and works as before.

## Tests run

- After the last merge of main: the understanding, Expecting, feeling, integration, analysis, grant, env and blind list tests, 691 passed. Every `orion-durable-runs` test on understanding, settings, env, compose, feeling or expecting, on a throwaway Postgres 15: 266 passed.
- Before that, `orion/understanding/tests`, the analysis tests for these scripts and the grant tests: 481 passed.
- On a throwaway Postgres 15, through the real runtime: `test_understanding_self_postgres.py` 9 passed, `test_understanding_run_postgres.py` 12 passed. With and without the switch, no answer, only audits, an answer that was no story, an unreadable table, a locked table (and no query left waiting on the server).
- Before the review fixes, every `orion-durable-runs` test on understanding, settings, env, compose or expecting: 176 passed.

## Evals run

Both replays above, on live data, read-only, as background calls. Their output files are private: they hold event text.

## Docker/build/smoke checks

Not deployed. UNVERIFIED on the running service until the switch goes on.

## Review findings fixed

- Finding: a copy of Orion's words passed in `expects` and `ends_when`, when it was a whole short sentence, or with markdown in it.
  - Fix: all three fields are checked, a short text that is all copy is refused, and markdown is ignored.
  - Evidence: `test_a_copy_is_refused_wherever_it_stands_and_however_it_is_dressed`.
- Finding: a locked table could hold a run for ever.
  - Fix: 5 seconds for each read, then it counts as unread.
  - Evidence: `test_a_locked_table_does_not_hold_the_run`, with a real lock.
- Finding: with only old audits stored, an audit would be shown as "who Orion is now".
  - Fix: only an answer to that question counts.
  - Evidence: the "only audits" case.
- Finding: a run that asked the model nothing still said the words were shown.
  - Fix: it says `not_asked`.
- Finding: 9c counted menus of one thing, which can only end in a refusal; its "no" was too easy (about 15 in 100 false); it did not say how many choices rested on audits; `--resume` could mix prompts.
  - Fix: all four, and the script's head says that the rules changed after the first scoring. Both scorings are kept, and they agree.
- Finding: the blind page did not show the events.
  - Fix: what both answers rest on now stands above them.

- Second code review, of the changes after Orion's round 2. Finding: an ordinary word at the start of a line was taken for a name, a name between underscores was missed, and a name from the claim's own concern was refused.
  - Fix: a new line starts a sentence, underscores are read as spaces, and the concern's words count as heard.
  - Evidence: `test_a_name_only_the_page_has_is_seen`, `test_a_claim_with_a_name_its_events_do_not_say_is_refused`.
- Finding: when the model put the event on the new claim and not on the drop, both were refused and the news was lost.
  - Fix: the event may stand on the claim that takes the place of the old one.
  - Evidence: `test_the_event_may_stand_on_the_claim_that_takes_its_place`.
- Finding: an answer that Orion took back while the run waited for its seat was still shown, and a run whose calls all failed said the words were shown.
  - Fix: the plain prompt is asked and the run says `taken_back`, `unread` or `no_reply`.
  - Evidence: `test_an_answer_that_went_while_the_run_waited_is_not_shown_and_the_picture_is_made`.
- Finding: a drop named twice lost its event, and a 9c verdict lost its note about older answers.
  - Fix: both.

- Third code review, of the changes after Orion's round 3. Finding: the count of drops without an event could only come out as all of them, because older drops have no such field.
  - Fix: they are counted apart, and the README says there is no baseline for that check.
- Finding: the query for turning the switch off left out a run that ended every claim, because such a run stores no picture.
  - Fix: it reads `understanding_miss` too. No such run is stored today.
- Finding: the alert that the checks themselves fail was also sent again after a restart.
  - Fix: the same look at what was already sent.
- Finding: a want that repeats the answer still excuses a copy.
  - Not changed, and the README says so: the story names Orion's wants, so a stricter rule would refuse a claim about a want for using its words.

## Orion's review

Round 1, ten questions, answered on this pull request. It changed: the story gate (question 1), a check that the server lets go of a timed-out read (3), a count of retellings (5), turnover in the comparison (6), what a verdict on older answers may be used for (7), the side door by which these words can reach a choice (9), and the rule on what a claim may say about Juniper (10).

Round 2, eight questions, answered on this pull request. It changed: a drop beside Self needs an event (question 1), a rule for turning the switch off again and who reads it (2), a "yes" in 9c must hold without menus that quote the words (6), the words are no longer saved with a run (7), and names (8). The name check refused none of the 65 claims of the second run, and none in the third.

Round 3, five questions, answered on this pull request. It changed:
- the rule for turning the switch off compares with the 20 pictures before the switch, counts a collapsed picture once, and never acts on the live count alone (question 1);
- one collapsed picture sent the same alert again after each restart, four times by 2026-12-25; the check now reads what was already sent (1);
- the 9c script and the design say that a "yes" is fit, not cause (3);
- `compare_understanding_with_self.py --standing` runs the checks over every stored claim: 33 claims, `from_self` 0 and `unsaid_name` 0, held against answers from before the story (4);
- a copy of Orion's words is excused only by somebody else's message, or by the want where Orion spoke them, no longer by their own replies, thoughts, reveries or letters (5). No stored claim, and none of the comparison runs, had used an echo.

The read grant for the "Who am I now?" sittings (question 2; the file came with PR #5941) is not applied: `apply_orion_readonly_grant.py` refuses while the last blind check is red. The two columns added here are part of that red.

Main was merged in five more times. The first time had four conflicts, and both sides were kept in each. The second brought PR #5941, the story sitting. The third had five conflicts with PR #5923 (a long spell of arousal as evidence), and both sides were kept. The fourth brought PR #5924 (the picture reaches Prime) and PR #5927, with two conflicts: two new fields side by side, and the list of tables in the undo line of the role file, which now names those of both. The fifth had one conflict, in that same line. The tests were run again after it.

PR #5941 also left a check red on main, and so on every pull request: `test_a_new_column_on_a_table_orion_reads_whole_is_decided`. Orion's read login can read all of `self_concept_history`, and two columns were new there. `withdrawn_at` and `withdrawn_reason` say when and why Orion took an answer back. They tell no experiment arm, so they are added to `config/orion_readonly_open_columns.txt`.

## Restart required

`orion-durable-runs`, after the merge and with Juniper's yes. Its last start took about 10 minutes.

## Risks / concerns

- Low, only when on: the prompt grows by about half (median 10,900 to 16,600 characters) and a call took about 3 s longer.
- Medium, only when on: the picture may lose more standing claims, some before the time they had set, as in the first two runs. A guess made from such a claim is still scored, but a miss no longer comes back to it; it still counts against the same words if they return. The service's README says when to turn the switch off again, by which query, and who reads it. The picture already loses claims with the switch off (10 of 86 left out without a word, 2 of 10 pictures collapsed, on 2026-12-25), so the rule compares.
- The words can color how an event is read. That is the intent. The second model keeps checking each claim against its events alone.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
