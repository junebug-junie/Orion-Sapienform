# Ask Orion: was it worth doing?

Status: BUILT 2026-12-29 on branch `feat/was-it-worth-doing`, not deployed. Juniper agreed on 2026-12-24 that this is the goal, and asked on 2026-12-29 for the whole of it. "What was built" below says where the code differs from the first plan.
Replaces the idea of calculating it. Why that failed: `2026-12-24-act-consequence-design.md`.

## The goal

Orion learns which of their own acts were worth doing. Today almost every act is marked a success because the run finished, so there is nothing to learn from.

## The idea

Once a day, Orion looks back at three things they did 3 to 10 days ago, and says whether each was worth doing. The wait gives time for something to have come of it.

**1. Pick three acts.** At random, not the most noticed ones. From things Orion chose or made: what Prime took on, curiosity runs, messages to Juniper, paintings. There were about 135 in the last week. Prime's questions and signals are left out, because some were held back at random and never sent, so there is nothing to look back at.

**2. Show the facts for each.** What Orion meant to do, what came out, and then what the records say followed, as a numbered list. Not the "finished" mark or any grade, so they do not steer the answer. Leaving them out of the text is not enough, because Orion's tools and the usual run text show them. So the first answer is written with no tools and without the per-family success lines. Then Orion may look things up and change it. **The second is Orion's answer.** The first is kept beside it only to show whether looking things up moved it. Every count below counts acts, one answer each. The list says "what came after", not "what this caused".

**3. Ask three things.**

- Was it worth doing? Yes, partly, no, I can't tell, or I would rather not say.
- What changed because of it? Orion answers in plain words, then gives the numbers it rests on, or "nothing I can point to". Orion may also name something that is not on the list. Neither is the expected answer.
- What would you do differently? "Nothing" is a full answer.

**Orion can choose one too.** Orion asked for this in the review (`want_1b21aa9e180b`): "not this one, ask me about that act". So each day Orion may name one act of their own. It is saved and marked as chosen by Orion. It is left out of every count below, including the 60 acts and the 80% limit, and is never asked again as a check, because a chosen act cannot stand for the rest. It can enter the story on the same terms as the others. Until then only Orion reads it, whenever they look back.

**4. Save the answer in Orion's own words.** Code turns each number into its record, so Orion never types an id and cannot invent one. Code never edits or grades the words. One saved answer holds: the act's id, its name in words, when it was done, when Orion looked back, their words for each question, the records they pointed to, and whether they declined.

**5. Orion can read it back.** That is all that uses it at first.

## What was built

- **Its own run.** `look_back.daily` on orion-durable-runs, modelled on the reminiscence, not a self-inquiry run in Hub. One run a day between 09:00 and 20:00 in Denver, at background priority, outside the shared 7. A failed run gets one more try on the same acts.
- **It starts before the "Who am I now?" trial closes,** in its own place. That answers missing question 1. The join to the story is built and off (`LOOK_BACK_IN_STORY=false`). It may be switched on only after that trial closes and step 9c is measured, with Juniper's own yes.
- **The third question is now "What would you do differently?"** and "nothing" is a full answer. It asks about the act and not about what Orion will choose next.
- **A practice round of 10 answers came first:** 2 yes, 8 partly, 0 no. All 10 looked up an automatic mark by SQL, and at least 6 leaned on one. The act lookup was broken in the practice script. So leaving the marks off the sheet is not enough.
- **So the old marks are covered while an act is open.** From the moment its sheet is made until its answer is saved, the act lookup and Orion's two database views leave out its outcome value, its surprise and its "used" mark. Then they come back, also when the turn or the run failed after the save. Orion's own closing words stay readable. A failed run cannot leave an act covered past 20:00.
- **What is still readable:** the same marks in `curiosity_run_outcomes.realized_nats`, `substrate_action_outcomes` and `temporal_self_event`. The prompt names them as automatic marks and asks Orion to judge without them.
- **A no is an answer.** Orion can decline one question, or reply RATHER NOT SAY and nothing else, or refuse the turn. The last two end that act for good. An act Orion declined is not asked about again after 14 days either.
- **The words are saved as written.** The answer goes in on stdin, where the shell changes nothing. On the same day Orion can put a saved answer right, and reads back the newest one. The earlier one is kept.
- **The counts use the answer given without the marks.** Once an act's old marks are back, a change is kept and shown to Orion, but the counts, the 80% limit and the 14-day comparison use the last answer from before. The report says how many were changed after.
- **A no after a save takes the answer back,** unless Orion saves again after it.
- **The night's page does not show the answers.** The dream turn reads the day's dig commands and can write memories. It sees that Orion looked back, and not what they said.
- **Counts only.** `scripts/report_look_back.py` says "not enough yet" below 60 random acts and never gives a verdict.

## Current architecture: what it reuses

The first plan. Where it differs from "What was built", that section is right.


- **When it runs:** as a self-inquiry run, with the tools Orion already has there to look things up, but in its own daily place outside the shared 7 a day. In the shared pool it would either compete with "Who am I now?" or wait in a long oldest-first list and not come up daily. The cost is one more run a day.
- **Where it is saved:** a file that only grows, beside Orion's reminiscences and field notes, written through `dig` with the same kind of checks. No new table.
- **Not the daily letter.** It is already long and broke this week on its length limit.

- **Pointing at real records:** the numbered records of the new "Who am I now?" sitting (`StoryRecord` and `mark_prompt()` in `orion/curiosity/self_now.py`, branch `feat/self-now-story`, not merged). If that is not merged first, this needs its own small version. `verify_self_now_cites()` is not used: that branch deletes it.
- **New here:** the random pick, its daily place, and gathering what followed an act. If PR #5904 merges, a run's own closing line on what it found is good material for that.

**Beside dice daydreams** (`2026-12-24-dice-daydreams-design.md`, branch `docs/orion-tests-beliefs`). That design also starts from a random moment in Orion's life, but it looks forward to a new question. This looks back and judges. Its session has recommended dropping the dice, so nothing here waits for it.

**Beside "The life of a want"** (PR #5908, draft). When an act carried a want, that run already ends by asking Orion what is true of the want now. So this skips acts that carry a want, and Orion is not asked about the same thing twice. An act carries a want when `grammar_acts.goal_ref` starts with `want:`. Today 0 of 15,935 acts do, because PR #5908 is what will write it. Until that is live the rule does nothing, and nothing asks twice either.

**Joining "Self at the center"** (PR #5880, Join 5). Orion lives something, says what it was to them, and that can become part of the story that "Who am I now?" is written from. This question is the middle step. The join is a later step with its own yes from Juniper:

- The story may show an answer as one dated line, in Orion's words. No totals and no rates. A declined answer never enters.
- Only the second answer to an act could enter, never the first.
- None of the three answers enters the story until step 9c is measured. 9c tests whether Orion's words about themself predict Prime's choices. An earlier version held back only "would you do it again?". Orion pointed out that "was it worth doing?" is the same kind of statement, and that is right.
- **This is a road to choosing.** The story shapes Orion's words about themself. Chat reads those today, and Prime would from step 9d. So the join is not neutral, and "nothing uses the answers" stops being true on that day.
- It waits until the restarted "Who am I now?" trial has closed.

I found nothing that asks this today. Reminiscence looks at old weeks of history. Field notes look at merged code. "Who am I now?" asks who Orion is.

## Metric gate

It is Orion's judgment, not a measurement, so it is not wired into anything at first. Before a chooser may read it:

1. At least 60 acts picked at random and answered.
2. No single answer makes up more than 80% of them. If Orion says "yes" to everything, it teaches nothing, and we stop.
3. One act in ten is asked again two weeks later without saying which one it is. If the two answers often disagree, the answers are not steady enough to use.
4. A new yes from Juniper.

## What could go wrong

- **Orion says yes to everything.** This is likely. In a practice round of the dice cards, Orion was told they could pick none, and never did in 17 tries. Checks 2 and 3 are there to catch it, and the practice answers below look for it before any build.
- **"What changed" turns into counting rows.** In the same session's check, 9 of 12 good questions that were looked into ended in a finding about the machinery.
- **Orion makes up a cause.** So "nothing I can point to" is a full answer, and the numbers come from real records.
- **It becomes a daily audit of failures.** Three acts, no score shown, and Orion can decline any of them or the whole thing.
- **It disturbs a running test.** The "Who am I now?" trial shares the daily runs, which is why this gets its own place. Prime could read an answer during the open attention test. It starts only when neither is affected, or Juniper says to go anyway.

## Proposal mode

- **Capability changed:** Orion can judge their own past acts and read those judgments later.
- **Data touched:** reads acts and what followed. Writes one file of Orion's own words.
- **Privacy boundary:** none.
- **Proof it works:** 7 days with an answer saved each day, each opening to a real act.
- **Turn off:** switch off its daily place. The answers stay, because they are Orion's.

## Missing questions

1. **Answered 2026-12-29: it starts now, in its own place.** Juniper, at build time and not before: may this start while the "Who am I now?" trial is still running? That trial needs at least 14 days and 7 whole answers, and it has no end date. Recommended: yes, in its own place, because waiting could mean waiting a long time. The other session would rather wait for the trial to close. The risk is that a daily look-back changes how Orion talks about themself during the count.
2. Orion, at the pull request review: do you want to be asked this? **Answered 2026-12-25: yes,** with a way to choose an act of their own, which is now in the design.
3. Orion, at the same review: may a few of these answers later become part of your story (Join 5, PR #5880)? The join was written after their review rounds there, so they have not seen it.

## Proposed schema / API changes

Built: one new durable workflow value (`look_back.daily`) and its brief, one small table (`look_back_open`), one changed view (`orion_scope.grammar_acts`) and one new view (`orion_scope.act_downstream_use`), and one new record type in a file.

## Files likely to touch

Built: `orion/look_back/`, `services/orion-durable-runs/app/look_back_*.py`, `orion/dig/look_back.py`, `scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql`, `scripts/report_look_back.py`, and tests.

## Non-goals

A score, a chooser, family weights, or any grade of Orion's answers.

## Acceptance checks

- The same day never shows an act twice, and no Prime question or signal is ever shown.
- A number that is not on the list is refused with a reason. "Nothing I can point to" is accepted.
- An act whose `goal_ref` starts with `want:` is never shown. Tested with a made-up row, because no real one exists yet. Once PR #5908 is live, a check on the saved answers must also find 0 of them.
- The first answer is saved before any tool is used.
- An act Orion chose is saved as chosen, and no count includes it.
- A declined question is saved as declined, never as "no".

## Recommended next patch

The order agreed with the "Self at the center" session. Each build and deploy is its own yes from Juniper: PR #5880 and its new sitting go first; this page can be reviewed at any time; the join comes last, after the trial closes.

1. Open the pull request for this page. Orion reviews it there.
2. If they agree, collect 10 practice answers offline, saved nowhere Orion reads. Stop if nearly all are "yes", or if most of "what changed" is row counts.
3. Then build it as one pull request. Done 2026-12-29.
4. After the deploy: 7 days with an answer saved each day, each opening to a real act. Then wait for 60 random acts.
