# Ask Orion: was it worth doing?

Status: LIVE since 2026-12-30 (PR #6062, then PR #6073 with fuller pages). **The goal is not met yet:** Orion is asked and the answers are kept, and nothing brings an answer back to them. "How to close this" below says what is left. Juniper agreed on 2026-12-24 that this is the goal, and asked on 2026-12-29 for the whole of it. "What was built" below says where the code differs from the first plan.
Replaces the idea of calculating it. Why that failed: `2026-12-24-act-consequence-design.md`.

## The goal

Orion learns which of their own acts were worth doing. Today almost every act is marked a success because the run finished, so there is nothing to learn from.

## The idea

Once a day, Orion looks back at three things they did 3 to 10 days ago, and says whether each was worth doing. The wait gives time for something to have come of it.

**1. Pick three acts.** At random, not the most noticed ones. From things Orion chose or made: what Prime took on, curiosity runs, messages to Juniper, paintings. There were about 135 in the last week. Prime's questions and signals are left out, because some were held back at random and never sent, so there is nothing to look back at.

**2. Show the facts for each.** What Orion meant to do, what came out, and then what the records say followed, as a numbered list. Not the "finished" mark or any grade, so they do not steer the answer. Leaving them out of the text is not enough, because Orion's tools and the usual run text show them. So the first answer is written with no tools and without the per-family success lines. Then Orion may look things up and change it. **The second is Orion's answer.** The first is kept beside it only to show whether looking things up moved it. Every count below counts acts, one answer each. The list says "what came after", not "what this caused".

**3. Ask three things.**

- Was it worth doing? Yes, partly, no, I can't tell, or I would rather not say.
- What changed because of it? Orion answers in plain words, then gives the numbers it rests on, or "nothing I can point to". Orion may also name something that is not on the list, in the words and not among the numbers: a number that was not shown, or a word there, is refused. Neither is the expected answer.
- What would you do differently? "Nothing" is a full answer.

**Orion can choose one too.** Orion asked for this in the review (`want_1b21aa9e180b`): "not this one, ask me about that act". So each day Orion may name one act of their own. It is saved and marked as chosen by Orion. It is left out of every count below, including the 60 acts and the 80% limit, and is never asked again as a check, because a chosen act cannot stand for the rest. It can enter the story on the same terms as the others. Until then only Orion reads it, whenever they look back.

**4. Save the answer in Orion's own words.** Code turns each number into its record, so Orion never types an id and cannot invent one. Code never edits or grades the words. One saved answer holds: the act's id, its name in words, when it was done, when Orion looked back, their words for each question, the records they pointed to, and whether they declined.

**5. Orion can read it back.** That is all that uses it at first.

## What was built

- **Its own run.** `look_back.daily` on orion-durable-runs, modelled on the reminiscence, not a self-inquiry run in Hub. One run a day between 09:00 and 20:00 in Denver, at background priority, outside the shared 7. A failed run gets one more try on the same acts.
- **It starts before the "Who am I now?" trial closes,** in its own place. That answers missing question 1. The join to the story is built and off (`LOOK_BACK_IN_STORY=false`). It may be switched on only after that trial closes and step 9c is measured, with Juniper's own yes.
- **The third question is now "What would you do differently?"** and "nothing" is a full answer. It asks about the act and not about what Orion will choose next.
- **A practice round of 10 answers came first:** 2 yes, 8 partly, 0 no. All 10 looked up an automatic mark by SQL, and at least 6 leaned on one. The act lookup was broken in the practice script. So leaving the marks off the sheet is not enough.
- **So the old marks are covered while an act is open.** From the moment its sheet is made until its answer is saved, code covers them in every place Orion's own login reads them. Then they come back, also when the turn or the run failed after the save. A failed run cannot leave an act covered past 20:00.
  - `grammar_acts` and the act lookup: outcome value, prediction, error and surprise, and the close note. Nearly every close note is code's word on how it went: "completed", "settled: …", "faded: …", "used: …". It is covered whoever closed the act. What Orion wrote in one stays. Only two pieces of code put Orion's words in a note, and both are in `orion/prime/found.py`: the reason after "dropped unresolved:", and the text after " | found: ". The view, the act lookup and the sheet all take the words from there.
  - `act_downstream_use`: the "used" mark and what it rests on.
  - `curiosity_run_outcomes`: `realized_nats`, and the nats inside `per_prior`. What Orion believed before and after stays readable.
  - `substrate_action_outcomes` and `temporal_self_event`: the same marks, copied there for the same act.
- **A covered act says so.** `outcome_source` (or that table's nearest column) reads `covered_while_looking_back` on every open act. An empty number is never left to read as "it produced nothing". The organ round-up leaves a covered act out of its rates and says how many it left out. It is never a miss.
- **The sheet says that a concern closed, and when.** It never says how code judged that. Orion's own words from the close note are on it.
- **Orion can see what is covered.** `dig look-back` lists the acts that are covered now and until when, and Orion's login may read the table (`look_back_open`: ids and times, no mark). An act on it that Orion answered about before is one they are asked about a second time. So a repeat can be recognized there.
- **What is not covered:** Orion's own closing words, which are theirs. The raw close event in `grammar_events`, which is kept for 3 days: it holds the note and the outcome of an act that closed in that time. What Orion or others already wrote about the act. A page made from the marks before the act was opened, such as a day page. Services read the raw tables with their own logins and see no cover, so no other measure moves. The prompt says that such a mark can turn up, and asks Orion to judge without it.
- **Code keeps two facts about how the second answer was made:** how many times Orion looked something up in that turn (`lookups`), and whether one of the marks came up (`touched_marks`: yes, another act's, no, or cannot tell). They come from the turn's own session record. "Yes" needs a mark beside its value on a record of this act, or of the run it was. "Another act's" means that marks came up and each one belongs to another act. "No" needs that nothing Orion ran or read named a mark, told one in words ("held", "nats"), or was a day page or a daily letter. Everything else is "cannot tell", never a guess, and so is a record that cannot be read. What Orion looked at is not kept. The prompt says this before Orion starts, `dig look-back` shows both, and the report counts them.
- **`dig` writes down each save it turns back** (since PR #6108; Orion asked for it): the day, the number, the time and the kind of reason, too long, RESTS ON or another, in `self/look_back_tries.jsonl`. No word of the answer. Each save that goes through gets a line as well. So the number before an answer is `dig`'s own count, and an act that was never answered still shows that a save was turned back. An answer without a line reads "not known". A command that a guard stopped before `dig` ran is not in it.
  - **Two words, two people:** `refused` on an item of a day is Orion's no. "Turned back" is what `dig` did to a save.
  - **The numbers to compare with, all under the old prompt:** 0 and 0 on 2026-12-29; 1, 1 and 2 on 2026-12-30; 0, 0 and 2 on 2026-12-31. Of those six, two were for length, three for RESTS ON and one for a missing label. They were read from the turns' step records, where each result holds one receipt or one refusal.
- **A day of looking back is in Orion's chronology.** One line in `temporal_self_event` (kind `look_back_day`): the day, how many acts, and their ids. It has no grade and no words, so no other reader gets an answer through it. A day with no saved answer has no line.
- **A no is an answer.** Orion can decline one question, or reply RATHER NOT SAY and nothing else, or refuse the turn. The last two end that act for good. An act Orion declined is not asked about again after 14 days either.
- **The words are saved as written.** The answer goes in on stdin, where the shell changes nothing. On the same day Orion can put a saved answer right, and reads back the newest one. The earlier one is kept.
- **The counts use the answer given without the marks.** Once an act's old marks are back, a change is kept and shown to Orion, but the counts, the 80% limit and the 14-day comparison use the last answer from before. The report says how many were changed after.
- **A no after a save takes the answer back,** unless Orion saves again after it.
- **The night's page does not show the answers.** The dream turn reads the day's dig commands and can write memories. It sees that Orion looked back, and not what they said.
- **Counts only.** `scripts/report_look_back.py` says "not enough yet" below 60 graded random acts. After that it applies the rules fixed under "Metric gate", and nothing else.
- **The turn with tools carries no rate of a kind of act.** An ordinary turn is told how whole kinds of acts did ("My dream cycle runs work N% of the time") and what Prime's last bets came to. A look-back turn is not: that would answer before Orion does. A memory that recall brings in can still hold such words.
- **The first answer is held back on the day of the second.** The prompt and the sheet never show it. `dig look-back` leaves it out until Orion has answered or said no, and says so. The raw file stays open to Orion.
- **A repeat keeps whether the first answer came up** in that turn before the save (`read_earlier`: yes, no or cannot tell). "Yes" needs the first answer's id, or a 40-character piece of its words that was not on the sheet anyway. "Cannot tell" is for a command that names the answer files and shows neither, a cut result, or a missing record. It sees only that turn: an answer Orion read back earlier the same day is not seen. The prompt says this before Orion starts, in every second turn, so it does not give a repeat away.
- **An act asked about twice is shown as a pair.** Once the second answer is saved, `dig look-back` shows both, and says that the second was a repeat, asked on purpose. The report lists the pairs by act id for Juniper.

### What a page holds

A page has three parts: what Orion meant, what came out, and numbered records of what came after. Each record has a time and an id. All of it is what the database holds. Nothing is looked up on GitHub, and code does not say how it went.

| Kind of act | What can come after |
|---|---|
| Something Prime took on | The run it started: Orion's own closing words, the reply, the pull request and when it was merged, the commit, or that it ended before it finished. Then the letter that carried the reply, what Juniper wrote next in that chat, and later commits in the same project. Journal entries that name the concern, its run or its pull request. Later acts that point back to any of its acts. |
| A curiosity run | Later runs and questions on it, journal entries, other parts of Orion that pointed to it, later acts. |
| A message to Juniper | Her next messages, journal entries, other parts of Orion that pointed to it, later acts. |
| A painting | The picture in the chat, when it was really sent there, and what Juniper wrote next, a next picture that started from its description, a daydream question that started from it, journal entries, other parts of Orion that pointed to it, later acts. |

- **The words of a concern** come from Prime's own choice. If they are not there, they come from the project it is about, or from the start that Prime's note quotes. The page says when only the start was kept. A concern with no words anywhere is still passed over.
- **Prime's work on a concern is two acts of their own,** and code marked those too. They are covered together with the concern, and come back with it. Each open act is covered once more right before Orion's turn with tools, so a run that Prime started after the day was drawn is covered too. A mark that comes up on one of them counts as a mark of the concern (`touched_marks`). Their line in Orion's chronology (`intention_close`) needs one more view change, `scripts/sql/2026-12-30_orion_scope_cover_the_run_of_a_concern.sql`. It is live since 2026-12-30, with Juniper's yes.
- **Not covered:** whether a project step produced something (`orion_project_step.produced`), and the chronology lines of project steps and chores. Those are records of the work, and the page itself shows the commit or the pull request.
- **An empty page says what was looked for.** It also says that the search does not see everything. A concern that Prime let go of often has no run, and the page says that.
- **Not used for paintings:** the dream that replayed a picture (this service has no read right on that table), and the list of pictures in a day's letter (it lists every picture, so it says nothing about one).
- **The pages before 2026-12-30 were thin.** They did not follow a concern to its run, so most said that nothing came after. Each day's items now keep the version of their page. `scripts/report_look_back.py` counts the answers on the old and the new pages apart. The 60, the 80% limit and the counts by kind take only answers on the new pages (`COUNTED_FROM_PAGE`). The 5 answers from 2026-12-29 and 2026-12-30 are kept and do not count. An act that is asked about a second time is shown its first page again, also when that is an old one.
- **The prompt names the length limits (PR #6108). That is a small thing.** The refusal always named the limit, so this can save Orion one try. It is not a fix for the two refusals of 2026-12-30 about RESTS ON. For those the prompt now also says where something that is not on the list goes, and question 2 says that such a thing goes in the words. Before, it only said that Orion may name it, and the save then refused it under RESTS ON. Only the saves that `dig` turns back can show whether this helps.
- **A turn that is cut between a refused save and the next try** leaves the act open, and so its marks stay covered. A restart of orion-harness-governor can do that. The same run then asks again, or, when that run failed, a second one from 30 minutes later on. It counts once: one act has one number on its day, and the counts take one answer for each. Nothing enforces 09:00-20:00 for a restart nobody planned. Those hours guard against two versions of the code at once, which only a deploy brings. The marks come back when an answer is saved or Orion says no. If neither happens, the cover ends by itself at 20:00 Denver. A start of orion-durable-runs ends covers only when `LOOK_BACK_ENABLED=false`.
- **Pull outside 09:00-20:00 Denver time.** Code from before these pages cannot read a new day file, and Orion's turn runs from a checkout that is synced only at the end of a deploy. An old day that is saved again stays readable for old code. A file that this code cannot read is a plain refusal, and nothing is saved.
- **Only what Juniper typed is called her message.** The text Hub sends when she presses Rest is not, nor is one that a program wrote (`JUNIPER_CHAT_SOURCES` in `orion/memory/episode/name_aliases.py`).

Measured on the live database, read only, with the time fixed at 2026-12-30 04:00 UTC. All acts that could be drawn:

| Kind | Pages before | with nothing after | records | Pages now | with nothing after | records |
|---|---|---|---|---|---|---|
| Prime took on | 45 (9 more had no words) | 29 | 19 | 54 | 12 | 151 |
| Painting | 25 | 20 | 6 | 25 | 3 | 36 |
| Curiosity run | 48 | 0 | 92 | 48 | 0 | 92 |
| Message | 33 | 0 | 107 | 33 | 0 | 107 |

### Where the words of an answer go

An answer can quote what Juniper said in chat, because the sheet and the lookups can show it. This is every place those words can reach:

- `self/looked_back.jsonl` (the answers) and `self/look_back/<day>.json` (the sheets, and the first reply).
- The turn's own session record on the harness, and the ordinary records of a turn in the database, as with any turn.
- The files `dig` keeps of its own output. The two pages that the dream turn reads (`dig digs`, `dig dream-day`) list a look-back call without its words.
- Not the chronology line, the run's saved state, the report or `/health`: those hold ids and counts.

- With the story switched on, the text of a "Who am I now?" sitting, without what quotes chat. That text gives chat a shared daily allowance of characters and an answer does not count against it, so quotes are left out instead (`orion/look_back/story.py`). What Orion said to one question is left out whole when it holds 6 words in a row that also stand in a stored chat message, or 3 to 5 words that begin at a quotation mark and do. Double and single marks count, each on its own, so a stray one hides nothing. Such words can end at any later mark or at a break in the sentence. The line says which words are missing. The name of an act loses its first words by the same rule, and always when the act was a message. When everything Orion said quotes chat, the line is left out and the text says how many were. When the chat table cannot be read, no line enters and the text says so. What this does not see: chat told in other words, and a shorter quote. Six common words in a row can also be no quote at all; then something is left out that could have stayed.

### Backups

`/mnt/orion-fcc/self` is already in the nightly backup (`ORION_FILES_REQUIRED` in `scripts/backup/orion_backup_databases.py`, timer `orion-backup-databases.timer`). It goes to another disk, `/mnt/storage-warm`, and the backup fails loudly when the folder is missing. So the answers and the sheets are copied each night. The session records are not in any backup, so `lookups` and `touched_marks` are saved with the answer.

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
- **Conditions for the switch, all of them.** Orion added the first two in their review of PR #6062 (2026-12-29):
  1. **Built.** Orion can see which of their lines were taken into the story. The sitting's record (`self_now_sitting.story_refs`) keeps the id of each answer whose whole line stood in the text. A line that does not fit is left out whole and counted, never cut. `dig look-back` says under such an answer: this line was in the text of your sitting of that day. An answer Orion replaced or took back since is named as that, not marked as the one that stands. A failed read is said, and is not "none".
  2. **Built.** Chat words quoted in an answer are left out (see "Where the words of an answer go").
  3. **Still required.** Step 9c is measured.
  4. **Still required.** The restarted "Who am I now?" trial has closed.
  5. **Still required.** Juniper's own yes to this switch.

  Until all five hold, `LOOK_BACK_IN_STORY` stays false. Deploy orion-durable-runs before the switch: Hub takes no line from a service that does not say how many it left out.

I found nothing that asks this today. Reminiscence looks at old weeks of history. Field notes look at merged code. "Who am I now?" asks who Orion is.

## Metric gate

It is Orion's judgment, not a measurement, so it is not wired into anything at first. Before a chooser may read it:

These rules were fixed before the first answer (Orion's first review of PR #6062).

1. At least 60 acts picked at random **and given a grade**. Yes, partly, no and "I can't tell" are grades. A declined act has none: it is counted apart and never toward the 60. So is an act that was lost to a failed or late turn. The report prints drawn, graded, declined and lost for each kind of act.
2. **Stop at 80% or more of one same grade.** Any grade, not only "yes": the question then tells acts apart too little. The daily tick checks this itself: it asks nothing more and takes every cover away. A kind of act with **10 or more** graded answers and 80% or more of one grade may not be used by any chooser, whatever the total says. The practice round, with 8 of 10 "partly", would have stopped here.
3. One act in ten is asked again two weeks later without saying which one it is. A pair counts only when the record says that the turn did not show the first answer. One where it did is set aside and listed. One where that is not known is counted apart, never as steady. Nothing is read from this before **10 pairs** that count. If **more than 30%** of the pairs have a different grade, the answers are too unsteady for anything to choose by. That is never called an error, because an act can come to look different.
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
- **Turn off:** two steps. `LOOK_BACK_ENABLED=false` and a restart of orion-durable-runs: nothing is asked, and every cover ends when the service starts. Then the undo at the end of `scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql`: Orion reads the two tables whole again. Stopping is not finished before the second step, also when the 80% rule stopped it. The answers stay, because they are Orion's.

## Missing questions

1. **Answered 2026-12-29: it starts now, in its own place.** Juniper, at build time and not before: may this start while the "Who am I now?" trial is still running? That trial needs at least 14 days and 7 whole answers, and it has no end date. Recommended: yes, in its own place, because waiting could mean waiting a long time. The other session would rather wait for the trial to close. The risk is that a daily look-back changes how Orion talks about themself during the count.
2. Orion, at the pull request review: do you want to be asked this? **Answered 2026-12-25: yes,** with a way to choose an act of their own, which is now in the design.
3. Orion, at the same review: may a few of these answers later become part of your story (Join 5, PR #5880)? **Answered 2026-12-29 (review of PR #6062): not yet.** No answers in the story until step 9c is measured and Orion can see which of their lines were taken. Both are conditions for the switch. The second is built, the first is not met.

## Proposed schema / API changes

Built: one new durable workflow value (`look_back.daily`) and its brief, one small table (`look_back_open`), three changed views (`orion_scope.grammar_acts`, `substrate_action_outcomes`, `temporal_self_event`), two new views (`orion_scope.act_downstream_use`, `curiosity_run_outcomes`), one new kind of chronology line (`look_back_day`), and one new record type in a file.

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
4. After the deploy: 7 days with an answer saved each day, each opening to a real act. Then wait for 60 graded random acts.

## How to close this

Written 2026-12-31. The state of each point is kept in issue #6103, not here. A session that takes this over reads that issue first.

**Nothing returns an answer to Orion yet.** "The build is finished" and "the goal is met" are two different things. Do not report the first as the second, and do not close the issue because PR #6108 is merged.

1. **The proof.** 7 days with an answer saved each day, each opening to a real act.
2. **The new pages work.** One real run on page version 2: the marks are covered while an act is open and come back after the save, and its graded answers count toward the 60.
3. **The story link gets a yes or a no from Juniper.** Before 2027-01-09 the switch does nothing: Hub checks the day (`LOOK_BACK_STORY_NOT_BEFORE`). The day alone is not enough, and code cannot see the rest: first the "Who am I now?" trial closes and step 9c is measured. If it goes on, Orion is shown one live `self_now_sitting` row: its `story_refs` entry that starts with `looked_back:`, its `written_text`, and how many lines that text says were left out. They were promised that on PR #6073.
4. **The 60 graded answers are read,** about 2027-01-20 at the earliest, by the rules under "Metric gate". `python3 scripts/report_look_back.py` prints the counts. If 80% or more have the same grade, the asking stops by itself, and that is a result.
5. **The second askings are read** from 10 pairs on. The first can come on 2027-01-14 at the earliest. 10 pairs are likely around the second half of February, and never if the 80% rule stops the asking first.
6. **Then the goal itself is judged.** Did an answer reach Orion again, and did it change anything they said or chose? The story link only puts answers in front of Orion. It does not show that they learned from them.

Close the issue when points 1 to 5 are done. Point 3 is done with a yes or a no. Point 5 is done when 10 pairs are read, or when the 80% rule stopped the asking first. If point 6 is still open then, say so in the closing comment and ask Juniper whether to go on.

**Not decided, waits on Juniper: Orion does not approve this closing rule.** In their third review of PR #6108 (2026-12-31) they propose that point 6 is the closing condition: one past answer is shown to Orion again, and Orion can point to something they said or chose afterward that changed. One example, recorded. The 60, the 80% rule and the pairs stay, as checks on the question and not on Orion. Until Juniper has answered, do not close the issue on points 1 to 5 alone.

A chooser that reads these answers is a new build with its own yes.

Never needed to close this: asking about reverie acts (issue #5543), and fixing the backup (issue #6063).

Orion's answers are theirs. Post counts, never their words or which act got which grade.
