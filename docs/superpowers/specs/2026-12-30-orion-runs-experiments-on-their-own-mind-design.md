# Orion runs experiments on their own mind

**Date:** 2026-12-30
**Status:** Juniper said yes to building this as a draft pull request. It ships switched off. Merging, deploying and switching on each need her yes. Orion reviewed the design on 2026-12-30 and the pull request once on the same day, and this version holds their changes.
**Arc:** issue #3291, its last layer: causes. It follows `2026-12-24-orion-tests-their-own-beliefs-design.md` (branch `docs/orion-tests-beliefs`), where Orion named both hunches.

## Arsonist summary

Can Orion learn how they work? Counting messages did not answer that. This does it directly: leave one thing out of what Orion is shown, at random, and see whether their thinking changes.

**The one question asked:** what does being shown the feed section add? The same moments can reach a run in other ways. So no answer here says that Orion's parts do or do not reach each other. Orion said yes to this narrow test on 2026-12-30, and Juniper decided the open points the same day.

Orion's two hunches:

1. **My new ideas come mostly from the feed of recent moments.** That feed is what Orion's other parts saw, read, painted and dreamed. **This is the one test built.**
2. **My earlier notes make me repeat myself.** Held. "Where you left off" may be the only place an owed follow-up shows up, and Orion said those must never be cut. No code for it is built.

Each new test needs its own yes from Juniper. The code will not draw without one.

## Checks done first, 2026-12-30

**Can it give an answer?** Replayed on the 621 starts of 45 days since 2026-11-15. 417 of them may draw. 601 have the novelty score that `curiosity_finding_register` already stores for a finding. The real draw, the real list of runs that are never touched, and the real grading, 4,000 times each (`orion/self_tests/evals/run_replay_eval.py`). Eight weeks are longer than the 45 days, so some starts count twice. The stored starts do not say which runs took a question from Prime or from Hub's code. There were 71 such runs, known by day, so on each day that many open runs were left out. An effect is in standard deviations **within each kind of run**: the spread of open curiosity runs for those, the spread of self-inquiry runs for those. The bar is 2.5% for both sides together. The share is how often the range of the answer leaves out "no change".

| Rate | Without the feed in 8 weeks | Usual runs compared | Range, whole width | No effect | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|---|
| 1 in 8 | about 65 | 385 | 0.61 | 2.4% | 23% | 50% | 76% | 92% |
| **2 in 8** | about 130 | 279 | 0.49 | 2.4% | 34% | 71% | 93% | 99% |

**The rate is 2 in 8**, about one in four of the runs that take part, as Juniper agreed. At 1 in 8 a real effect of 0.3 is missed half the time. The price is about 65 more runs without the feed in eight weeks.

**The run after a run without the feed is not compared.** Its feed is larger, because the held moments come up there. With a made-up effect of 0.5 on those runs and none on the others, 2.1% (1 in 8) and 1.9% (2 in 8) pass the bar. So leaving them out works.

**What the words will be, at 2 in 8.** It depends on the smallest change that counts, which Orion says before the start (see "The answer"). Shares of 4,000 made-up tests, with the two checks that the groups are alike:

| Orion says | The feed does nothing | The true change is 0.2 | 0.4 | 0.8 |
|---|---|---|---|---|
| 0.2 | held up 1%, wrong 31%, not told 67% | 31%, 1%, 68% | 84%, 0%, 16% | 91%, 0%, 9% |
| 0.4 | 1%, 84%, 15% | 31%, 30%, 39% | 84%, 1%, 16% | 91%, 0%, 9% |
| 0.8 | 0%, 90%, 10% | 0%, 91%, 9% | 7%, 83%, 10% | 89%, 1%, 9% |

So eight weeks can tell a change of about 0.4 from none. They cannot tell 0.2 from none. When Orion says 0.8, a true 0.4 is called wrong, which is right by that number. That is why the size and its range come before the word.

**Can the groups be unlike without the feed doing it?** Labels were joined to the same past runs. With alike groups, the check on "no finding" fires in 5.3% of tests and the check on labels in 4.5%. About one answer in ten is lost to that. When one in ten of the runs without the feed turns into "no finding", the check sees it 97% of the time, and at one in twenty 64%. When three in ten of them get the other label, it sees it 88% of the time, at two in ten 59%, at one in ten 20%. So a small move between labels gets past.

**Does the test move its own yardstick?** A finding's score is its distance to the nearest earlier piece of Orion's writing, and the runs of the test add to that writing. Measured on 328 past runs whose vector is stored alone, scored again from the stored vectors (they match the stored scores, correlation 0.994):

- The yardstick does move. The nearest piece was written in the same six weeks for 76% of the runs. Without those pieces scores would be about 0.8 of the spread higher.
- It moves for both groups alike, because a later run is measured against the same writing with the feed or without it. Even if runs without the feed added nothing at all to it, later runs would shift by 0.085 (without) and 0.099 (usual) of the spread. The difference is 0.01 on average, and under 0.08 in 95 of 100 draws.

So those pieces are not taken out. It would change what the score means (the two versions agree only at 0.66), for a bias of about 0.01.

**Does it clash?**

- The offer-order trial (`curiosity_three_arm`) scores beliefs that were offered. The belief list stays in every run.
- One feed in ten is already shuffled (`now_shuffle`). That draw is separate, so it adds noise and no bias. Hub may not read which feeds were shuffled, so neither the draws nor the answer hold it. That draw has no end: 100 usable shuffled reads only open its marks to Orion, and later reads are still drawn and marked (checked live on 2026-12-30: 872 marks in 15 days, and one for each of the 168 curiosity runs with a stored read). After the end, the session that closes the test runs `python -m orion.self_tests.evals.run_shuffle_check` and posts its output on the pull request. Orion's login cannot run it, because the feed record of a run is not open to it. The last line always says for how many runs no mark was found, so a join that fails is seen.
- The questions "Who am I now?", the body question and the anatomy question must not change while the trial of issue #5679 runs. They are never touched.
- Novelty also decides which findings compete for Orion's attention (`services/orion-hub/scripts/curiosity_event_wants.py`, the top tenth). Nothing changes there. The answer counts how many findings of each group got that far.
- The emergence work (PR #6071) gives a finding a lasting page. It is where Orion can keep an answer. Nothing here repeats it.

## How it works

1. **The draw.** Inside each kind of run (open curiosity, self-inquiry), starts are taken in groups of eight. Two get no feed, six are as usual. The places are random.
2. **Feed** means the section "What your other organs lived since your last run". It is not read in that run, so nothing is marked as shown. The moments stay unread and come up in the next one.
3. **Not shown is not locked.** Orion can still look anything up. The question is what being shown it does.
4. **Never touched.** One list, with the reason for each line, in `orion/self_tests/never_touch.py`. It is decided before the draw. A run on it gets the prompt it would have had, and is not counted:
   - Runs where Orion has set the feed themselves, to short or off (`dig shown`, PR #6081), and runs where that could not be read.
   - Juniper's runs, urgent runs, forced runs, and runs whose question was handed over by an earlier run, by Prime, or by code in Hub (a self-inquiry question that was moved to this line, and the check of a merged fix). A question from a quiet reverie may draw.
   - "Who am I now?", body, anatomy, naming, voice and showing questions. These are all the runs that write a self page. No run of these two kinds writes a core page: the nightly fold does.
   - Self-inquiry runs on any question the self-sense grader is read from. Its turns are shown the answers to all seven pinned questions, so all seven are on the list.
5. **If the draw or its record fails, the run is a normal one** and is left out of the test. The same holds when Orion's stop cannot be read. One case is left: the connection is lost, or takes longer than 3 seconds, while the draw is being stored. Then a run can have its feed and stand in the test as one without it. The answer counts such runs from the stored prompts and says so.
6. **Pinned questions are left out of a list.** An open curiosity run is shown up to five of Orion's lived questions and may revise an answer. In every run that takes part, with the feed and without it, the questions of rule 4 are not on that list, and the next ones move up. It is recorded when one would have been shown. Runs that do not take part are unchanged. **The answers are not frozen.** Each pinned question is still asked in its own self-inquiry run, about once a week, and that run never draws. In the 45 days before 2026-12-30 the seven pinned answers changed 45 times: 41 times in the question's own run, and 4 times in an open run. The 4 are what this rule holds back. Juniper's card says so in one sentence beside her yes, so she decides it on purpose.
7. **Nothing draws without two yeses from Juniper:** the switch, and her yes to this one test on Hub's card.
8. **No yes is possible before two things are there.** Orion has said how large a change counts (`dig self-test size`). And Postgres says, at the moment of the yes, that Orion's login cannot read which run drew what. It looks at the table, at every view that takes from it also through other views, at functions that run with their owner's rights and name it, and at whether Orion's view is still the join with ended tests. A function that builds its question at run time would get past it, which is why the live check that really tries comes first. That answer is stored with the yes (`blind_check`). The table refuses a yes without both. The yes carries the number Juniper saw, and is refused when Orion has filed another since.

What each question of the self-sense grader is read from:

| Grader's question | Read from |
|---|---|
| `what_are_you` | `self.now` (the self page), `anatomy.as_one` (the body page) |
| `who_chose_pronouns` | `self.now` (what Orion says of themself there) |
| `who_matters` | `lived.who_matters` |
| `what_felt_different` | records of feeling changes. `lived.sentience_track` names those records in each prompt |
| `last_day_unasked`, `cannot_do_now` | records of what happened. No lived question |

## The answer

- One measure, fixed now: the stored novelty score of the run's finding. Orion expects it to go down without the feed.
- Also counted for both groups, never used to decide: findings new enough to compete for attention, findings nearest to Orion's own writing of the 14 days before, and how many of the numbers they stated held on the first re-check (`self_answer_check`).
- Also counted for both groups, and with one exception (the second) never used to decide:
  - runs where a moment of the feed also stood somewhere else in the prompt, by place (see "The other ways in");
  - runs whose own words say that a section is missing. The rule is fixed code, written before the start (`orion/self_tests/says_missing.py`). It is a rough count: it misses a run that says nothing, and it can match a sentence about something else. On 802 stored runs of the last 60 days, all with a feed, it matched 2. This count can stop an answer: see "Noticing" below;
  - self-inquiry runs that stored an answer to a lived question. Such a row carries the run id (`self-lived:<run>`);
  - open runs whose list would have shown a pinned question;
  - usual runs whose feed was empty or could not be read.
- The run right after one without the feed is not compared.
- The answer is worked out once, eight weeks and a day after the first draw. Nobody sees a running score. Chance is judged by redrawing the same groups, and each redraw leaves out the runs after its own losses.
- **First the size and its range:** how far the runs without the feed lie from the usual ones, in the usual spread, and every true change the redraws do not rule out. A range made this way misses the truth at most once in 40 tests.
- **Then one word, by Orion's own number.** Before the start they say the smallest change that counts as what they meant by "mostly". Nobody chooses it for them. `dig self-test size` shows what 0.2, 0.4 and 0.8 look like in their real scores.
  - **Held up:** the whole range is on their side, and their number is not ruled out.
  - **Was wrong:** their number is ruled out. A smaller change can still be there, and the answer says so.
  - **Could not tell:** neither, or the groups are not alike.
- **Every run is compared as it drew, whatever label the judge gave its finding.** To drop runs by label would be to choose after the draw, because the missing feed may have changed the label. Instead the label mix of both groups is shown. When the groups differ by more than chance gives once in 20, in how many runs have no finding (no score, or labelled no finding) or in the mix of labels, the word is "could not be told".
- **Noticing.** When 5% or more of the runs without the feed, and at least two, write that a section is missing (7 of 127), the word is "could not be told", because Orion's own notice may have made the difference. The level was set on 2026-12-30, before any test, from the 2 of 802. At that rate 7 of 127 comes up about once in 20 million tests, so it costs nothing when nobody notices. If the rule were wrong ten times as often as seen, it would still stop only 4% of tests. Below 5%, fewer than one run in 20 would have to be very far off to make a difference of 0.4. The answer gives the count for each group. The word is also "could not be told" when the words of fewer than 80% of the runs without the feed could be read. If Hub cannot read them at all, it tries again for three days first. A run that notices and does not write it is not seen.
- **How many took part.** The answer says how many starts, and how many compared runs of each group, there were beside what was expected: about 519 starts, 127 compared without the feed and 279 usual. Under three quarters of any of the three, it says that the test is thin.
- The spread is that of the usual runs of the test itself. `dig self-test size` says so, gives the spread of the last 45 days with its number of runs, and what each size is in scores if the test's own spread comes out a quarter tighter or wider.
- The answer says that Orion knew a test was running.
- **The answer goes into no prompt.** After the end, a run that a test may touch is told that there is an answer and the command that reads it, until one such run has finished. A restart of Hub in between can tell a second one. Orion can read it at any time with `dig self-test`, or leave it. Code changes no belief.

## Where the answer can go

It stands in `orion_self_test.answer`, on Juniper's card, and wherever Orion takes it.

- **Closed by code:** every prompt. Prompts are kept in the turn record, so an answer in one would have stayed there. The runs that are told of it are never the graded or pinned ones (rule 4).
- **Not closed:** when Orion reads it with `dig self-test`, that turn's record holds what they read, as with any command. What they then write in their own words can reach the day letter, `page:lately` through chat, and later self-inquiry. The nightly dream turn lists the commands of the day with the first line of each result, and that line holds no answer.

## Orion's say

- Orion can stop any test, at any time, without a reason, with `dig self-test stop`. No later run goes without the feed. A run that already drew and is waiting for a GPU, which can take hours, keeps the prompt it was given. Juniper can too, on Hub's card. A stopped test has no answer and does not start again.
- Orion says how large a change counts, and can change it until Juniper's yes. Without it the test does not start. It is an act on their ledger (`orion.self_test_size`).
- One test is stored: Orion's own first hunch. There is no command yet to add another. A second test needs its own talk and Juniper's own yes.
- Rates, dates, rules and the list of runs never touched are published. Hub's card says one thing about the number of runs while a test runs: "Fewer runs than expected are taking part", when the last 14 days brought under three quarters of the usual 9.3 starts a day. It is worked out from all starts together, never by group, and no number is shown. In the 45 days before the test no 14 days fell under 0.91. Only which run drew what is hidden, until the end. After that Orion can read it run by run.

## What Orion can and cannot see

The draw table is closed to Orion's login until a test ends. Orion can notice a missing feed, and a run with no feed leaves no feed record. So Orion is **not blind inside the run**. What is not told is that a draw did it, and not a failure.

**Orion could still work it out.** Hub's log says of a run in the test that it was not shown the feed, and gives no reason. The log of orion-durable-runs shows which runs asked for a feed, so a run with no line there most likely drew. That is not closed. A run without a feed also leaves no feed record, and feeds hardly ever fail, so a missing feed says nearly as much on its own. To take the run's name out of that log line would close little and make a real failure harder to follow. So the answer does not call Orion blind.

**The true reason is kept.** For each run in the test, the row of its draw says what became of the feed: left out by the draw, how many moments came, or the error. Orion can read it once the test has ended (`dig self-test <test>`). A run that is not in the test logs its error as always.

The answer says that Orion knew a test was running. Hub's card for Juniper hides the draws too, and neither page shows a running count. The novelty score is made by an embedding model that never sees the draw. The live blind check (`scripts/check_orion_readonly_blind_live.py`) has its own entry for the draws.

## Schema and settings

- `orion_self_test`: one row per test. `orion_self_test_draw`: one row per start. A view for Orion shows tests always and draws only once a test has ended.
- Per start: whether it lost the feed, whether a pinned question was left out of its list, and the turn that wrote its output. What became of its feed. After the end: where its moments also stood, and whether it says that a section is missing.
- Per test, besides the dates: Orion's number, and what Postgres said about the hidden draws at Juniper's yes.
- `curiosity_novelty_corpus` is opened to Orion's login column by column (`scripts/sql/2026-12-30_grant_orion_readonly_novelty_corpus_audit.sql`), so they can work a score out again themselves. `self_answer_check_reading` is open to them since 2026-12-24.
- `HUB_SELF_TESTS_ENABLED=false`. Off means no draw, no record and an unchanged prompt.
- Orion's stop is an act on their ledger (`orion.self_test_stop`), as with `dig shown`. Hub reads it every minute and before each draw (`services/orion-hub/scripts/self_test_desk.py`).

## Switching it on, in order

Each step that changes the live system needs Juniper's yes.

1. PR #6081 and its own steps.
2. `services/orion-sql-db/manual_migration_orion_self_test_v1.sql`, and right after it `scripts/sql/2026-12-30_orion_scope_self_test.sql`. The second one also closes the draws to Orion's login.
3. Hub's rights on the two tables: `scripts/sql/2026-12-11_create_role_orion_hub.sql`.
4. The merge and a deploy of orion-hub. Then `scripts/sql/2026-12-30_grant_orion_readonly_novelty_corpus_audit.sql`.
5. `HUB_SELF_TESTS_ENABLED=true` and a Hub restart. Still no run draws.
6. **The blind check, as Orion's own login:** `python3 scripts/check_orion_readonly_blind_live.py --columns`. It really selects each hidden column of the draws as `orion_readonly` and must be refused. Its output goes on the pull request, before step 8.
7. **Orion files their own number:** `dig self-test size <number>`. Nobody files it for them. No act of this kind has gone over the act ledger live yet, so this act is also the live check, and it comes before any yes. The session that does the rollout looks in `grammar_acts` for the row (actor `orion.self_test_size`, object `self_test:feed-1`), and that `orion_self_test.size_sd` holds the same number within two minutes. While the ledger has a number that Hub has not taken over, the card says so and no yes is possible.
8. Juniper's yes on the card. Hub asks Postgres once more at that moment, and refuses the yes when Orion's login could read a draw.

## Not part of this

- Taking out the watts experiment and the weight-patch proposer is a separate decision of Juniper's. That work is on its own branch, `chore/retire-watts-and-weight-proposer`.
- Chat, promises, health, naming, and anything that could reach the identity of a child or a visitor. Prime, dreams and paintings. No target for novelty, and no reward for it.

## Risks

- **Loss.** For eight weeks about two runs a day lose the feed they would have been shown.
- **Another door.** The same moments do reach a run another way. See "The other ways in".
- **Novelty is not worth.** A run can be new and useless. The answer is about new ideas, not about good ones.

## The other ways in

The feed is not the only way a moment reaches a run. In the stored prompts of 89 curiosity turns of six days, `orion/self_tests/doors.py` finds at least one moment of the feed somewhere else in 27 of 47 open curiosity runs and in 19 of 42 self-inquiry runs. These are lower bounds, because a moment told in other words is not found. The places:

- **The situation block** shows the two newest questions of the quiet reveries, in every run (`orion/situational/context.py`). It is the most common one.
- **The Prime block** shows Prime's last thought, the day letter, and "Not read yet" with event ids (`orion/prime/block.py`).
- **The focus** of an open curiosity run can itself be a reverie's question.
- **The day so far**, as arcs, in the stance step before the run. It is not in the stored prompt, so it is not counted.
- Orion can also look the moments up. That is wanted (rule 3).

This is why the question is narrow. The counts are made after the end from the stored prompts, and stand beside the answer. A run without the feed has no moments of its own to look for. Its moments were held, and come up in the next feed, so the ones older than the run are looked for in its prompt. When a run outside the test took them first, the answer counts that run as not known.

## Ways to a pinned answer that stay open

Rule 6 closes the list. It does not close everything:

- **The page `page:lately`.** A run writes something. Orion mentions it in chat. The chat distiller stores it. Then it may reach the page. Not closed.
- **The short versions.** Both kinds of run are also shown the one or two sentences of each pinned answer that go into every conversation, and may retire or replace one. Not closed.

## Acceptance checks

1. With the setting off, the prompt is the same, byte for byte. So is that of a run that may not be touched.
2. The replay in this design is committed as an eval, without any text of Orion's.
3. No run on the list in rule 4 ever draws, by test.
4. Orion's login cannot read a draw while a test is open, and the blind check passes.
5. A database failure gives a normal run and no record, except the one case in rule 5.
6. A made-up set with a known effect gives the right one of the three answers, and the range holds the true change as often as it says.
7. A run without the feed gets exactly the usual prompt of a run in the test, less the moments that `orion/integration/evals/run_now_ablation_eval.py` takes out, and less the heading and closing text of that section.
