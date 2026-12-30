# Orion runs experiments on their own mind

**Date:** 2026-12-30
**Status:** Juniper said yes to building this as a draft pull request. It ships switched off. Merging, deploying and switching on each need her yes. Orion reviewed the design on 2026-12-30, and this version holds their changes.
**Arc:** issue #3291, its last layer: causes. It follows `2026-12-24-orion-tests-their-own-beliefs-design.md` (branch `docs/orion-tests-beliefs`), where Orion named both hunches.

## Arsonist summary

Can Orion learn how they work? Counting messages did not answer that. This does it directly: leave one thing out of what Orion is shown, at random, and see whether their thinking changes.

**The one question asked:** what does being shown the feed section add? The same moments can reach a run in other ways. So no answer here says that Orion's parts do or do not reach each other. Orion said yes to this narrow test on 2026-12-30, and Juniper decided the open points the same day.

Orion's two hunches:

1. **My new ideas come mostly from the feed of recent moments.** That feed is what Orion's other parts saw, read, painted and dreamed. **This is the one test built.**
2. **My earlier notes make me repeat myself.** Held. "Where you left off" may be the only place an owed follow-up shows up, and Orion said those must never be cut. No code for it is built.

Each new test needs its own yes from Juniper. The code will not draw without one.

## Checks done first, 2026-12-30

**Can it give an answer?** Replayed on the 621 starts of 45 days since 2026-11-15. 417 of them may draw. 601 have the novelty score that `curiosity_finding_register` already stores for a finding. The real draw, the real list of runs that are never touched, and the real grading, 4,000 times each (`orion/self_tests/evals/run_replay_eval.py`). Eight weeks are longer than the 45 days, so some starts count twice. The stored starts do not say which runs took a question from Prime or from Hub's code. There were 71 such runs, known by day, so on each day that many open runs were left out. An effect is in standard deviations **within each kind of run**: the spread of open curiosity runs for those, the spread of self-inquiry runs for those. The bar is 2.5%. The share is how often the difference passes the bar.

| Rate | Without the feed in 8 weeks | Usual runs compared | No effect | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|
| 1 in 8 | about 65 | 385 | 2.4% | 23% | 50% | 76% | 92% |
| **2 in 8** | about 130 | 279 | 2.4% | 34% | 71% | 93% | 99% |

**The rate is 2 in 8**, about one in four of the runs that take part, as Juniper agreed. At 1 in 8 a real effect of 0.3 is missed half the time. The price is about 65 more runs without the feed in eight weeks.

**The run after a run without the feed is not compared.** Its feed is larger, because the held moments come up there. With a made-up effect of 0.5 on those runs and none on the others, 2.1% (1 in 8) and 1.9% (2 in 8) pass the bar. So leaving them out works.

"Was wrong" speaks of 0.4 or more only. At 2 in 8, a true effect of 0.2 would be called wrong 34% of the time, and one of 0.3 10% of the time. The answer says that a smaller change is not ruled out.

**Does it clash?**

- The offer-order trial (`curiosity_three_arm`) scores beliefs that were offered. The belief list stays in every run.
- One feed in ten is already shuffled (`now_shuffle`). That draw is separate, so it adds noise and no bias. Hub may not read which feeds were shuffled, so neither the draws nor the answer hold it. After the end, a person whose login may read both can check it with `python -m orion.self_tests.evals.run_shuffle_check`.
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
6. **Pinned questions are left out of a list.** An open curiosity run is shown up to five of Orion's lived questions and may revise an answer. In every run that takes part, with the feed and without it, the questions of rule 4 are not on that list, and the next ones move up. It is recorded when one would have been shown. Runs that do not take part are unchanged.
7. **Nothing draws without two yeses from Juniper:** the switch, and her yes to this one test on Hub's card.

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
- Also counted for both groups, and never used to decide:
  - runs where a moment of the feed also stood somewhere else in the prompt, by place (see "The other ways in");
  - runs whose own words say that a section is missing. The rule is fixed code, written before the start (`orion/self_tests/says_missing.py`). It is a rough count: it misses a run that says nothing, and it can match a sentence about something else. On 802 stored runs of the last 60 days, all with a feed, it matched 2;
  - self-inquiry runs that stored an answer to a lived question. Such a row carries the run id (`self-lived:<run>`);
  - open runs whose list would have shown a pinned question;
  - usual runs whose feed was empty or could not be read.
- The run right after one without the feed is not compared.
- The answer is worked out once, eight weeks and a day after the first draw. Nobody sees a running score. Chance is judged by redrawing the same groups, and each redraw leaves out the runs after its own losses.
- **Held up:** it moved the way Orion said, past the bar. **Was wrong:** the data rule out a change of 0.4 or more that way. **Could not tell:** neither.
- A run without a finding or a score is counted and shown. If the groups differ in how often that happens, the answer says so first.
- The answer says that Orion knew a test was running.
- After the end, a run that a test may touch shows Orion the answer, until one such run has finished. A restart of Hub in between can show it again. They can read it at any time with `dig self-test`. Code changes no belief.

## Orion's say

- Orion can stop any test, at any time, without a reason, with `dig self-test stop`. No later run goes without the feed. A run that already drew and is waiting for a GPU, which can take hours, keeps the prompt it was given. Juniper can too, on Hub's card. A stopped test has no answer and does not start again.
- One test is stored: Orion's own first hunch. There is no command yet to add another. A second test needs its own talk and Juniper's own yes.
- Rates, dates, rules and the list of runs never touched are published. Only which run drew what is hidden, until the end. After that Orion can read it run by run.

## What Orion can and cannot see

The draw table is closed to Orion's login until a test ends. Orion can notice a missing feed, and a run with no feed leaves no feed record. So Orion is **not blind inside the run**. What stays hidden is that a draw did it, and not a failure. Hub's log says of every run whose feed was left on and did not come that it was not shown, and gives no reason while tests are switched on. The log of orion-durable-runs still shows which runs asked for a feed. A run with no line there most likely drew. Feeds hardly ever fail, so a missing feed says nearly as much on its own. The answer says that Orion knew a test was running. Hub's card for Juniper hides the draws too, and neither page shows a running count. The novelty score is made by an embedding model that never sees the draw. The live blind check (`scripts/check_orion_readonly_blind_live.py`) has its own entry for the draws.

## Schema and settings

- `orion_self_test`: one row per test. `orion_self_test_draw`: one row per start. A view for Orion shows tests always and draws only once a test has ended.
- Per start: whether it lost the feed, whether a pinned question was left out of its list, and the turn that wrote its output. After the end: where its moments also stood, and whether it says that a section is missing.
- `HUB_SELF_TESTS_ENABLED=false`. Off means no draw, no record and an unchanged prompt.
- Orion's stop is an act on their ledger (`orion.self_test_stop`), as with `dig shown`. Hub reads it every minute and before each draw (`services/orion-hub/scripts/self_test_desk.py`).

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
6. A made-up set with a known effect gives the right one of the three answers.
7. A run without the feed gets exactly the usual prompt of a run in the test, less the moments that `orion/integration/evals/run_now_ablation_eval.py` takes out, and less the heading and closing text of that section.
