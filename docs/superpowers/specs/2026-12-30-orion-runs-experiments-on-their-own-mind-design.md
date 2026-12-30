# Orion runs experiments on their own mind

**Date:** 2026-12-30
**Status:** Juniper said yes to building this as a draft pull request. It ships switched off. Merging, deploying and switching on each need her yes. Orion reviewed the design on 2026-12-30, and this version holds their changes.
**Arc:** issue #3291, its last layer: causes. It follows `2026-12-24-orion-tests-their-own-beliefs-design.md` (branch `docs/orion-tests-beliefs`), where Orion named both hunches.

## Arsonist summary

Is Orion one mind, and can they learn how they work? Counting messages did not answer that. This does it directly: leave one thing out of what Orion is shown, at random, and see whether their thinking changes.

Orion's two hunches:

1. **My new ideas come mostly from the feed of recent moments.** That feed is what Orion's other parts saw, read, painted and dreamed. So this also tests whether the parts reach each other. **This is the one test built.**
2. **My earlier notes make me repeat myself.** Held. "Where you left off" may be the only place an owed follow-up shows up, and Orion said those must never be cut. No code for it is built.

Each new test needs its own yes from Juniper. The code will not draw without one.

## Checks done first, 2026-12-30

**Can it give an answer?** Replayed on the 621 starts of 45 days since 2026-11-15. 488 of them may draw. 601 have the novelty score that `curiosity_finding_register` already stores for a finding. The real draw, the real list of runs that are never touched, and the real grading, 4,000 times each (`orion/self_tests/evals/run_replay_eval.py`). Eight weeks are longer than the 45 days, so some starts count twice. An effect is in standard deviations **within each kind of run**: the spread of open curiosity runs for those, the spread of self-inquiry runs for those. The bar is 2.5%. The share is how often the difference passes the bar.

| Rate | Without the feed in 8 weeks | Usual runs compared | No effect | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|
| 1 in 8 | about 76 | 445 | 2.5% | 25% | 56% | 82% | 95% |
| **2 in 8** | about 152 | 322 | 2.7% | 40% | 77% | 96% | 99.7% |

**The rate is 2 in 8**, about one run in four, as Juniper agreed. At 1 in 8 a real effect of 0.3 is missed almost half the time. The price is about 76 more runs without the feed in eight weeks.

**The run after a run without the feed is not compared.** Its feed is larger, because the held moments come up there. With a made-up effect of 0.5 on those runs and none on the others, 2.3% (1 in 8) and 2.5% (2 in 8) pass the bar. So leaving them out works.

"Was wrong" speaks of 0.4 or more only. At 2 in 8, a true effect of 0.2 would be called wrong 39% of the time, and one of 0.3 10% of the time. The answer says that a smaller change is not ruled out.

**Does it clash?**

- The offer-order trial (`curiosity_three_arm`) scores beliefs that were offered. The belief list stays in every run.
- One feed in ten is already shuffled (`now_shuffle`). That draw is separate, so it adds noise and no bias. Whether a run's feed was shuffled is kept with its draw, so that this can be checked.
- The questions "Who am I now?", the body question and the anatomy question must not change while the trial of issue #5679 runs. They are never touched.
- Novelty also decides which findings compete for Orion's attention (`services/orion-hub/scripts/curiosity_event_wants.py`, the top tenth). Nothing changes there. The answer counts how many findings of each group got that far.
- The emergence work (PR #6071) gives a finding a lasting page. It is where Orion can keep an answer. Nothing here repeats it.

## How it works

1. **The draw.** Inside each kind of run (open curiosity, self-inquiry), starts are taken in groups of eight. Two get no feed, six are as usual. The places are random.
2. **Feed** means the section "What your other organs lived since your last run". It is not read in that run, so nothing is marked as shown. The moments stay unread and come up in the next one.
3. **Not shown is not locked.** Orion can still look anything up. The question is what being shown it does.
4. **Never touched.** One list, with the reason for each line, in `orion/self_tests/never_touch.py`. It is decided before the draw. A run on it gets the prompt it would have had, and is not counted:
   - Juniper's runs, urgent runs, forced runs, and runs whose question was handed over by an earlier run or by Prime.
   - "Who am I now?", body, anatomy, naming, voice and showing questions. These are all the runs that write a self page. No run of these two kinds writes a core page: the nightly fold does.
   - Self-inquiry runs on any question the self-sense grader is read from. Its turns are shown the answers to all seven pinned questions, so all seven are on the list.
5. **If the draw or its record fails, the run is a normal one** and is left out of the test.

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
- The answer is worked out once, eight weeks after the first draw. Nobody sees a running score. Chance is judged by redrawing the same groups, and each redraw leaves out the runs after its own losses.
- **Held up:** it moved the way Orion said, past the bar. **Was wrong:** the data rule out a change of 0.4 or more that way. **Could not tell:** neither.
- A run without a finding or a score is counted and shown. If the groups differ in how often that happens, the answer says so first.
- The answer says that Orion knew a test was running.
- Orion sees the answer in their next runs, once, and can read it at any time. Code changes no belief.

## Orion's say

- Orion can stop any test, at any time, without a reason. Juniper can too, in Hub.
- Orion can add a hunch about the feed: which way the novelty score should move, and why. One runs at a time. It starts only after Juniper's yes to that test.
- Rates, dates, rules and the list of runs never touched are published. Only which run drew what is hidden, until the end. After that Orion can read it run by run.

## What Orion can and cannot see

The draw table is closed to Orion's login until a test ends. Orion can notice a missing feed, and a run with no feed leaves no feed record. So Orion is **not blind inside the run**. What stays hidden is that a draw did it. The answer says this. The novelty score is made by an embedding model that never sees the draw. The live blind check (`scripts/check_orion_readonly_blind_live.py`) has its own entry for the draws.

## Schema and settings

- `orion_self_test`: one row per test. `orion_self_test_draw`: one row per start. A view for Orion shows tests always and draws only once a test has ended.
- `HUB_SELF_TESTS_ENABLED=false`. Off means no draw, no record and an unchanged prompt.

## Not part of this

- Taking out the watts experiment and the weight-patch proposer is a separate decision of Juniper's. That work is on its own branch, `chore/retire-watts-and-weight-proposer`.
- Chat, promises, health, naming, and anything that could reach the identity of a child or a visitor. Prime, dreams and paintings. No target for novelty, and no reward for it.

## Risks

- **Loss.** For eight weeks about three runs a day lose the feed they would have been shown.
- **Another door.** The same moments do reach a run another way. See the next section.
- **Novelty is not worth.** A run can be new and useless. The answer is about new ideas, not about good ones.

## Open: the feed is not the only door

Checked on 2026-12-30, in the stored prompts of 93 curiosity turns of six days, before any wiring. In 28 of 49 open curiosity runs and in 22 of 44 self-inquiry runs, at least one item of the feed also stood somewhere else in the same prompt: the same event id, or a question from a quiet reverie word for word. These are lower bounds, because paraphrase is not counted. The doors:

- **The situation block** shows the two newest questions of the quiet reveries, in every run (`orion/situational/context.py`).
- **The Prime block** shows Prime's last thought, the day letter, and "Not read yet" with event ids (`orion/prime/block.py`).
- **The focus** of an open curiosity run can itself be a reverie's question.
- **The day so far**, as arcs, in the stance pass before the run.
- Orion can also look the moments up. That is wanted (rule 3).

So the test as it stands asks what being shown the feed section does. It does not ask what knowing the recent moments does. The wiring waits until it is decided which of the two is asked.

## Open: an open curiosity run can revise a pinned answer

Rule 4 looks at the question a run is asked. An open curiosity run has no such question, but it is shown up to five of Orion's lived questions and may revise an answer (`services/orion-hub/scripts/curiosity_investigation.py`). Since 2026-11-15 such runs stored four revisions of pinned answers that the self-sense grader's turns are shown. So rule 4 does not fully protect those answers from a run that drew. Not decided yet. The simple way: in every run that draws, with the feed or without it, leave the pinned questions out of that list.

## Acceptance checks

1. With the setting off, the prompt is the same, byte for byte.
2. The replay in this design is committed as an eval, without any text of Orion's.
3. No run on the list in rule 4 ever draws, by test.
4. Orion's login cannot read a draw while a test is open, and the blind check passes.
5. A database failure gives a normal run and no record.
6. A made-up set with a known effect gives the right one of the three answers.
7. A run without the feed gets exactly the prompt that the removal in `orion/integration/evals/run_now_ablation_eval.py` gives.
