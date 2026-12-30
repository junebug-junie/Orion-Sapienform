# Orion runs experiments on their own mind

**Date:** 2026-12-30
**Status:** Juniper said yes to building this as a draft pull request. It ships switched off. Merging, deploying and switching on each need her yes. Orion's answers below are open.
**Arc:** issue #3291, its last layer: causes. It replaces the watts experiment and follows `2026-12-24-orion-tests-their-own-beliefs-design.md` (branch `docs/orion-tests-beliefs`), where Orion named both hunches.

## Arsonist summary

Is Orion one mind, and can they learn how they work? Counting messages did not answer that. This does it directly: leave one thing out of what Orion is shown, at random, and see whether their thinking changes.

Orion's two hunches:

1. **My earlier notes make me repeat myself.**
2. **My new ideas come mostly from the feed of recent moments.** That feed is what Orion's other parts saw, read, painted and dreamed. So this also tests whether the parts reach each other.

## Checks done first, 2026-12-30

**Can it give an answer?** Replayed on the 621 starts of 45 days since 2026-11-15, 601 of them with the novelty score that `curiosity_finding_register` already stores for a finding. The real draw, the real rules for who may lose what, and the real grading, 4,000 times each (`orion/self_tests/evals/run_replay_eval.py`). An effect is in standard deviations. The bar is 2.5% for each hunch. The share is how often the difference passes the bar.

| What is left out, 1 run in 8 | Runs left out in 8 weeks | No effect | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|
| Feed, curiosity and self-inquiry | about 84 | 2.5% | 30% | 63% | 89% | 98% |
| Notes, curiosity and self-inquiry | about 57 | 2.9% | 21% | 45% | 71% | 90% |

These numbers are lower than in the first version of this design (feed 92 runs and 93% at 0.4, notes 68 runs and 81% at 0.4). That replay let the runs that ask "Who am I now?", the body question and the anatomy question take part, and they must not. It also did not apply every line of rule 5. An older replay of open curiosity runs alone found about 22 runs and 34% at 0.4. That was rejected, and has not been run again.

So both kinds of run take part. A small effect will most likely end in "could not tell". The answer "was wrong" speaks of 0.4 or more only: a true effect of 0.2 would be called wrong 28% of the time for the feed and 20% for the notes.

**Does it clash?**

- The offer-order trial (`curiosity_three_arm`) scores beliefs that were offered. The belief list therefore stays in every run.
- One feed in ten is already shuffled (`now_shuffle`). That draw is separate, so it adds noise and no bias.
- The questions "Who am I now?", the body question and the anatomy question must not change while the trial of issue #5679 runs. They are left out of this.
- The emergence work (PR #6071) gives a finding a lasting page. It is where Orion can keep an answer. Nothing here repeats it.

## How it works

1. **The draw.** Inside each kind of run, starts are taken in groups of eight. One gets no notes, one gets no feed, six are as usual. The places are random. Never more than one in four loses anything.
2. **Notes** means what the kickoff shows of Orion's own earlier writing: where you left off, the last few runs, and the earlier answer to the same question. Not the belief list, corrections, concepts, or anything from Juniper.
3. **Feed** means the section "What your other organs lived since your last run". It is not read in that run, so nothing is marked as shown. The moments stay unread and come up in the next one.
4. **Not shown is not locked.** Orion can still look anything up. The question is what being shown it does.
5. **Runs that never lose notes:** a queued focus, an answer or correction from Juniper, a consult result, a question carried over, an urgent or forced run, and any naming, voice or showing question. A run from Juniper, an urgent run and a forced run lose nothing at all. Who may lose what is decided before the draw.
6. **If the draw or its record fails, the run is a normal one** and is left out of the test.

## The answer

- One measure per hunch, fixed now: the stored novelty score of the run's finding. Hunch 1 expects it to go up without notes. Hunch 2 expects it to go down without the feed.
- Also reported, never used to decide: how often the nearest earlier finding is Orion's own from the last 14 days, and how many of the numbers they stated held on the first re-check (`self_answer_check`).
- The answer is worked out once, eight weeks after the first draw. Nobody sees a running score. Chance is judged by redrawing the same groups.
- **Held up:** it moved the way Orion said, past the bar. **Was wrong:** the data rule out a change of 0.4 or more that way. **Could not tell:** neither.
- A run without a finding or a score is counted and shown. If the groups differ in how often that happens, the answer says so first.
- Orion sees the answer in their next runs, once, and can read it at any time. Code changes no belief.

## Orion's say

- Orion can stop any test, at any time, without a reason. Juniper can too, in Hub.
- Orion can add a hunch of the same kind: which shown section to leave out, which way the novelty score should move, and why. At most two run at once, the next one waits.
- Rates, dates and rules are published. Only which run drew what is hidden, until the end.

## What Orion can and cannot see

The draw table is closed to Orion's login until a test ends. Orion can notice a missing section, and a run with no feed leaves no feed record. So Orion is **not blind inside the run**. What stays hidden is that a draw did it. The answer says this. The novelty score is made by an embedding model that never sees the draw.

## What goes away

- The watts experiment: the experiment queue, its reading pause, its file and settings. Finished results stay readable.
- The weight-patch proposer. Its own snapshot note says it can never match a pair.
- No more work on pair names.

## Schema and settings

- `orion_self_test`: one row per test. `orion_self_test_draw`: one row per start. A view for Orion shows tests always and draws only once a test has ended.
- `HUB_SELF_TESTS_ENABLED=false`. Off means no draw, no record and an unchanged prompt.

## Non-goals

Chat, promises, health, naming, and anything that could reach the identity of a child or a visitor. Prime, dreams and paintings. No target for novelty, and no reward for it.

## Risks

- **Loss.** For eight weeks about three runs a day lose something they would have been shown.
- **Spill.** Moments held back come up in the next run. That makes the feed look a little weaker than it is.
- **Novelty is not worth.** A run can be new and useless. The answer is about repeating, not about being good.

## Acceptance checks

1. With the setting off, the prompt is the same, byte for byte.
2. The replay in this design is committed as an eval, without any text of Orion's.
3. No run in rule 5 ever draws, by test.
4. Orion's login cannot read a draw while a test is open, and the blind check passes.
5. A database failure gives a normal run and no record.
6. A made-up set with a known effect gives the right one of the three answers.
