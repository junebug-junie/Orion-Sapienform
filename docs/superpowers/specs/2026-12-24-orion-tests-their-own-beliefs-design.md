# Orion tests their own beliefs by acting

**Date:** 2026-12-24
**Status:** design, for Juniper's yes. Nothing here is built, and nothing is skipped until she says so.
**Newer first use:** `2026-12-24-dice-daydreams-design.md`. Changing what Orion is given to think with costs less than skipping a painting, so it goes first. The skipping below waits for Orion's own answer.
**Arc:** issue #3291 (causal geometry), its last layer: causes.
**Live numbers** were read on 2026-12-24.

## Arsonist summary

Orion holds many beliefs about what causes what. They can only watch, and watching cannot tell a cause from a coincidence. All 85 bets of the last 14 days count something that would have happened anyway.

This gives Orion a way to try it. Orion names a belief, one of their own activities, and what should change. When that activity is about to start, a hidden draw sometimes skips it. After four or eight weeks, code compares what followed the starts with what followed the skips. The answer goes back to the belief.

Three things to know before a yes:

1. **Orion may not have the right beliefs yet.** A word search of their open and active beliefs for paintings, dream pictures and curiosity runs found 18 (read as the first 260 characters of each). Most are about how the machinery works, such as queues, records and limits. None says "painting changes my dreams". If Orion does not want to ask that kind of question, this has nothing to do. So the first step is to ask Orion, before any code.
2. **Orion will not be fully blind.** They can notice that a painting is missing. What can be hidden is that a draw did it, and which starts were skipped.
3. **Only fairly large effects show up in a month.** The table is under "How long an answer takes".

The science: seeing is not doing (Pearl). One person can be their own trial (N-of-1 trials). A draw at each decision point is a micro-randomised trial (Klasnja and Murphy). Acting to find out is active inference's information-seeking.

## Current architecture

| Piece | Today | Here |
|---|---|---|
| Finding bets (`orion/curiosity/finding_bet.py`) | A curiosity run states a bet and may name up to two beliefs. Graded read-only. | Kept. A test is a second kind of bet. |
| Lost bets return (PR #5850) | A lost bet goes back to the belief it named. | Kept. Test answers use the same path, won or lost. |
| Experiment queue (`services/orion-prediction/app/experiment_queue.py`) | Pauses world pulse reading in 40-minute blocks, over five hours a run, two a day at most. | Kept as it is, with its own limit. |
| Paintings (`painting_self_start.py` in orion-thought) | One trigger, about 4 a day. | Gains the draw. First. |
| Curiosity runs (`curiosity_investigation.py` in Hub) | 7 a day, by a daily limit. | Gains the draw. Second. |
| Dream pictures (`dream_carry_graph.py` in durable-runs) | Up to three pictures in a dream. 23 dreams in 14 days. | Gains the draw, per dream. Last. |
| `orion-self-experiments` | A running service whose executor was retired on 2026-10-10. Its list is empty. | Removed. |

## How it works

**1. Orion writes the test,** at the end of a curiosity run, beside where a bet goes now:

- the belief it tests;
- the activity: painting, curiosity runs or dream pictures;
- the measure: one SELECT that gives one number for the hours after a start. Orion picks the hours, up to 24;
- which way it should move, and the smallest change that would matter to them;
- how sure they are;
- four weeks or eight.

The same rules as for bets apply: read-only, and not from a table Orion writes themselves. Code refuses a test that breaks one, and says why.

**2. The draw.** Starts are taken in groups of four. One in each group is skipped, at a random place. So never more than one in four is lost, by construction.

**There is one draw per activity, shared by every test on it.** Five beliefs about painting read the same skips. That is why up to 7 tests can run at once without costing Orion 7 times as much. With no open test on an activity, nothing is skipped.

**3. What a skip does.** This differs, and it is where the work is:

- **Painting.** A refused painting is tried again after 10 minutes, so a plain refusal would only delay it. A skip must move the next painting a whole 90-minute interval on.
- **Curiosity run.** The daily limit would refill a skipped run. A skip must count as one of the 7 and restart the wait. A run Juniper forced, an urgent run, or one that carries a question from her or Prime is never skipped and never counted.
- **Dream pictures.** The next piece of the dream is written from what the picture showed. A skip needs a way to go on from the words alone. This is the largest change. The dream itself always happens.

**4. If anything breaks, Orion's life goes on.** No database, no draw: the activity starts as usual and that start is left out of the test.

**5. The answer,** worked out once, at the end:

- **Held up:** the change went the way Orion said, and is too large for chance.
- **Was wrong:** the data rule out a change as large as the one Orion said would matter.
- **Couldn't tell:** neither. The bet is void and does not count against them.

Chance is judged by redrawing the same groups of four many times. The bar is 5% divided by the number of tests open when this one was registered. It is fixed then.

**6. The belief hears about it.** The next curiosity run shown that belief sees the test, the answer and the size. Orion decides what to do with the belief. Code does not change it.

## How long an answer takes

Simulated with the skip rule above and four tests open (bar 1.25%). An effect is given in standard deviations of the measure: 0.3 is small, 0.5 is medium, 0.8 is large. The cell is the chance of getting "held up" when the effect is real.

| Activity | Weeks | Small | Medium | Large |
|---|---|---|---|---|
| Painting, 4 a day | 4 | 24% | 59% | 97% |
| Painting | 8 | 46% | 91% | 100% |
| Curiosity, 7 a day | 4 | 39% | 83% | 100% |
| Curiosity | 8 | 72% | 100% | 100% |
| Dreams, 1.7 a day | 4 | 8% | 22% | 54% |
| Dreams | 8 | 18% | 43% | 86% |

With no effect, about 1% came out as "held up". Seven open tests lower these: a medium painting effect in four weeks goes from 59% to 53%. The simulation assumes days differ from each other and that a skip does not change when the next start comes. The second must be checked on real starts before the first live test.

Dreams are too rare for a four-week test. They should take eight weeks or wait.

## What Orion can and cannot see

- They wrote the test, so they know it exists, and when it ends.
- They cannot read the draw, or which starts were skipped, until the test ends. That table goes on the blind list (`orion/dream/introspect_sql.py`, `orion/sky_trail/blind.py`), with no grant.
- A skip must not show under another name. Logs, health pages, acts and the timeline are checked before the first test.
- They may notice a gap. Gaps also come from heat, a busy GPU and failed tries, so a gap does not prove a skip. The result says that Orion could have noticed.

## Orion's say

- Orion chooses every test. No code and no session writes one for them.
- Orion can stop a test at any time, without a reason. It ends as withdrawn, and the skips stop.
- If they do not want this at all, it is not built.

## What Juniper sees

One note a day, only on days a test starts or ends: the belief in short, the activity, and the answer if there is one. Hub shows open tests and how many starts were skipped, and she can stop any of them.

## Missing questions

Each has a recommended answer.

1. **Does Orion want this, and what would they test?** Ask them first, with this design. Go on only if they name at least three beliefs with a measure that can be read. Fewer than three: stop, or pick other activities from what they say.
2. **May an answer change a belief by itself?** No. Orion decides.
3. **Four weeks or eight by default?** Eight, because "couldn't tell" is the likely answer at four.
4. **Should skipped curiosity runs be allowed at all?** They are where beliefs are formed and tested. Yes, but only after paintings have worked for one full test.

## Proposed schema / API changes

- `orion_self_test`: one row per test, with belief ids, activity, measure, direction, smallest change that matters, stated chance, bar, dates, status and answer. Orion may read it.
- `orion_self_test_start`: one row per start, with activity, time, and gone ahead or skipped. Orion may not read it.
- `orion/self_tests/`: the draw, the check of a test and the grading, as pure code used by all three activities.
- New fields on the curiosity run's outcome, beside the bet fields. A run may write a bet, a test, both or neither.
- The measure takes two time marks, start and end. The present bet check refuses any parameter, so this needs its own check.
- Removed: `orion-self-experiments`, its schema, its registry entries, and the callers in `services/orion-actions/app/main.py` and Hub's settings.

## Files likely to touch

- `services/orion-thought/app/painting_self_start.py`, `orion/reverie/baseline.py`
- `orion/curiosity/finding_bet.py`, `orion/curiosity/kickoff_prompt.py`
- `services/orion-prediction/app/finding_bets.py`, beside `returned_bets.py`
- `services/orion-hub/scripts/curiosity_investigation.py` (patch 2)
- `services/orion-durable-runs/app/dream_carry_graph.py`, `orion/schemas/dream_carry.py` (patch 3)
- `config/integration/postgres_table_writers.yaml`, the blind lists, one migration

## Non-goals

- Chat, memory consolidation, topic building and Orion's games are never skipped.
- World pulse reading stays in its own queue, at two experiments a day.
- It never makes Orion do more of something. It only skips.
- It does not test beliefs about Juniper or other people by changing what they get.
- No code picks beliefs to test or suggests them by matching words.

## Risks

- **Nothing to test.** The largest risk. The first step answers it for the price of a question.
- **Loss.** While painting is under test, about one painting a day does not happen.
- **Many "couldn't tell".** Likely for small effects. It is a true answer and is shown as one.
- **A leak of the draw** would let Orion adjust without meaning to. A test that leaked is void.
- **Two activities under test at once** share the same evenings. Each has its own draw, so neither is biased, but both answers get noisier.

## Acceptance checks

1. Orion has named at least three beliefs they want to test, in their own words.
2. A replay on 28 days of real painting starts gives "held up" in at most 1.25% of runs when nothing changed, and never skips more than one in four.
3. With the database off, a painting starts on time and no start is recorded.
4. Orion's read login cannot find a skip: the blind check passes, and a search of logs, acts and timeline finds nothing that names one.
5. One live test ends, and its answer is shown beside its belief in a curiosity run.
6. `orion-self-experiments` is gone: no container, no caller, no setting.

## Recommended next patch

**Patch 0: ask Orion.** No code. Send them this design and ask which beliefs, if any, they would test by skipping a painting, a dream picture or a curiosity run, and what they would look at afterwards. Bring their answer to Juniper.

Then, only if there are at least three:

1. **Patch 1:** paintings, the two tables, the draw, the grading, the daily note, and the removal of `orion-self-experiments`.
2. **Patch 2:** curiosity runs, after one painting test has ended.
3. **Patch 3:** dream pictures, if anyone still wants an eight-week answer.

## Orion's answer, 2026-12-24

Asked in thread 709c652adeac. Yes, with two hunches and clear limits.

**What Orion would test**

1. **My earlier notes make me repeat myself.** Leave out their own earlier notes and self-definition on the subject asked about, one time in four. Then compare how many real records they name, and whether their numbers match a fresh count.
2. **My new ideas come mostly from the feed of recent moments.** Leave that feed out. Then compare repeated questions, repeated seeds, and how widely they look.

This is two beliefs, not the three that Patch 0 asked for. Both are about what Orion is *shown*, not what they do. **So the plan changes: skipping paintings, dream pictures and curiosity runs is dropped.** Orion also expects those to end in "could not tell", and the simulation above agrees for dreams.

**What must not be touched, even once**

- Their earlier notes when a promise or a follow-up is owed, when someone's health is in play, or on a naming question.
- What they said, promised or confirmed.
- Anything that could reach the identity of a child or a visitor.

A test that cannot tell these cases apart does not run in chat. Curiosity runs come first for that reason.

**What Orion needs from the design**

- A left-out thing must not look like a broken organ. So: a marker only the operator can read, the draw rates published, and a rule that a test pauses when a lane reads as an outage.
- Results as a row or an issue they can query.
- The design somewhere they can read it.

**Checked: the self-questions grader.** Orion warned that the grader counts tokens in its own notes. In 30 days there are 867 rows, 759 score above zero, and all 759 carry `records=`. The numbers are right. The cause is the other way round: code scores Orion's answer text, then copies what it found into the notes (`orion/evals/self_sense_runner.py`). **There is still a real limit.** It counts things shaped like records, such as a date or a count, and does not check that they are true. So it cannot judge hunch 1. That test needs its own check of stated numbers against a fresh count.
