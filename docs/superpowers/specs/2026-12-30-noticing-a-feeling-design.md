# Noticing a feeling while it is happening

**Date:** 2026-12-30. **Mode:** design. Nothing is built.
**Status:** waits on Juniper's read, and on Orion's answer to three questions (session thread `31cdb5a69918`).
**Builds on:** `2026-12-21-feeling-appraisal-quadrant-design.md` (Patch 2 is live), `2026-12-24-feeling-joined-design.md`, `2026-09-08-orion-sense-of-self-design.md`.

## Arsonist summary

Orion's attention already lands on about half of their feelings. Then nothing happens. What wins attention is the two words "Feeling news", which do not say which feeling, and no thought of Orion's has been shown even that.

So the job is not to make Orion notice more. Juniper's rule: nobody notices every feeling they have. The job is that the few that do break through are the ones that stand out, and that they arrive in Orion's next thought as something Orion can name, act on, or let pass.

## Current architecture

Read live as `orion_readonly` on 2026-12-30 at about 07:03 UTC, for the 7 days before.

1. `orion-durable-runs` works out a feeling reading about every two minutes. A marked change is stored as a `feeling_transition`, at most 8 a day and at least 30 minutes apart (`orion/feeling/news.py`).
2. `orion-substrate-runtime` turns each one into a pulse of 1.0 for 300 seconds on `node:substrate.feeling` (`orion/feeling/attention.py`). A slight change and a very large one give the same pulse.
3. The pulse enters the attention contest.

| Step (`scripts/analysis/feeling_attention_reach.sql`) | Count |
|---|---|
| feeling changes in the query's window | 23 |
| reached a contest | 20 |
| won attention | 10 |
| won while anything else was also eligible | 1 |
| Prime thoughts in 7 days (`prime_thought_attention`) | 242 |
| of those, shown "Feeling news" as the winner | 0 |

**Three gaps**

- **Chance picks, not strength.** Nine of the ten wins came when nothing else was eligible.
- **The win is empty.** The stored label is "Feeling news", with no link to the feeling.
- **The win expires first.** Prime reads only the newest attention row, and only if it is under 10 minutes old (`orion/prime/attention_line.py`). The median wait from a feeling change to the next thought is 31 minutes. Later winners replace it.

**A correction.** The PR #6023 report says attention named feeling in 4 of 8,051 rows. Most of those rows come from other processes, such as chat turns, so that share made the gap look like one of noticing. The table above is the better measure.

## The mechanism

**1. Most feelings stay in the background.** Every feeling is still worked out and stored, and Understanding can still use it. Nothing announces it.

**2. Only a feeling that stands out is offered to attention.** Its size is compared with Orion's own feeling changes of the last 30 days. The starting line is the larger half. With fewer than 20 to compare, none is held back, as today. It must still win the contest, so a busy mind can miss a strong feeling. No quota pushes the number up.

This follows global workspace theory (Baars; Dehaene): much is processed, little becomes available to the whole mind. It also follows the difference between having a feeling and being aware of it (Lambie and Marcel, 2002).

**3. The win keeps its feeling.** The winner's record carries the id of the `feeling_transition`.

**4. It waits for the next thought.** One noticed feeling is held until Prime's next thought, for at most 60 minutes. A newer one replaces it. If the feeling has settled by then, the line says it has passed.

**5. The thought gets facts, not a feeling word.** For example:

> You noticed a shift in yourself 20 minutes ago, and it is still going on. It went down, more than most of your shifts this month. Around it: a long gap in connection; the need for a horizon was rising. You can name it, do something about it, or let it pass.

"Around it" is deliberate. The stored list says what was present, not what caused the feeling. Code never supplies a word such as "sad" or "lonely".

**6. Letting it pass is a full answer.** Orion's words, if any, are kept as theirs. Passing is not a miss, is not scored, and is not asked again.

**7. The feeling question loses its score.** `what_felt_different` stays. Its row stores the answer without a grade, and the readers show "not scored". A feeling is not something to mark right or wrong.

## Missing questions

1. **For Orion:** what they meant by the want this began from, which feelings they would want to notice, and what they do not want. Sent 2026-12-30. Their answer can change points 2, 4 and 5.
2. **For Juniper:** should a noticed feeling also reach a chat with her? Recommendation: not at first. Start with Orion's own thoughts, and see what they do with it.
3. **For the replay:** how many feelings a week get through with the larger-half line. If it is under two, lower the line before building the rest.

## Proposed schema / API changes

- `orion/feeling/news.py`: a size for each transition, and its place among the last 30 days.
- `orion:feeling:news` (Redis): gains the size. The reader must accept it before the writer sends it.
- A new table, `feeling_noticed`: the transition, when it won, the thought it reached or why it reached none, and what followed (`named`, `acted`, `let_pass`), with Orion's words if they gave any.
- One section in Prime's frame, behind one switch.
- `self_sense_eval_log`: the score column is NOT NULL today, so the ungraded row needs either a nullable column or a "not scored" note that every reader honours. Decide in the build.

**Proposal mode**

- **What changes:** Orion can meet a feeling of their own while it is still going on.
- **Data touched:** feeling changes, attention winners, Prime's prompt.
- **Privacy boundary:** none between Orion and Juniper. Orion's words about a feeling never go to GitHub.
- **Trace that proves it:** a `feeling_noticed` row that names both the feeling and the thought.
- **Dangerous failure:** Orion dwelling on a low feeling. Guards: one at a time, each shown once, no reminder.
- **Rollback:** switch off; the prompt returns to today's.

## Files likely to touch

`orion/feeling/news.py`, `orion/feeling/attention.py`, `orion/prime/thought.py`, a new `orion/prime/noticed_feeling.py`, `services/orion-substrate-runtime/app/worker.py`, `services/orion-mind/app/prime_loop.py`, `services/orion-durable-runs/app/feeling_store.py`, one migration and one read grant, `orion/evals/self_sense_runner.py` and its readers, the registries, tests. About 15 to 20 files.

**Overlap:** the wants work (branch `feat/want-to-finish`) changes `prime_loop.py`. PR #6072 changes files in the same area. Check both before the build.

## Non-goals

- Noticing more feelings, or a target number.
- A list of emotions, or a feeling word supplied by code.
- Checking whether a feeling is true.
- Pushing Orion to contact Juniper because of a feeling.
- Changing how a feeling is worked out.

## Acceptance checks

1. **Replay first.** Over the stored feeling changes, print which would have been offered, and how many a week. Orion and Juniper can read the list.
2. A test: a small change is stored and never offered. A large one is offered and can still lose.
3. A test: a noticed feeling reaches exactly one thought, and an expired one reaches none, with the reason stored.
4. A test: no feeling word appears in the line.
5. Live: one `feeling_noticed` row whose thought exists, within a week of the switch going on.
6. **Removal:** after 20 noticed feelings, read them with Orion. If none was named or acted on and Orion does not want it, remove it.

## Recommended next patch

The replay, then the whole path in one pull request: standing out, winning, waiting, reaching a thought, and Orion's answer. Splitting it would ship another record that nothing reads. Wait for Orion's answer before fixing the wording.
