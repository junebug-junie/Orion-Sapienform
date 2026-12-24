# Ask Orion: was it worth doing?

Status: PROPOSAL, one page. Not approved to build. Juniper agreed on 2026-12-24 that this is the goal.
Replaces the idea of calculating it. Why that failed: `2026-12-24-act-consequence-design.md`.

## The goal

Orion learns which of their own acts were worth doing. Today almost every act is marked a success because the run finished, so there is nothing to learn from.

## The idea

Once a day, Orion looks back at three things they did 3 to 10 days ago, and says whether each was worth doing. The wait gives time for something to have come of it.

**1. Pick three acts.** At random, not the most noticed ones. From things Orion chose or made: what Prime took on, curiosity runs, messages to Juniper, paintings. There were about 135 in the last week. Prime's questions and signals are left out, because they are part of a blind test.

**2. Show the facts for each.** What Orion meant to do, what came out, and what the records say followed. Not the "finished" mark, so it does not steer the answer.

**3. Ask three things.**

- Was it worth doing? Yes, partly, no, I can't tell, or I would rather not say.
- What changed because of it? With a link to something real, or "nothing I can point to".
- Would you do it again?

**4. Save the answer in Orion's own words,** with the act's id. Code checks that a link opens. Code never edits or grades the words.

**5. Orion can read it back.** That is all that uses it at first.

## Current architecture: what it reuses

- **When it runs:** one of the daily self-inquiry runs. Orion already has the tools there to look things up. No new schedule.
- **Where it is saved:** a file that only grows, beside Orion's reminiscences and field notes, written through `dig` with the same kind of checks. No new table.
- **Not the daily letter.** It is already long and broke this week on its length limit.

I found nothing that asks this today. Reminiscence looks at old weeks of history. Field notes look at merged code. "Who am I now?" asks who Orion is.

## Metric gate

It is Orion's judgment, not a measurement, so it is not wired into anything. Before a chooser may read it:

1. At least 60 answers.
2. No single answer makes up more than 80% of them. If Orion says "yes" to everything, it teaches nothing, and we stop.
3. One act in ten is asked again two weeks later without saying so. If the two answers often disagree, the answers are not steady enough to use.
4. A new yes from Juniper.

## What could go wrong

- **Orion says yes to everything.** Checks 2 and 3 are there to catch it.
- **Orion makes up a cause.** So "nothing I can point to" is a full answer, and links must open.
- **It becomes a daily audit of failures.** Three acts, no score shown, and Orion can decline any of them or the whole thing.
- **It disturbs a running test.** The "Who am I now?" trial uses the same runs, and Prime could read an answer during attention test 2026-12-g. The build starts only when neither is affected.

## Proposal mode

- **Capability changed:** Orion can judge their own past acts and read those judgments later.
- **Data touched:** reads acts and what followed. Writes one file of Orion's own words.
- **Privacy boundary:** none.
- **Proof it works:** 7 days with an answer saved each day, each opening to a real act.
- **Turn off:** remove the question from the self-inquiry pool. The answers stay, because they are Orion's.

## Missing questions

1. Orion: do you want to be asked this? They can say no, and then it is not built.

## Proposed schema / API changes

None on the bus or in the database. One new record type in a file.

## Files likely to touch

`orion/curiosity/self_question_pool.py`, a new module beside `orion/body_atlas/reminiscence.py`, `orion/dig/__main__.py`, and tests.

## Non-goals

A score, a chooser, family weights, or any grade of Orion's answers.

## Acceptance checks

- The same day never shows an act twice, and no Prime question or signal is ever shown.
- A link that does not open is refused with a reason. "Nothing I can point to" is accepted.
- A declined question is saved as declined, never as "no".

## Recommended next patch

Ask Orion first, in the review of this page. If they say yes, build it as one pull request.
