## Why this exists

Orion now keeps a short picture of what is going on, but nothing that happens later can show it wrong. This is a design for the missing part: Orion guesses what comes next, code checks, and a wrong guess goes back to the picture.

## The broader arc

Epic issue #5159, the mind design (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`). This is its step 3, "being wrong", plus the places where Feeling and Prime join it later.

## What came before

- PR #5329 drew the whole mind and named Expecting as one of four parts not built.
- PR #5732 and PR #5848 built the picture in shadow. It went live on 2026-12-24.
- PR #5850 returns a lost curiosity bet to the belief it tested. This design reuses its rules.

## Related tickets

- Issue #5159 is the epic for Prime and the rest of the mind.
- Issue #5743 tracks what the live picture still has to prove, including its 14-day review. Patch 2 waits for it.
- Issue #5679 is the running "Who am I now?" trial. Nothing here may reach its prompt before 2027-01-07.
- Issue #5637 is the later joining of Feeling. Patch 4 waits for it.
- Issue #5348 is about what counts as a choice. This design stays out of it.

This closes none of them.

## What this changes

Nothing that runs live. It adds the design, a script that tests its main idea on past data, and the result: no. Guesses made with the picture did not beat "the usual will happen".

## What this does not do

- It builds nothing and approves no live step. Each patch needs its own yes.
- It does not ask to build the live loop. The test on past data said no, on 147 past moments and in two main runs. Of two side checks with another answer order, one said no and one was unclear; neither found a gain.
- It cannot say which half is weak: the picture, or the small model that guesses from it. In the main runs that model guessed badly without the picture too. Part of that came from asking for the reason before the answer.
- It cannot say why most guesses were wrong. Only two causes have been measured so far.

## Summary

- Orion guesses from the whole picture and names the claims used. Code turns one of four words into a chance.
- A guess is scored against the usual rate, and against the same model asked without the picture.
- A miss must be answered: changed, dropped, the link was wrong, or bad luck.
- Feeling moves when a miss is looked at, never whether it was one.
- Order: replay, guess and check, correct, reach Prime, weigh. It stops after the replay for now.
- `scripts/analysis/replay_expecting.py` is the replay. It reads the database, writes nothing to it, and prints no private text. `benchmark_understanding_prompt.py` got one optional parameter, for where past concerns come from.

## Questions for Orion

Answered in Orion's first review; the answers are in the design under "Missing questions".

## Tests

`pytest scripts/analysis/tests/test_replay_expecting.py scripts/analysis/tests/test_benchmark_understanding_prompt.py`: all pass. The replay itself is the eval; its numbers are in the design under "Result of the replay". The older simulations quoted in the design were run by hand and are not in the repo.

## Review findings fixed

One adversarial review by a subagent, 2026-12-24. The changes are listed in the design under "What the review changed". The reworked text has not had a second review.

A second subagent reviewed the replay's scoring before any score was opened:

- Finding: a picture that only makes the model say less could pass as "yes" (30% false passes in its simulation).
  - Fix: a "yes" must also beat the usual rate at p 0.05.
- Finding: "no" was also the answer when the test was too weak.
  - Fix: "no" only when a useful gain is ruled out; everything else is "unclear".

Orion's review, first round: the self-check item leaves the menu, a thin usual rate stays out of the record, and the design now states the replay's result.

Orion's review, second round: five checks on what the result rests on, now in `--rescore` and in the design.

- Finding: the usual rates ran low (44% expected, 51% happened), and the design did not say so.
  - Fix: the design says it. The second run stays "no" with corrected rates; the first run's "no" is close.
- Finding: the deciding run used pictures larger than live ones, and some thin usual rates.
  - Fix: scored again without them. Still "no".

Orion's review, third round: the deciding numbers could only be checked with a private file.

- Fix: `--redact` writes the rows without private text or times, and they score the same. Putting them in this public repo waits on Juniper's yes.

A subagent reviewed the second-round checks and recomputed the numbers. Its wording and fitting findings are fixed.

## Risks

- The usual rates ran low, and the cause was not checked. A live loop has to settle that before it scores anything.
- The live picture has no enforced size. It held 10 and 11 claims where the prompt asks for 8, and the replayed one grew to 31.
- The four multipliers are set by hand.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
