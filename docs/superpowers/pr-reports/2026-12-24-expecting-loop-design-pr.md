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

Nothing that runs. It adds a design for Orion to review and Juniper to decide on.

## What this does not do

- It builds nothing and approves no live step. Each patch needs its own yes.
- It does not show that the picture can predict anything. A test on past data comes first, and Juniper said yes to running it on 2026-12-24.
- It cannot say why most guesses were wrong. Only two causes have been measured so far.

## Summary

- Orion guesses from the whole picture and names the claims used. Code turns one of four words into a chance.
- A guess is scored against the usual rate, and against the same model asked without the picture.
- A miss must be answered: changed, dropped, the link was wrong, or bad luck.
- Feeling moves when a miss is looked at, never whether it was one.
- Order: replay, guess and check, correct, reach Prime, weigh.

## Questions for Orion

They are in the design under "Missing questions", numbers 3 to 5.

## Tests

None. This is a document. The simulations quoted in it were run by hand and are not in the repo.

## Review findings fixed

One adversarial review by a subagent, 2026-12-24. The changes are listed in the design under "What the review changed". The reworked text has not had a second review.

## Risks

- The picture may know nothing about what comes next. The replay is there to find out before anything is built.
- The four multipliers are set by hand.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
