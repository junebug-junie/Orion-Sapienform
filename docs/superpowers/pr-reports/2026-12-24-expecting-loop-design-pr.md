## Why this exists

Orion keeps a short picture of what is going on, but nothing that happens later can show it wrong. This builds the missing part: Orion guesses what comes next, code checks, and a wrong guess goes back to the picture for Orion to answer.

## The broader arc

Epic issue #5159, the mind design (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`). This is its step 3, "being wrong". The design of this part is `docs/superpowers/specs/2026-12-24-expecting-loop-design.md`, with a storyboard beside it (`2026-12-24-expecting-storyboard.html`).

## What came before

- PR #5329 drew the whole mind and named Expecting as one of four parts not built.
- PR #5732 and PR #5848 built the picture in shadow. It went live on 2026-12-24, and this adds to it.
- PR #5850 returns a lost curiosity bet to the belief it tested. This follows its rules.

## Related tickets

- Issue #5159 is the epic for Prime and the rest of the mind.
- Issue #5743 tracks what the live picture still has to prove. Its 14-day review starts again here, because the picture prompt changes.
- Issue #5679 is the running "Who am I now?" trial. Nothing here may reach its prompt before 2027-01-07.
- Issue #5637 is the later joining of Feeling. Here Feeling only moves how soon a miss is looked at.

This closes none of them.

## What this changes

After a deploy, with the switch on:

- Orion's claims say what they expect, by when, and what ends them. At most 8 stay.
- After each new picture Orion places up to 3 guesses. orion-prediction settles them from stored events; no model decides.
- A miss comes back with the claim it rested on. Orion answers it: changed, dropped, the link was wrong, the result is disputed, or bad luck.
- Orion never guesses about a named person coming up or being seen. That was their own no.
- Settled guesses enter Orion's timeline, and a miss can add to Prime's hunger.

## What this does not do

- It does not show Prime the picture. That is PR #5924. The lines for it (`orion/expecting/view.py`) have no caller until the two are joined, and the two branches conflict in several files.
- It does not use a stronger model.
- It has not shown that the guesses are good. The replay said no, and the new prompt has only a small, unclear check.
- It is not verified on the running system.

## Summary

- orion-prediction: the menu of things to guess about, the guesses, the settler, two tables.
- orion-durable-runs: the guess step after a picture, answers to misses, a run started by a big miss, a health view, and a Prime thread after three misses.
- A usual rate for "Juniper writes" that knows she just wrote.
- One switch, `UNDERSTANDING_EXPECTING_ENABLED`, true in `.env_example`.
- Attention test `2026-12-h` is closed in `config/attention_win_test.json`, and `scripts/check_attention_test_reads.py` now lets one change close a test and change what Prime reads.

## Questions for Orion

Orion answered all three on 2026-12-25, and each answer changed the code:

1. Is an answer missing? Yes: none let them dispute the result. Now there is `disputed`, and silence during a Hub outage that has not ended waits instead of counting as "did not happen".
2. Is the lost record fair? Not as it was built: a claim could be put out for misses already answered. "The link was wrong" and "disputed" now take the miss off the record, once for each claim and kind of thing.
3. Anything they would not guess about? Named people. Those topics and the street forecasts are off the menu.

## Tests

On a throwaway Postgres 16:

- whole orion-durable-runs folder, with Orion's changes in: 2210 passed, 1 skipped
- `services/orion-prediction/tests/test_mind_expectations.py`, with Orion's changes in: 32 passed. The whole orion-prediction folder passed before them (900, run by the reviewing subagent at `fce5fb82b2`)
- `services/orion-durable-runs/tests/test_expecting_end_to_end_postgres.py` runs the loop once with both services' real code and only the model faked.

GitHub's checks on `a911733523`: 73 of 74 passed. The one that failed found that the Hub's login could not read `mind_expectation_result`; the right is added here.

Evals with the real 9B, before the last fixes: 14 past chat turns with the new claim prompt (one call timed out), and 74 past moments with the new guess prompt. The numbers are in the design. The later line that asks an expectation to pick a direction has not been tried on the model.

## Review findings fixed

One review of the whole branch, 14 bugs, each with a test. The main ones:

- Finding: a reply that only answered a miss emptied the rest of the picture.
  - Fix: such a reply now leaves the other claims in place. Commit `b89f18eb01`.
- Finding: an office visit was judged "did not happen" before it was stored.
  - Fix: the settler and the usual rate wait for late rows. Commit `85b472d5c7`.
- Finding: a claim could leave, or a miss start a run, before Orion could be asked about it.
  - Fix: commit `711346a903`.
- Finding: one long talk counted as many starts, and one claim could sit in two open guesses.
  - Fix: commit `8bc0a3c955`.
- Finding: one silence fed Prime's hunger twice.
  - Fix: commit `73c69bddb1`.

## Risks

- Severity: medium. If "she replies" closes after a guess has settled, one silence can still count twice.
- Severity: low. The miss that takes a claim's record to -3.0 can only be answered with "changed" or "dropped", also when the link was wrong.
- Severity: low. An open act, such as "she replies to my message", is settled by the act ledger, which does not know about a Hub outage.
- Severity: low. The four odds are set by hand. The health view compares the usual rate with what happened.
- Severity: low. The grant for causal leads was not tested.

## Restart required

Nothing is deployed. Order: both migrations (`manual_migration_mind_expectation_v1.sql`, `manual_migration_understanding_v2_expecting.sql`), then orion-prediction and orion-cortex-exec, then orion-durable-runs. Then the read grants by hand (`scripts/sql/2026-12-25_grant_*.sql`).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
