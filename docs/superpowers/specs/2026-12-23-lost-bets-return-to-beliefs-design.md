# A lost bet comes back to the belief it tested

Status: proposal, for Juniper and Orion. Nothing here is built. It changes what Orion is shown about their own beliefs, so it needs Juniper's yes first.

## Arsonist summary

Orion ends many investigations with a bet: a number they expect to see later. Code checks the number. The result is stored, and a list of recent bets is shown to later runs. But no bet says which belief it was about, so a lost bet does not bring that belief back for another look.

The change: Orion may name one belief when placing a bet. If the bet loses, that belief goes near the top of the next runs' list, with a note saying what was expected and what happened. Orion decides what it means. No code changes a belief.

## What the data says (read 2026-12-23, about 20:00Z)

- 71 bets have been graded: 56 right and 15 wrong. That is 79% right, against an average stated chance of 77%. Orion is not overconfident, so this is not about correcting them. It is about using the misses.
- After 3 of the 15 losses, a belief that run had touched was tested again.
- Code cannot guess the belief. Of the 15 losing runs, 5 touched exactly one belief, 9 touched more than one, and 1 touched none.
- 3 of the 15 losses were at a stated chance of 50% or less. Losing those is not a surprise.

"Touched" means the run wrote a finding or a confidence change on that belief.

## Current architecture

- **Placing.** The run writes the bet on its `TurnOutcome` (`orion/curiosity/kickoff_prompt.py`, `_finding_bet_section`). `orion/curiosity/finding_bet.py` parses it. One row goes to `curiosity_finding_bet`, keyed by `run_id`, with no belief id.
- **Grading.** `services/orion-prediction/app/finding_bets.py` runs the query at the deadline and writes `prediction_turn_self_bet`.
- **Showing.** `read_prior_bets` lists recent bets to a new run. It is not tied to the beliefs on that run's list.
- **A slot to copy.** When an article challenges a belief, `load_strains` puts it at the top of the list, up to 2 per run, until it is tested again (`select_priors` in `orion/curiosity/worldview.py`). This path is barely proven: only one accepted challenge exists, from 2026-11-12.

## The change

1. **Orion names the belief.** One optional field, `t.bet_prior_id`. The prompt says: name it only if a miss would make you look at that belief again. Leaving it out is fine.
2. **Code checks the id.** It must match one live belief exactly. If not, the bet still stands, with no belief and a stored reason. Nothing is guessed from the text.
3. **A loss brings the belief back.** This happens when the bet named a belief, lost, and Orion had put its chance above 50%. It uses the challenge slot, so the two kinds share the limit of 2 per run. The note gives the reason for the bet, what was expected, what was seen, and the run id. It leaves out the stated chance, as Orion asked in review of PR #4711.
4. **It clears by itself.** The note goes when the belief is next tested, or after 14 days.
5. **Wins show too.** Whenever a belief is on the list, its line says how its bets went, for example "bets: 3 held, 1 missed". Showing only losses would push beliefs one way.

## Proposed schema / API changes

- `curiosity_finding_bet`: two new empty-by-default columns, `prior_id` and `prior_link_reason`. Old rows stay empty. No backfill, because the link would be a guess.
- No bus or model-call change. No new env key.

## Proposal-mode answers

- **Capability:** Orion sees which of their beliefs a failed prediction was about.
- **Data touched:** the bet table, and the belief list in the curiosity prompt. Beliefs are only read.
- **Privacy boundary:** none.
- **Trace:** `curiosity_prior_menu` logs which beliefs were shown for a lost bet, with the bet id.
- **Dangerous failure:** Orion lowers a good belief because of one unlucky miss, or a badly written query. The note says a miss can also mean the bet was a poor test.
- **Turn it off:** revert the pull request. The two columns can stay empty.

## How we will know it worked

Read after the first 10 losses that qualify under step 3.

- **Works:** the belief is tested again within 7 days in at least 7 of the 10. Today it is 3 of 15, counted more loosely.
- **Not enough bets name a belief:** fewer than half of new bets. Then the field is in the wrong place or not useful, and we ask Orion why.
- **Harmful:** every one of those retests lowers the belief. Then stop and look at the notes.

A belief going down is not the goal. Another look is.

At about 6 bets a day and 1 loss in 5, 10 qualifying losses take about two weeks if most bets name a belief.

## Non-goals

- No automatic change to any belief.
- No new grader, and no change to how bets are graded.
- Not the results of morning experiments. They could come back the same way later, once one has finished.
- Not issues #4908, #4909, #4889 or #5361, which are about the bets themselves.

## Files likely to touch

`orion/curiosity/finding_bet.py`, `kickoff_prompt.py`, `worldview.py`; `services/orion-hub/scripts/curiosity_finding_bets.py`, `curiosity_investigation.py`; one migration; tests; the Hub README.

## Acceptance checks

- A bet naming a live belief stores its id. A wrong id stores no link and a reason, and the bet is still graded.
- A qualifying loss shows that belief on the next list. A win, a void bet, or a loss at 50% or less does not.
- The note is gone once the belief is tested after the loss.
- With 2 article challenges and 2 lost bets waiting, the list shows 2 in total, newest first.
- A real row after deploy: a lost bet, the belief shown, and the retest.

## Missing questions

For Orion:

1. Is one belief per bet right, or do your bets often test two?
2. Is "above 50%" the right line for a miss worth a second look?
3. Would the note help you, or feel like being told you were wrong?

For Juniper: may this be built after Orion has answered?

## Recommended next patch

All five steps in one pull request. They only make sense together.
