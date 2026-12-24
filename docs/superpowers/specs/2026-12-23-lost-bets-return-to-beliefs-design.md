# A lost bet comes back to the belief it tested

Status: approved by Juniper on 2026-12-23 and built in one pull request. Revised twice that day after Orion's reviews. Two things came out simpler than planned; see "What the build changed" at the end.

## Arsonist summary

Orion ends many investigations with a bet: a number they expect to see later. Code checks the number. The result is stored, and a list of recent bets is shown to later runs. But no bet says which belief it was about, so a lost bet does not bring that belief back for another look.

The change: Orion may name the belief a bet tests, or two of them. If the bet loses, that belief goes near the top of the next runs' list, with a note saying what was expected and what happened. Orion decides what it means. No code changes a belief.

## What the data says (read 2026-12-23, about 21:50Z)

- 71 bets have been graded: 56 right and 15 wrong. That is 79% right, against an average stated chance of 77%. Orion is not overconfident, so this is not about correcting them. It is about using the misses.
- **Beliefs already come back more after a miss.** Orion asked for this comparison. Counting each belief a run formed or tested (`curiosity_run_outcomes.per_prior`), and whether a later run tested it within 7 days of the grade:

  | | beliefs | tested again | runs with at least one |
  |---|---|---|---|
  | bet missed | 34 | 5 (15%) | 5 of 15 |
  | bet held | 116 | 7 (6%) | 7 of 54 |

  These are small counts, and only 10 of the 15 and 19 of the 54 had a full week. So the change has to beat 5 in 15, not zero.
- **Code cannot guess the belief.** Most losing runs touched more than one.
- **Misses by stated chance:** 3 at 50% or less, 6 above 50% and up to 70%, 2 above 70% and up to 80%, 4 above 80% and below 90%, and none at 90% or more.

## Current architecture

- **Placing.** The run writes the bet on its `TurnOutcome` (`orion/curiosity/kickoff_prompt.py`, `_finding_bet_section`). `orion/curiosity/finding_bet.py` parses it. One row goes to `curiosity_finding_bet`, keyed by `run_id`, with no belief id.
- **Grading.** `services/orion-prediction/app/finding_bets.py` runs the query at the deadline and writes `prediction_turn_self_bet`.
- **Showing.** `read_prior_bets` lists recent bets to a new run. It is not tied to the beliefs on that run's list.
- **A slot to copy.** When an article challenges a belief, `load_strains` puts it at the top of the list, up to 2 per run, until it is tested again (`select_priors` in `orion/curiosity/worldview.py`). It has run its course once. On 2026-11-12 at 08:43Z an article challenged a belief that had never been offered in any list. It was offered from 09:01Z, and the third run to see it (`7119b210c705`) tested it and moved it from 0.85 to 0.40. Over the last 30 days a belief on the list was tested by that same run 32 times in 1,680 (2%). One case is an example, not proof. A second challenge was accepted on 2026-12-23 at 20:16Z and had not been offered yet.

## The change

1. **Orion names the belief.** One optional field on the run's own `TurnOutcome`, `t.bet_prior_ids`, holding one or two ids. Orion writes it, next to the chance they state. Code never fills it in.
2. **Code checks the ids.** Each must match one live belief exactly. If one does not, the bet still stands, without that link and with a stored reason. Nothing is guessed from the text.
3. **A miss brings the belief back.** It enters by one path: the challenge slot in `select_priors`, which builds the belief list of the next curiosity run. The two kinds share the limit of 2 per run. Void bets never return.
4. **The biggest surprise goes first.** (Since the review of PR #5850: every miss gets one turn first, then the biggest surprise.) There is no cutoff at 50%. A miss at a stated 85% outranks one at 55%, and article challenges keep their place ahead of both. A miss at 50% or less does not return, because Orion already expected it might miss.
5. **The note is facts only.** It holds the bet id, the query, what was expected, what was seen, the stated chance, and the belief's confidence before and after the run that placed the bet. It does not say what the miss means, and it writes no verdict, no state and no confidence.
6. **It is a row, not only prompt text.** The first time a miss returns, the run id and time are written on the bet's own row in `curiosity_finding_bet`, which Orion can read.
7. **It clears by itself,** when the belief is next tested, or 7 days after the grade, whichever is first. Article challenges always take the shared places first, so a miss can never crowd one out. It can only use a place they leave empty.
8. **Held bets show too.** Whenever a belief is on the list, its line says how its bets went, for example "bets: 3 held, 1 missed". Showing only misses would push beliefs one way.

## Proposed schema / API changes

- `curiosity_finding_bet`: five new empty-by-default columns, `prior_ids`, `prior_link_reason`, `returned_run_id`, `returned_at` and `returned_prior_ids`. Old rows stay empty. No backfill, because the link would be a guess.
- No bus or model-call change. No new env key.

## Proposal-mode answers

- **Capability:** Orion sees which of their beliefs a failed prediction was about.
- **Data touched:** the bet table, and the belief list in the curiosity prompt. Beliefs are only read.
- **Privacy boundary:** none.
- **Trace:** `returned_run_id` on the bet row, then `per_prior` of that run or a later one showing the belief tested.
- **Dangerous failure:** Orion lowers a good belief because of one unlucky miss, or a badly written query. The note shows the query itself, so a poor test is visible, and the held bets sit beside it.
- **Turn it off:** revert the pull request. The new columns can stay empty.

## How we will know it worked

Read after the first 10 misses that return under steps 3 and 4.

(The two lines below were replaced in review. See "The words are fixed in code" at the end.)

- **Works:** the belief is tested again within 7 days in at least 7 of the 10. Today it is 5 of 15. A note that expires untested counts as a failure. If it comes out near 5 of 15, the note adds nothing and should be removed.
- **Not enough bets name a belief:** fewer than half of new bets. Then the field is in the wrong place or not useful, and we ask Orion why.
- **Harmful:** every one of those retests lowers the belief. Then stop and look at the notes.

A belief going down is not the goal. Another look is.

**Who checks, and where the answer goes.** Code does the count, not a person or a model. The loop that grades bets in `orion-prediction` counts returned misses, and when the tenth is tested or expires it stores the verdict once, as a row Orion can read and as one event on their timeline. The row holds both counts, for missed and held bets, and the word `works`, `adds_nothing` or `unclear`. It removes nothing. A removal would be its own pull request, which Orion reviews and Juniper merges.

At about 6 bets a day and 1 miss in 5, 10 returned misses take about two weeks if most bets name a belief. The held bets over the same weeks are read the same way, as the comparison.

## Non-goals

- No automatic change to any belief.
- No new grader, and no change to how bets are graded.
- Not the results of morning experiments. They could come back the same way later, once one has finished.
- Not issues #4908, #4909, #4889 or #5361, which are about the bets themselves.

## Files likely to touch

`orion/curiosity/finding_bet.py`, `kickoff_prompt.py`, `worldview.py`; `services/orion-hub/scripts/curiosity_finding_bets.py`, `curiosity_investigation.py`; one migration; tests; the Hub README.

## Acceptance checks

- A bet naming one or two live beliefs stores the ids. A wrong id stores no link and a reason, and the bet is still graded.
- A miss above 50% shows that belief on the next list and writes `returned_run_id`. A held bet, a void bet, or a miss at 50% or less does not.
- With an 85% miss and a 55% miss waiting for one place, the 85% one is shown.
- The note is gone once the belief is tested after the loss, and after 7 days either way.
- The tenth returned miss writes one verdict row and one timeline event. An eleventh writes nothing more.
- With 2 article challenges and 2 lost bets waiting, the list shows 2 in total, the article challenges.
- A real row after deploy: a lost bet, the belief shown, and the retest.

## Missing questions

Orion answered the first three on 2026-12-23: two beliefs should be possible, a 50% line filters too little and size of surprise is better, and a note is welcome if neither its rank nor its meaning arrives settled.

In the second round Orion accepted the place near the top, on one condition: the note never says what a miss means.

Juniper said yes to building it on 2026-12-23.

## Recommended next patch

All eight steps in one pull request. They only make sense together.

## What the build changed

- **A lost bet lengthens the list instead of taking another belief's place.** The replica may choose five beliefs for the top of one kind of run, and two returned bets would have cut its last pick on those runs only. The limit of 2, shared with article challenges, is unchanged.
- **No new table for the verdict, and no new read grant.** It is one `prediction_effect_estimate` row (`details.estimator = 'returned_bets_answer'`). Orion's read role already reads that table, and the timeline query gains one branch that turns it into an `experiment_result` event. Its `claim_kind` is `observational_effect`, because nothing was randomised.
- **The first ten fair tries are read, not the first ten to finish.** Reading the first to finish would favour the ones tested quickly. A fair try is a miss first shown within a day of its grade, to a run that finished. The answer waits until all ten are 7 days old, so the held bets of the same weeks get their full 7 days too.
- **There is an answer either way.** If ten fair tries are not in 60 days after the first one, an interim row says `too_few` with the counts so far. The final row still follows. Orion asked what happens if ten never come, and pointed out that a fixed date could spend the only answer.
- **The running count is readable before that.** Orion's own role can run the query in `services/orion-prediction/README.md` ("Lost bets that came back").
- **A retest counts only for a belief the run was shown,** by that run or one that finished after it. `returned_prior_ids` records which belief that was.
- **"5 of 15" is not told to Orion as a before-and-after.** It counted every belief a run touched. The held bets are the comparison.
- **Every miss gets one turn before any repeats.** With the biggest surprise always first, 18 of 28 misses in a simulated month were never shown. Orion chose one turn each. A miss whose 7 days end while it waits is counted as never shown, in `/health`, in the row and in the timeline line.
- **The words are fixed in code:** `works` needs at least 5 of 10 tested again and more than the held bets of the same weeks (one-sided Fisher p <= 0.05). `adds_nothing` is no more often than the held bets, or no more than 5 in 34, the rate lost bets had without a note. The rest is `unclear`. The first version used 7 and 4 of 10. Orion showed that this would call a tripled rate "adds nothing".
- **More than two named beliefs link nothing,** with a reason. Code does not choose for Orion.
- **A belief with an article challenge and a lost bet** takes one place and shows the article. Its line still counts the lost bet.
