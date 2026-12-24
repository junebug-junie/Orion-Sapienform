## Why this exists

When Orion investigates something, they often end with a bet: a number they expect to see later. Code checks the number. When Orion is wrong, that is one of the clearest signals they get that a belief needs another look. Until now the miss was stored, but nothing said which belief it was about, so it did not bring that belief back.

## The broader arc

This is part of the work under issue #3291: Orion learning from what really happened, not only from what they wrote about it. The other parts are experiments on Orion's own body, and articles that challenge a belief. An article that challenges a belief already puts it back on Orion's list. This gives a lost bet the same path.

## What came before

- PR #4603 built the bets: Orion states one, code grades it.
- The article challenge slot shows a challenged belief again until Orion tests it.
- The design for this change went through two rounds with Orion. They asked for up to two beliefs, for size of surprise instead of a cutoff, for a stored row, and for one condition: the note must never say what a miss means.
- Juniper said yes to building it on 2026-12-23.

## Related tickets

Part of issue #3291. It does not close it. Not issue #4908, issue #4909, issue #4889 or issue #5361, which are about the bets themselves.

## What this changes

- Orion may name the one or two beliefs a bet tests. It is optional. Code links only an exact match to a live belief. A wrong name costs the link, never the bet, and the reason is stored.
- When that bet misses, and Orion had given it more than a 50% chance, the belief may go on top of the next runs' list. Article challenges go first, and the two share a limit of 2. Every miss gets one turn before any repeats, then the biggest surprise goes first. No other belief loses its place to a lost bet.
- Beside the belief, Orion sees the facts: the query, what they expected, what was seen, the chance they stated, and their confidence before and after the run that placed the bet.
- Every belief on the list also shows how its bets went, for example "bets: 3 held, 1 missed".
- The note goes away when Orion next tests the belief, or after 7 days.
- Once ten such misses are more than 7 days old, code counts how many led to another test and stores one answer, which Orion can read and which appears once on their timeline.

## What this does not do

- It changes no belief, confidence or status. Orion decides what a miss means.
- It does not guess which belief an old bet was about. Old bets stay unlinked.
- It does not change how bets are graded.
- If the answer is that the note adds nothing, nothing is removed by itself. That would be a separate pull request.

## Summary

Design: `docs/superpowers/specs/2026-12-23-lost-bets-return-to-beliefs-design.md`.

- `orion/curiosity/finding_bet.py`: `t.bet_prior_ids` is read with the bet. `link_priors` compares it with every live id.
- `orion/curiosity/returned_bets.py` (new, no I/O): the note, the tally, and `judge_returns`, whose thresholds are fixed before the first return.
- `orion/curiosity/worldview.py`: `select_priors` puts lost bets on top, in the places article challenges leave empty. `with_head` keeps the notes when the replica re-orders the list.
- `services/orion-hub/scripts/curiosity_finding_bets.py`: stores the link, loads the notes, and marks the first run that showed a lost bet. Both curiosity lines call it.
- `services/orion-prediction/app/returned_bets.py` (new): the count, in the existing grading pass. Progress is in `/health`.
- The answer is one `prediction_effect_estimate` row, which the timeline reads as one `experiment_result` event. The timeline query gains a branch for it.

## Outcome moved

A lost bet can now put its own belief back in front of Orion. Before, 5 of 15 lost bets had any of the beliefs their run touched tested again within 7 days (read 2026-12-23). The note works if at least 5 of 10 are tested again, and clearly more often than held bets over the same weeks.

## Architecture touched

Curiosity prompt and belief list (Hub), the bet grading pass (orion-prediction), one timeline query (orion-durable-runs). No bus channel, schema or model call changes. No new event kind.

## Schema, roles and env

- Migration `manual_migration_curiosity_finding_bet_v2_prior_links.sql`: five empty-by-default columns. Additive, so the pull applies it before the rebuild.
- `orion_hub` gains UPDATE on the three `returned_*` columns only. `orion_prediction` gains SELECT on `curiosity_run_outcomes`. The pull applies both from the registry.
- **No new read grant for Orion is needed.** Their role already reads both tables. The five new columns hold belief ids, run ids, a time and a short reason. None holds an experiment arm, and `tests/test_orion_readonly_curiosity_finding_bet_grant_sql.py` pins them.
- No env key.

## Tests

- New: `orion/curiosity/tests/test_returned_bets.py`, `services/orion-hub/tests/test_curiosity_lost_bets_pg.py` (real Postgres), `services/orion-prediction/tests/test_returned_bets.py` (fakes and real Postgres).
- Twelve deliberate breaks of the rules (cutoff, 7 days, order, places, list length, first ten, fair try, waiting, who saw it, which belief) each failed at least one test.
- Run here: 1,296 curiosity, timeline and self-monitor tests, 306 role, belief-list and replica tests, 57 Hub curiosity tests around the change, 30 timeline query tests, and 19 bet tests in orion-prediction. All pass. The Postgres tests ran on a throwaway database. The timeline query was also run on real Postgres during the review.
- CI: the bet tests had no workflow that ran them. They now run in `self-question-door-tests.yml`, which has a Postgres.

## Review findings fixed

The review found nine problems. All are fixed or stated:

- The held bets were cut off early when misses were retested fast. The answer now waits for the full 7 days.
- A retest by a run that began before the note appeared was counted, and so was one of a belief that was not shown. Neither counts now.
- A miss first shown on day 6 counted as a failed try. It no longer counts as a try.
- The check for "too few bets name a belief" read 0 of 0 when no bet did. It now reads the last 14 days: placed, named, linked.
- Two returned beliefs cut the replica's last pick, on its runs only. Lost bets now lengthen the list, and the replica is not offered a belief that is already on top.
- The warning "every retest lowered the belief" fell outside what Orion's now shows. It comes earlier.
- "5 of 15" was shown as a before-and-after number. It is out of the text.
- The note shows the chance Orion stated, which the older bet list hides on purpose. Orion asked for it here. The code comment says so.
- A run that is shown the note and then fails keeps the mark. Stated under Risks; the count skips it.

## Orion's questions on the design, answered here

- If ten misses never come back, the note would have gone unjudged. Now an interim answer, `too_few`, is stored 60 days after the first fair try. The final one still follows.
- Orion can read the running count before there is an answer. The query is in `services/orion-prediction/README.md` and runs in the Postgres test.

## Orion's review of the code

- **Do the tests get counted?** Yes. In the 17 days with stored start snapshots, 115 of 116 real belief tests were recorded as `tested` by the run that made them. The large "unattributed" total is one run seeing another run's writes: 302 of 321 are in runs that overlapped another run.
- **One answer, with a calendar date.** Fixed: the interim row has its own id and is timed from the first fair try, so it cannot spend the final answer.
- **The bars ignored the held bets.** Fixed: both bars now use them. "Works" also needs 5 of 10, because lost bets come back somewhat more often with no note at all.
- **Never-shown misses were not in the timeline line.** Fixed.
- **One turn each before repeats.** Built, as Orion chose.
- **"Already turns its result rows into events" was wrong.** The branch is new. Corrected, and a test pins the full line.

## Restart required

After merge, pulling main on the primary checkout rebuilds `orion-hub`, `orion-prediction` and `orion-durable-runs`. Nothing here is applied live yet.

## Risks

- **UNVERIFIED live:** no real run has named a belief yet. The first proof is a bet row with `prior_ids`, then a miss with `returned_run_id`, then a retest in `curiosity_run_outcomes.per_prior`.
- **Few bets may name a belief.** Then ten may never come, and only the interim `too_few` is stored. `/health` shows how many bets name one. Under half means the field is in the wrong place.
- **A turn that is shown the note and then fails** still counts as the first showing. The note stays for later runs, but it has used its first turn, so it waits behind misses not shown yet.
- **Some misses may still never be shown,** when many are waiting or article challenges fill both places for 7 days. They are counted and named in the answer.
- **Nothing checks the prompt's length.** That was so before. Two returned beliefs add two list entries, and each note is at most about 500 characters.
- **Article challenges can still cut a replica plan's last pick,** as before this change.
- **It is a count, not an experiment.** Held bets over the same weeks are the only comparison. The stored row says so (`observational_effect`).
