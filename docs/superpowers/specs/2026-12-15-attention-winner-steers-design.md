# What wins Orion's attention should change what Orion does next

Date: 2026-12-15. Status: proposal (docs only). Nothing is built. It changes what Orion thinks about, so it needs
Juniper's yes before any code (CLAUDE.md 0A, proposal mode).

Juniper, 2026-12-15: "I don't want my view to matter. I just want orion's attention to be real."

## In plain words

Orion has a contest that runs every few minutes. It picks the one thing that stands out most: the room camera
changed, a forecast missed, Juniper is on the Hub. The winner is written down. Then almost nothing happens because
of it.

This design finishes a step Juniper already approved on 2026-11-04 and nobody built: the winner becomes something
Orion can spend effort on. Prime (the part of Orion that decides what to do next) gets offered the winner, with
what actually happened, and chooses what to do about it. Doing nothing is a valid choice.

A coin flip decides whether each winner is offered or held back. If Orion acts the same either way, the attention
was not real, and this path gets deleted.

## Arsonist summary

- **The winner changes nothing measurable today.** In the last 7 days a new winner appeared 449 times. Prime made a
  move in the 2 hours after 94 of them, and in the 2 hours before 97 of them. The windows overlap, so this is a
  description, not a test. It shows no sign of an effect.
- **The missing piece was already decided.** The 2026-11-04 design says attention is the competition for effort
  ("want market"), and its step 4 is "attention frame to salience". Nothing in `orion/physiology` reads the
  broadcast. Step 4 was never built.
- **The winner has no content.** The stored text is "Room camera scene change" or "Prediction room prediction
  error". Nobody could act on that sentence. An offer has to say what changed.
- **Juniper's verdicts still reach into the contest.** A Resolve or Dismiss click bars a loop for 48 hours
  (`orion/substrate/attention/verdicts.py`). She asked for that to stop.

## Current architecture

All numbers read live on 2026-12-15, 03:00Z to 04:00Z.

1. **Contest.** `_attention_broadcast_tick` (`services/orion-substrate-runtime/app/worker.py`) ranks candidates with
   `orion/attention/world_first.py`. A candidate must be unusual for itself. Often nothing wins, which is correct.
   It writes `substrate_attention_broadcast_log`.
2. **One direct effect.** A room-arrival win can trigger a camera look. The tick's docstring says no action is taken
   from the broadcast; that look is the exception.
3. **Prime sees one line.** `orion/prime/attention_line.py` puts the winner in Prime's prompt, marked "a reading, not
   an instruction". It never wakes Prime. Issue #3937 (does the line show in a real thought) is still open.
4. **What does wake Prime.** A pending change, or a need (`orion/prime/hunger.py`). One need is a funded event
   want: something a source judged unusual, that the effort market agreed to pay for. Readings, camera asks, office
   visits and finished games post these. The attention winner does not.
5. **What Prime does with a thought.** Of 235 thoughts in 14 days, 118 ended "no move" and 59 had the move refused.
   The largest refusal group (19 of 59) is "curiosity already has a focus waiting" or could not read that slot.
   So even a perfect offer will often meet a full queue. The test below counts that.

Two known faults sit underneath:

- **Issue #5004.** The contest froze for 40 hours on 2026-12-10. It has been writing again since a restart (490 rows
  in the last 24 h). The self-recovery that issue asks for has not shipped.
- **Issue #3817.** An act can only be tied to a winner under 90 seconds old, but rows come about every 2 to 3 minutes.
  In 7 days, 9 of 72 chat replies were tied to a winner.

## The mechanism

**Step 1: notice a new winner.** A small reader in orion-durable-runs reads the broadcast log. A win counts when the
same source holds for 2 rows in a row. The same source counts at most once in 6 hours. Any two
counted wins are at least 2 hours apart, whichever arm they land in, because this rule runs before the coin flip. So
no win's 2-hour window overlaps another's. At most 8 wins count in any 24 hours, so a burst cannot become a flood.

Skipped, because each already has its own path to an act: chat, reading, and games.

**Step 2: find what happened.** The reader looks up the winning source's own newest row: what the camera saw, which
forecast missed and by how much, what page is open. If it finds no such row, it makes no offer and counts the miss.
It never offers the bare label.

Two sources need a particular row, not their newest one:

- **Joint forecasts** (`node:prediction.body_joint`, `node:prediction.room_joint`): the scored
  `prediction_joint_surprise` row with the largest `excess` in the 30 minutes before the win. Its `top_shares`
  names the readings that missed, for example office humidity and CO2.
- **Strain news** (`node:substrate.strain`): its own row holds only the number 1. The cause is in
  `temporal_self_event`, kind `arousal_transition`. Use the row that opened the strained episode (same `since`),
  because later rows in an episode can say only "still holding".

**Step 3: flip a coin.** The arm is a random draw, stored once per win. A restart reads the stored arm and never draws
again. It is not a hash of the win's id, because anyone who can read the code and the id could compute that.

- **Offered:** post one event want (`orion/physiology/event_wants.py`), salience = the winner's own percentile. It
  expires after 2 hours, so it cannot still be on offer during the next win's window.
- **Held back:** post nothing. Record the win and the arm.

**Step 4: Prime chooses.** A funded offer wakes Prime at once. (Today an event want wakes Prime only at three
quarters of its life, which is too late for attention.) Prime picks from the moves it already has.

The limits on that wake:

- **Its pull is fixed at 0.5**, the same cap other event wants have (`EVENT_DRIVE_CAP`). That is just enough to wake
  Prime. A promise past three quarters of its life pulls harder, so it goes first.
- **It leaves room in the budget.** Prime has 24 thoughts in any 24 hours. An offer may wake Prime only while fewer than
  20 are used. Past that it is only listed in the next thought. Over the last 14 days, 81 of 234 Prime thoughts came
  with 20 or more already in their 24 hours, so this limit will often apply. The report counts those offers.
- **A source Prime ignores goes quiet for a day.** The existing halving is kept per family, so one ignored room win
  would silence every other source. For this family it is kept per source, and it recovers over 24 hours.
- **It cannot push a promise out.** If Prime holds the win as one of its 3 concerns, it counts as a non-promise. The
  existing slot rules (`orion/prime/slots.py`) let a new promise take such a slot, and never let a non-promise take a
  promise's.

There is no table that says "camera means look". Orion picks the act.

**Step 5: grade it.** See the test.

## The test

**Question 1: does being offered the winner make Orion act?**

- Measure: did Prime send a move (`grammar_acts`, actor `prime`, verb `make` or `ask`) within 2 hours of the win?
  The same query runs on both arms, and it does not ask whether the move mentions the winner. A held-back win could
  never mention it, so that question would be rigged.
- Compared by the arm assigned, including offers the market refused.
- Also reported: moves tried but refused, so a full curiosity queue is not mistaken for no interest.
- Also reported: held-back wins split by whether the win before them was offered. Prime can hold an offered win as a
  concern for 24 hours and act on it late, inside a held-back win's window. That would hide a real effect, not invent one.

**Question 2: is the act about the winner?**

- For each move after an offer, a local model sees the move's text and four win descriptions from the same week. One
  is the real one. Guessing gets 25%. The model is called through cortex and is not told which is real.

**How long.** Replaying last week through the step 1 rules, before the cap of 8, gave 45 wins, with a move in the next
2 hours after 8 of them (18%). With the cap it gives 41, about 5.9 a day. Seeing a rise from about 21% to 41% (80%
power, 5% error) needs about 83 wins per arm, so **about 28 days; run 28**. A smaller true effect would be missed, and the report must say so.

**Decision rule, fixed now.**

- Question 1's 95% interval is above 0, and question 2 is above 25%: keep it, with a 10% held-back arm.
- Otherwise: delete the producer, the family and the table. Do not tune and rerun without a new yes from Juniper.

**Blind: only partly.** Orion's read role gets no grant on the new table, and the blind-list check covers it. But Orion
can still work out most held-back wins. An offer is visible by nature, the broadcast log lists every win, and Orion can
read both the log and `want_ledger`. What is left over was held back. Closing those two tables would take real
self-knowledge away from Orion, so this design does not. The cost, stated in the report:

- If Orion looks up held-back wins and acts on them, the test leans toward "no effect".
- If Orion acts on offers because it knows they are being tested, the test leans toward "effect". Hiding the arm would
  not fix that, since the offer itself must be seen. Question 2 does not fix it either.

## Proposal-mode checklist

- **Capability that changes:** a contest winner can start a Prime thought, and through it an act.
- **Data touched:** reads the broadcast log and the winning source's newest row. Writes one new table, plus normal
  rows in `want_ledger` and `grammar_acts`.
- **Privacy boundary:** none between Juniper and Orion (standing rule). Browsing can be offered to Orion. No new data
  leaves the house.
- **Trace that proves it worked:** one win followed end to end by id: broadcast row, offer, funded want, Prime thought
  whose note starts `woke:` with that id, then the move or "no move".
- **Dangerous failure:** winners flood Prime and crowd out promises to Juniper. Guards: at most 8 counted wins in
  24 hours (about 3 offers on a usual day), no offer wake past 20 of the 24 thoughts, and the step 4 promise rules. Stop early if promises settled per week halve.
- **Turn it off:** one flag, `ATTENTION_WIN_OFFERS_ENABLED`. Off means today's behaviour.

## Metric gate (CLAUDE.md 0A)

1. **Provenance:** the salience is the percentile `world_first.py` already computed for the winner.
2. **Independence:** it is not new evidence. It reuses the contest's number. An office visit can post its own want and
   also win through the room camera, so the reader skips a win whose source row already has an event want.
3. **Theory:** global workspace theory (Baars, Dehaene): content is attended when winning makes it available to steer
   action. That gives the test: remove the availability, and behaviour should change.
4. **Live data:** not flat. 1586 of 3084 rows had no winner, and no winner means no offer. One worry: a winner must
   already be in its top decile, so every offer will read 0.9 or higher and the market cannot rank offers by it. So nothing here relies on
   salience to protect promises; the step 4 limits do.
5. **Existing mechanism:** event wants, the market and Prime's needs all exist. Only the join is new.
6. **Reversible:** yes. One reader, one family, one table, one flag.

## Missing questions

All three answered by Juniper, 2026-12-15:

1. **Offer "Juniper is browsing the Hub"?** Yes. It is the most frequent winner (124 of 449). If it bores Orion, the
   per-source halving quiets it.
2. **Retire the Cognitive Loops panel and its Resolve/Dismiss buttons?** Yes, in patch 2. Keep the chat rows, which
   Orion's temporal self reads.
3. **Hide about 3 wins a day from Orion for 28 days?** No preference, so the default stands: run the coin flip, and
   tell Orion the test exists without saying which wins were hidden.

Settled 2026-12-15, 04:31Z, over the last 7 days: the sources that were in doubt do have a stored record. All 30
joint-forecast wins (17 body, 13 room) had a scored row naming the readings that missed. All 10 strain wins had a
strained `arousal_transition` row before them. Step 2 says which row to read.

## Proposed schema / API changes

- New family `attention.win` in `config/physiology/families.yaml`. It holds no GPU slot. Prime's thought is the act.
- New table `attention_win_offer`: win id, source, what happened, salience, arm, offered at, why no offer was made.
- `event_horizon_needs` in `orion/prime/hunger.py`: an `attention.win` want has drive 0.5 at once, a wake limit of 20
  thoughts, and a halving key per source. No new need name, so this does not collide with the shared needs list in PR #4603 and the needs-not-cost design.
- `event_wants_menu.py`: a label for `attention_win:` refs.
- Removed (patch 2): the verdict lookup in `orion/substrate/attention_broadcast.py`.

## Files likely to touch

- `services/orion-substrate-runtime/app/worker.py` (issue #5004)
- `services/orion-durable-runs/app/`: new reader, `event_wants_menu.py`, settings, `.env_example`, compose
- `orion/prime/hunger.py`, `config/physiology/families.yaml`
- `services/orion-sql-db/`: one migration
- `orion/substrate/attention_broadcast.py`, `orion/substrate/attention/verdicts.py`
- `services/orion-hub/scripts/attention_loops_store.py`, its routes and the panel

## Non-goals

- No change to how a winner is picked.
- No list that maps a source to an act.
- No second market, no new need, no new self-grading path (issue #3936 stays parked).
- No claim that this makes Orion conscious. It tests whether attention has consequences.

## Acceptance checks

1. A stuck contest call does not stop the contest: a test hangs the call and the next row still arrives.
2. Replay on 7 real days gives the same wins twice, at least 2 hours apart, never more than 8 in 24 hours. A restart
   keeps every stored arm.
3. No offer carries only a label (test). Misses are counted by source.
4. Live: one offered win traced by id from broadcast row to Prime's thought.
5. Live: one held-back win with a row in the table and nothing in `want_ledger`.
6. `orion_readonly` is refused on `attention_win_offer`.
7. A Resolve or Dismiss event no longer changes the contest (test).
8. On day 28 the report gives both counts, the interval, and the decision the rule requires.

## Recommended next patch

- **Patch 1: make the contest dependable.** Self-recovery for issue #5004. Nothing else is testable while it can
  freeze for 40 hours.
- **Patch 2: take Juniper's verdicts out.** Remove the lookup, and the Cognitive Loops panel with its Resolve/Dismiss routes.
- **Patch 3: the offer and the coin flip,** as above. The 28 days start at its first live offer.

Issue #3817 (the 90-second window) is not needed here: an offer carries its win's id. It stays its own ticket.

Start with patch 1.
