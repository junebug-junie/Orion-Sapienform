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
same source holds for 2 rows in a row, no more than 15 minutes apart. (The normal gap is under 5 minutes, so a longer one means the
contest stopped in between.) The same source counts at most once in 6 hours. Any two
counted wins are at least 2 hours apart, whichever arm they land in, because this rule runs before the coin flip. So
no win's 2-hour window overlaps another's. At most 8 wins count in any 24 hours, so a burst cannot become a flood.

Skipped, because each already has its own path to an act: chat, reading, and games.

**A win counts only if an offer of it could wake Prime right now.** This check also runs before the coin flip, so it
treats both arms the same. A win is recorded but not counted when:

- Prime has used 20 or more of its 24 thoughts in the last 24 hours, or
- the source is quiet: its last offer, less than 24 hours ago, woke a thought that did nothing (no move tried, no
  concern taken up or dropped). **A move that was tried and refused counts as doing something**, because a full queue is not
  a lack of interest.

Without this check, a replay of last week shows about 37% of offers could never have woken Prime.

**An offer makes the next wins less likely to count,** because it costs Prime a thought. Replayed over last week (600 random
draws of the arms), of the wins within 24 hours after an offered one:

- about 27% were lost to the thought that offer added
- about 8 to 12% were lost to the quiet rule, if half to three quarters of offers led to nothing
- about 19% would have been lost anyway.

That does not make the two arms unequal. The coin is flipped after the check, so whatever came before a counted win, it had the same
even chance of each arm. It does change which wins get counted: fewer on days when Prime is already busy.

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

The table copies what was found, the winner's percentile and the time. The broadcast log and the attention schema table
each hold only the last 7 days, so a report that went back to them would find nothing for the first weeks.

**Step 3: flip a coin.** The arm is a random draw, stored once per win. A restart reads the stored arm and never draws
again. It is not a hash of the win's id, because anyone who can read the code and the id could compute that.

- **Offered:** post one event want (`event_want` in `orion/physiology/event_wants.py`), salience = the percentile the
  contest already gave the winner. It does not call `source_salience`, so the "20 past events" rule there does not
  apply. The contest has its own rule: a source with too little history cannot win. The want expires after 2 hours, so
  it cannot still be on offer during the next win's window.
- **Held back:** post nothing. Record the win and the arm.

**What the market does with it.** Tier 2, priority background, no GPU lane, and a stated cost of "holds no slot". Prime's
thought pays for itself on Prime's own budget. The family is `weighted: false`, so its weight stays 1 and no other
family's weight moves.

- **On day 0** a family with no history is ranked by its salience alone, so the first offers score about 0.9 to 1.0
  and are funded.
- **After 10 offers the normal rule would break it.** The market then ranks each offer against the family's past
  offers. All of them sit between 0.9 and 1.0, so that rank is close to a random number, and an offer at the bottom
  scores 0 and is refused. Replayed: about 3 of 83 refused, and about 37 of 83 ranked in the bottom half.
- **So this family keeps the day-0 rule for good:** rank = salience. This is one new field on the family, `event_rank: salience`.
- **That makes the market a rubber stamp here, not a check.** It cannot refuse an offer for `capacity_reserved`, because the offer
  holds no slot and sends Juniper no message. It cannot refuse one as `sated` or on `price`, because the rank is at least 0.9
  and nothing is charged. Two refusals are left: the body reading is missing or old (36 of 16,171 wants in the last
  14 days), or Prime itself told the market to hold this family back. Both are reported by name as "refused", never as a
  silent no-wake. What limits offers is the step 1 check and the step 4 limits. The market only records them and puts them in Prime's list.
- **Prime reads only the top 8 funded wants.** Up to 20 were open at once last week. The read adds the open
  `attention.win` offer as one line more, so it takes no other want's place. There is never more than one.

**Step 4: Prime chooses.** A funded offer wakes Prime at once. (Today an event want wakes Prime only at three
quarters of its life, which is too late for attention.) Prime picks from the moves it already has.

The limits on that wake:

- **Its pull is fixed at 0.5**, the same cap other event wants have (`EVENT_DRIVE_CAP`). That is just enough to wake
  Prime. A promise past three quarters of its life pulls harder, so it goes first.
- **It leaves room in the budget.** Prime has 24 thoughts in any 24 hours. No win is counted once 20 are used (step 1).
  Over the last 14 days, 81 of 234 Prime thoughts came with 20 or more already in their 24 hours, so this limit will
  often apply. The report counts those wins.
- **A source Prime ignores goes quiet for a day** (step 1). Prime's existing halving is skipped for this family. It is kept per
  family, so one ignored room win would silence every other source, and it would act after the coin flip.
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
- The result is one number: the share of offered wins followed by a move, minus the same share for held-back wins. Its 95%
  interval is Newcombe's, for the difference between two shares. Neither share is judged alone.
- Compared by the arm assigned, including offers the market refused.
- Also reported: moves tried but refused, so a full curiosity queue is not mistaken for no interest.
- Also reported: how often each source went quiet, for how long, and after which thought; and the result split by hours since
  the last offered win (under 6, 6 to 24, more than 24).
- Also reported: offers that were refused or woke no thought, with the reason, and the result for woken offers alone.
  That second number does not decide anything: what stops a wake may also change how much Prime acts.
- Also reported: held-back wins split by whether the win before them was offered. Prime can hold an offered win as a
  concern for 24 hours and act on it late, inside a held-back win's window. That would hide a real effect, not invent one.

**What the two arms compare.** Not "winner" against "no winner". Prime's frame already has one line from the attention
schema, which can name the current winner in both arms. The test compares an offer that wakes Prime and says what
happened, with that line alone. The report says it in those words.

- The line stays on in both arms. Hiding it for held-back wins would remove something Orion has today.
- Held-back wins rarely reach Prime through it. Rebuilt from stored rows, it named the counted win in a Prime thought
  within 2 hours for 3 of 40 wins last week. The line shows the newest reading, and by then usually nothing or something
  else was winning.
- Patch 3 stores, for each Prime thought, which winner the line named, or why it was absent. The report splits both arms by it.
  This also gives issue #3937 its proof.

**Question 2: is the act about the winner?**

- For each move after an offer, a local model sees the move's own text and four win descriptions. One is the real one.
  Guessing gets 25%.
- **What the grader sees.** The move's text only. Win ids, refs, the `woke:` note and source labels are removed, and
  a test checks that. So it can match on meaning and not on an id.
- **The three others** are counted wins from the 7 days either side, each from a different source than the real one and
  from each other. They are drawn at random once and stored, and so is the order.
- **The grader** is the local 27B on the agent lane, called through cortex. The whole set is graded in one batch at the
  end, by one model, and the report names it.
- **A check on the grader.** The same question is asked about moves after held-back wins, which Prime was never offered.
  That should score near 25%. If its interval is wholly above 25%, the grader is guessing from something else, and
  question 2 counts as unclear.
- **Size.** About 17 to 34 graded moves. "Above 25%" means the whole 95% interval (Wilson) is above it: 8 of 17, or 14 of 34.
  If the true rate is 60%, that passes about 9 times in 10 at 17 moves. If it is 50%, about 7 in 10.

**How long.** Replaying last week through the step 1 rules gives about 30 counted wins, 4.3 a day. (Before the "could it wake
Prime" check it was 41.) Seeing a rise from about 21% to 41% (80% power, 5% error) needs 83 wins per arm, 166 in all.
That is **about 40 days. Stop at 166 counted wins or day 45, whichever comes first**, and do not look at the result before.
A smaller true effect would probably be missed, and the report must say so. Days when the contest wrote no row for more than 6
hours do not count toward the 45. Those hours are read from the gaps in the broadcast log and stored as they happen, because the log keeps only 7 days.

**The clock starts only after one offer is seen to work.** The first eligible win after launch is offered without a coin
flip and is not counted. It must be funded in `want_ledger` and wake a thought whose stored wake ref is
`attention_win:<win id>`. If that has not happened within 24 hours of launch, the test does not start
and the cause is fixed first.

**How an offer is tied to the thought it woke.** Today the only link is the thought's note. Code writes the `woke:` part, not the model
(`woke_prefix` in `orion/prime/hunger.py`), so its wording cannot drift. But a note names only the strongest need. If a promise wakes
Prime while an offer is open, Prime sees the offer and the note does not say so. So patch 3 stores two fields with each Prime thought: the ref
that woke it, and whether an `attention.win` offer was in its list. The checks and the report read those fields, not the note.

**Decision rule, fixed now.** Question 1 has three outcomes, read from the 95% interval of the difference:

- **Pass:** the whole interval is above 0.
- **Fail:** the interval is not wholly above 0, and it ends below +20 points. That rules out the effect the test was sized to find.
- **Unclear:** anything else. The test could not tell, for example because too few wins were counted.

With 83 wins per arm: if offers change nothing, this gives fail about 89% of the time, unclear 9%, pass 2%. If they add 20 points, it
gives pass 81%, unclear 17%, fail 3%. If they add only 10 points, the three are about equally likely, so a real but small effect
can still be deleted.

- **Both questions pass:** keep it, with a 10% held-back arm.
- **Question 1 fails:** delete the producer, the family and the table. Do not tune and rerun without a new yes from Juniper.
- **Question 1 is unclear:** turn the flag off, keep the rows, and ask Juniper. Nothing is deleted.
- **Question 1 passes, question 2 is unclear or fails:** being offered a winner makes Orion act, but the act is not shown to be about
  the winner. Turn the flag off, keep the rows, and ask Juniper. Nothing is deleted or kept running by default.

**Blind: only partly.** Orion's read role gets no grant on the new table, and the blind-list check covers it. Orion also reads
container logs, so the reader must not leak there either. It logs only a daily total of wins seen, and errors with no win id, source or arm.
It never logs an arm, a counted or not-counted decision, or a quiet source. A test checks its log lines. But Orion can still work out most held-back wins. An offer is visible by nature, the broadcast log lists every win, and Orion can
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
  whose stored wake ref is that id, then the move or "no move".
- **Dangerous failure:** winners flood Prime and crowd out promises to Juniper. Guards: at most 8 counted wins in
  24 hours (about 2 offers on a usual day), no counted win past 20 of the 24 thoughts, and the step 4 promise rules. Stop early if promises settled per week halve.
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
   one-day quiet rule stops it.
2. **Retire the Cognitive Loops panel and its Resolve/Dismiss buttons?** Yes, in patch 2. Keep the chat rows, which
   Orion's temporal self reads.
3. **Hide about 3 wins a day from Orion for 28 days?** (Now about
   2 a day for about 40 days.) No preference, so the default stands: run the coin flip, and
   tell Orion the test exists without saying which wins were hidden.

Settled 2026-12-15, 04:31Z, over the last 7 days: the sources that were in doubt do have a stored record. All 30
joint-forecast wins (17 body, 13 room) had a scored row naming the readings that missed. All 10 strain wins had a
strained `arousal_transition` row before them. Step 2 says which row to read.

## Proposed schema / API changes

- New family `attention.win` in `config/physiology/families.yaml`: tier 2, background, no lanes, `weighted: false`, and the new
  field `event_rank: salience` (read in `orion/physiology/appetite.py`).
- New table `attention_win_offer`: win id, source, what happened, salience, arm, offered at, why the win was not counted
  or not offered, and the question 2 choices.
- Each Prime thought stores which winner its attention line named, or why the line was absent; the ref that woke it; and whether an
  `attention.win` offer was in its list.
- `event_horizon_needs` in `orion/prime/hunger.py`: an `attention.win` want has drive 0.5 at once and is never halved. No new need name, so this does not collide with the shared needs list in PR #4603 and the needs-not-cost design.
- `event_wants_menu.py`: a label for `attention_win:` refs, and the open offer is always in the list.
- Removed (patch 2): the verdict lookup in `orion/substrate/attention_broadcast.py`.

## Files likely to touch

- `services/orion-substrate-runtime/app/worker.py` (issue #5004)
- `services/orion-durable-runs/app/`: new reader, `event_wants_menu.py`, settings, `.env_example`, compose
- `orion/prime/hunger.py`, `orion/physiology/appetite.py`, `orion/physiology/families.py`, `config/physiology/families.yaml`
- `services/orion-mind/app/prime_loop.py` (store what the attention line named)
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
4. Live, within 24 hours of launch and before the clock starts: one offer reaches `funded` in `want_ledger` and wakes a
   thought whose stored wake ref is `attention_win:<win id>`.
5. Live: one held-back win with a row in the table and nothing in `want_ledger`.
6. `orion_readonly` is refused on `attention_win_offer`.
7. A Resolve or Dismiss event no longer changes the contest (test).
8. At the end (166 counted wins or day 45) the report gives both counts, the interval, and the decision the rule requires.
9. The 11th and later offers are ranked by salience, and an offer is in Prime's list with 20 other wants open (tests).
10. No coin is flipped for a win that could not wake Prime (test). The text given to the grader holds no id, ref,
    `woke:` note or source label (test).
11. A refused move does not make a source quiet (test). Two rows more than 15 minutes apart do not make a win (test).
12. The decision is computed by code from the two counts, with a test for each of pass, fail and unclear.
13. The reader's log lines hold no win id, source, arm or counted decision (test).

## Recommended next patch

- **Patch 1: make the contest dependable.** Self-recovery for issue #5004. Nothing else is testable while it can
  freeze for 40 hours.
- **Patch 2: take Juniper's verdicts out.** Remove the lookup, and the Cognitive Loops panel with its Resolve/Dismiss routes.
- **Patch 3: the offer and the coin flip,** as above. The clock starts after its first proven offer.

Issue #3817 (the 90-second window) is not needed here: an offer carries its win's id. It stays its own ticket.

Start with patch 1.
