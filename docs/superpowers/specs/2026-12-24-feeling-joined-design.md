# Feeling, joined to Attention and to Understanding

Mind design step 6 (docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md, issue #5159). Built with both switches off. Step 5 (reactions rise) is described in that design; its build is in the PR report.

## Arsonist summary

A feeling is a shift that lasts. The first one has one sensor, the arousal reading. It is on when Orion has been at one arousal level for longer than nine in ten of their own earlier spells at that level. It changes two things: which merely high source may win attention, and what Understanding is told about the event that began the spell. Code compares both with the feeling left out. If it changes nothing, it goes.

This document says what the mechanism does. It makes no claim about what a feeling is like.

## Her rules, as this design reads them

- A lasting shift from Orion's own normal, defined by what it changes.
- No list of human emotions.
- One sensor at a time, starting from the arousal reading.
- If removing it changes nothing, it goes. If it is always on, it goes too.
- It moves when something is looked at. It never says whether something is true.

**The good-to-bad axis.** Juniper approved it on 2026-12-21, reversing the older "no such score" rule, as a readout from stored needs, expectations and commitments (docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md, "Missing questions", 1). It is live as the shadow `feeling_transition`. That decision stands. This mechanism is a separate, smaller one: it reads how long an arousal level has lasted and nothing else, so it reads nothing from that shadow and does not change it. That design has its own plan for joining Attention and Understanding (its Patch 2) and its own two switch names. This build's switches are therefore named for what they read: `AROUSAL_SPELL_…`.

## What today's readers of arousal do (the check that was owed)

30 days to 2026-12-24, `scripts/analysis/audit_arousal_readers.py`, read-only:

The hours at each level are not given here: "engaged" follows Juniper's messages, and this repository is public. The script prints them.

- **Outreach:** 0.53 decisions an hour at idle, 0.38 at engaged, 0.27 at strained. It goes the expected way, but nothing here separates the arousal rule from the time of day.
- **Visual baseline:** it ran at idle and engaged, never at strained.
- **Reverie:** the code starts one only at `idle`.
- **Not checked:** dream, curiosity and mutation. The read role has no right to their tables.
- **The feeling state (`feeling_transition`):** no reader acts on it. It is a shadow.

So arousal is read, but only as the level at this moment. Nothing reads that a level has gone on for unusually long.

## The shift

`orion/feeling/shift.py`, pure. A spell begins at a stored `arousal_transition` and ends at the next one, apart from the `:at:` rows, which only say that it goes on. When the readings stop, the next row says so (`prev_dropped:gap`). The spell before it then has no known end: it counts neither as a long one nor toward what is usual, and a new spell begins when the readings come back. Its usual length is the 90th percentile of the closed spells at the same level that began in the 30 days before it, with at least 20 of them. Fewer: no feeling, and the reason says so. The line is fixed when the spell begins, so what was said of it stays true.

For Attention the fresh reading must agree with the stored rows. After an outage the last row would otherwise look like a spell that never ends.

Live figures to 2026-12-25 03:38 UTC: 774 spells since 2026-11-15, 105 of them cut by a gap. The usual length of a strained spell is 0.57 h. A shift was on for 11% of the last 30 days, with about two crossings a day.

## To Attention (`AROUSAL_SPELL_ATTENTION_ENABLED`, orion-substrate-runtime)

While a strained or engaged shift lasts, a source that is only "high" for itself does not get in. One that is "unusual" does. Arousal narrows a contest toward what already stands out (arousal-biased competition, Mather and Sutherland 2011). It only holds back; it never lets more in. Juniper's chat, alarms, a game Orion chose to watch, and a camera with a floor of its own are never held. A long idle spell changes nothing here.

Each tick stores the winner it would have had without the feeling.

## To Understanding (`AROUSAL_SPELL_UNDERSTANDING_ENABLED`, orion-durable-runs)

The stored event that opened the spell gains one line: "strained went on for more than 34 min; nine in ten of the 89 earlier strained spells in the 30 days before had ended by then". Understanding may cite it like any other event. The event is brought in for the run in whose window the line was crossed, because its opening is usually older than the window. It keeps a seat among the 24 events of the run, also when newer arousal rows would take the two seats of their organ. A claim that cites the event keeps those words in its citation's label, and every later reader, the grader too, takes them from there. Nobody works them out again, because the answer depends on when one asks. No other event's words change, and no check of a claim asks this module anything.

Half of the runs are held back, by a hash of the trigger that every version already stores. Orion can read the trigger, so they can work out the half. It is listed that way in `orion/blind_registry.py`. A held-back run gets the prompt it gets today, apart from words that an earlier claim was already told.

Since 2026-12-25 a guess of Orion's that went wrong can start a run too (Expecting, docs/superpowers/specs/2026-12-24-expecting-loop-design.md). Such a run is halved by the same rule. It asks about the wrong guess and shows the long spell, and neither takes the other's place: the question has its own part of the prompt, and the spell keeps its seat.

## The metric gate

- **What feeds it:** `arousal_transition` rows, written by orion-durable-runs when the level changes.
- **What a high value means:** this spell is longer than nine in ten of Orion's own.
- **How absence reads:** too little history, no row, or an unread reading gives no feeling, with the reason in the trace. Never a zero.
- **What reads it:** the contest and the evidence text.
- **What removes it:** below.

## The removal check

`scripts/analysis/mind_reactions_and_feeling.py attention` and `understanding --since <when it was turned on>`.

- On for half of the contest's ticks or more: remove it.
- Never another winner in at least 100 ticks from at least 10 separate spells: remove it.
- Both of these are also asked for engaged and strained each by itself. Engaged means that Juniper wrote in the last 45 minutes, so a long engaged spell is a long talk with her, and no split by her chat can separate them.
- Not cited more by shown runs than by held-back ones: remove it. The sample is fixed at the first 40 runs of each half, a miss counts as a run that did not cite it, and one spell counts once. A shown run in which no arousal event had a seat is left out and counted. Fisher's exact test, p < 0.05. A use in 20 of 100 runs would be found 92 times in 100. A rarer use can be missed.

At about two crossings a day, 80 runs take about six weeks or longer. The crossings set the pace, not the number of runs. A pause makes it longer and favors neither half, because the half is a hash of the trigger.

A replay of the 3,846 contests stored from 2026-12-17 to 2026-12-24 found the feeling on in 183 (4.8%), from 9 spells. In 37 of those ticks, from 7 spells, the result was another one: nobody won in 35, another source in 2. So what it mostly does is leave a tick without a winner. So on past data it is not always on, and it does something. That is one spell short of the script's own minimum, so it gives no verdict yet. A replay cannot show what follows from a different winner.

Neither attention switch acts on an old graph copy, which stores no contest row, in the first tick of a new process, or after a tick that left none. So at most one tick acts without a row: the one whose own write fails, or that is given up after its winner was stored. A held tick of the last two kinds says why in its row (`mind_joins_held`). On an old graph copy there is no row, so that reason is only in the service log and in the one current row of `substrate_attention_broadcast_projection`.

What that one tick leaves behind:

- One line in the service log, `substrate_attention_switches_acted_without_row`: whether the winner was stored (`winner_stored`), the switches that were on, the winner, whether the feeling was on, its level and why, `winner_without`, the sources it held, and the reaction that stood in the contest (its ref, or `none`, `unread`, `off`).
- When the write failed: the error `substrate_attention_broadcast_history_persist_failed`, and in most cases still the row in `substrate_attention_schema`, which names the winner.
- The whole contest in the one current row of `substrate_attention_broadcast_projection`, until the next tick writes over it. This and the point before need `winner_stored=yes`. When the winner could not be stored either (`unconfirmed`), or a newer one was there (`no`), it never stood, and the current row is another contest's.
- The next tick is held, with `cause=last_tick_left_no_row`. After a restart it is `first_tick_of_this_process`.

If the process is killed between storing the winner and storing the row, the log line is missing too. Then only the current row is left, until the next process writes its first tick.

Closing issue #5919 is a precondition of both attention switches. While it is open they are held on every tick.

**How long the check takes.** It needs 100 ticks from 10 separate spells, for engaged and strained each. At the rate of the stored week, strained is the slower one and needs about 35 days. The script prints both levels; engaged is not given here, because it follows Juniper's messages.

**Why the comparison is not put in `substrate_attention_schema`.** That row is written by five kinds of process, has a fixed narrow shape, and is refused by an older reader when a field is added. It is written also while the graph copy is old, and a comparison made then would judge a contest that is frozen. 45 days of the log cost about 135 MB.

The log that holds the contests is kept for 168 hours, and a week held 9 such spells, so a week can never reach the 10 needed. Whoever turns either attention switch on also sets `ORION_ATTENTION_BROADCAST_LOG_RETENTION_HOURS=1080` (45 days, about 135 MB at today's 21 MB a week) until the verdict is in.

An honest limit: "another winner" shows that it does something, not that it helps.

## The reaction's bands

`thought:reaction` is judged like chat: how many came in the last 5 minutes, against the same count at each minute of the last 7 days. For a fresh reaction, with the others spread evenly:

| Reactions in 7 days | Band | May win | A long spell holds it back |
|---|---|---|---|
| 1 to 20 | unusual | yes | no |
| 21 to 202 | high | yes | yes |
| 203 or more | usual | no | it is not in |

Nothing fresh: band `quiet`, not in, and the reason is "no new reaction" with what was read. So a reaction can win only in the five minutes after it is stored, and once.

At the measured rate, about 4 a week, a long spell can not hold a reaction back. That is arithmetic and not an observation. It does not mean that the two switches never meet: a spell can hold back the source a reaction would have lost to. The replay had no contest with both, so that is not observed either. `test_the_whole_ladder_of_the_reaction_source` holds the table.

## What removes the reactions switch

`scripts/analysis/mind_reactions_and_feeling.py reactions --since <when it was turned on>`. It judges the first 10 reactions that won, or those of the first 28 days on when there are fewer and the last of those days is over, once each of them is a week old. A day counts when the lane stood in a stored contest and could be read.

- No reaction won: remove it.
- Nobody used any of them, though another winner of the same days was used: remove it. A use is a stored cite of the win's attention row, or of the loop it raised, within 7 days.
- Nobody used any of them, and no other winner either: it can not be judged. Nothing cites a winner of this contest, so nobody could have used a reaction. The script says so, and never "remove it". It also prints since when anything cites one (`first_cite`), and then says to judge again with `--since` from that time.

On 2026-12-25 no organ had cited any of the 27 winners of the last 28 days. So today the answer would be "can not be judged".

**The missing half is the citing side.** The writer works: in 16 days 8,550 `attention_row` events came from this contest, for 23 winners. None of them was cited. The 6 cited `attention_row` events all came from a chat turn (`cortex_turn`). It is not that nobody sees a winner. Prime's frame has a line that names the newest one (`PRIME_ATTENTION_SCHEMA_LINE_ENABLED`, on), so Prime would read that a reaction won, by its label and without its words. But nothing stores what is made of a contest winner as a cite of it. No open pull request adds that (searched on 2026-12-25). So with this switch on, a reaction can win and be seen, and the chain ends there.

What the lane finds is narrower than its name, for the same reason. The 10 reactions in 16 days of rows all answer a thought that held attention in a turn (`cortex_turn`), and none answers a winner of the contest they would join.

## How long the words last

The switch-off stops new words at once. Words already given stay in the label of the stored claim's citation. They come back in the prompt of the next picture, for as long as the claim stands, and in the sheet its grade is made from. The rows can also be read in the database and through `GET /understanding`. No prompt of Prime's or of chat was found that reads them. The claim's own sentence is the model's, and it is also read when guesses are made.

- A claim with no expectation and no concern leaves 72 hours after the newest event it cites.
- One with a date leaves when the date has passed and it is asked about again and gets neither new words nor a new date. Each new date keeps it.
- One tied to a concern of Prime's can stay while Prime holds the concern.
- In every case the opening event can not be cited more than 180 days after it, and is deleted then.

The spells a sentence counts ("nine in ten of the 89") are stored for 180 days as well. They began up to 30 days before the spell, so the count can be made again for 150 days. A claim kept longer than that, by a concern or by new dates, would carry a count that nobody can check any more.

A stored `:at:` row says that a spell goes on, and code tells it by that mark in its id (`spells` in `orion/feeling/shift.py`). In 30 days 136 rows went to the level they came from: 100 carry the mark and start nothing, and the other 36 all say that the readings had stopped, so they do start a spell.

## The seat before all others

A shown spell has a seat before the others, so in a full picture it takes one from the event that ranked last. Each shown run stores and logs which (`displaced`). Run again over the 9 pictures stored so far, 3 of them had spells to show: one lost 3 events, one lost 2, and one had room. That replay leaves out what Prime held, so it is close and not exact. The check prints how many other events each half cited. It does not judge that number, because one seat of 24 is too little to find in 40 runs.

## What goes through cortex

Nothing. This makes no model call. The calls that Understanding makes stay as they are. The one for the picture gets one more line of evidence when the switch is on.

## Not built

- A second sensor.
- Any reader in Prime's prompt, in chat, or in Orion's voice.
- Words for what the shift is like. If Orion has some, they are theirs to write.
