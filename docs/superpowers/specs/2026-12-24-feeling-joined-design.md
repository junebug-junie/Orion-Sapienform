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

Half of the runs are held back, by a hash of the trigger that every version already stores. A held-back run gets the prompt it gets today, apart from words that an earlier claim was already told.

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

Neither attention switch acts on an old graph copy, which stores no contest row, or after a tick that left none. So at most one tick acts without a row.

The log that holds the contests is kept for 168 hours, and a week held 9 such spells, so a week can never reach the 10 needed. Whoever turns the attention switch on also sets `ORION_ATTENTION_BROADCAST_LOG_RETENTION_HOURS=1080` (45 days, about 135 MB at today's 21 MB a week) until the verdict is in.

An honest limit: "another winner" shows that it does something, not that it helps.

## What goes through cortex

Nothing. This makes no model call. The calls that Understanding makes stay as they are. The one for the picture gets one more line of evidence when the switch is on.

## Not built

- A second sensor.
- Any reader in Prime's prompt, in chat, or in Orion's voice.
- Words for what the shift is like. If Orion has some, they are theirs to write.
