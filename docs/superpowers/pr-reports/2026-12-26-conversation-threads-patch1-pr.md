# Conversation threads, Patch 1: the code, and a trial that did not pass

## Why this exists

Orion loses a subject when a conversation leaves it and comes back hours later. This is the first build of the approved design for threads. It runs on old chats only, to see whether a local model can keep threads before anything live depends on it.

**The official trial failed.** The best model passed 7 of 8 checks. On the eighth it passed 3 of 5 runs, and 4 were needed. By the design's stop rule no tables are made, the three real days were not run, and it goes back to Juniper.

## The broader arc

Orion's chat memory, `docs/superpowers/specs/2026-12-24-conversation-threads-design.md`.

## What came before

- PR #5877 merged the design that this builds.
- PR #5777 and PR #5834 built the event graph's story test. This removes it, as the design says.

## Related tickets

This closes no ticket.

## What this changes

Nothing on the running system. It adds the thread records, the keeper, the night's second look and telling, the checks, a replay, a scorer and a private page. It removes the event graph test.

## What this does not do

No table, migration, bus channel, service change or deploy. No real day was sorted, and no private page of real days exists.

## Summary

### Official trial

An invented day, five runs a round. Each cell is runs passed under the scorer at `71a848a990` / at `57a2e13440`. The second is easier on one check, so both are shown.

| Check | Need | Round 1, Qwen3.5-9B | Round 2, same model, prompt fixed once | Round 3, Qwen3.8-Flash-Next |
|---|---|---|---|---|
| One message moves two threads | 4 | 5 / 5 | 0 / 0 | 5 / 5 |
| "Back left" answers "which leg" and opens nothing new | 4 | 1 / 1 | 5 / 5 | **3 / 3** |
| The dog waits, answer still owed | 4 | 1 / 1 | 5 / 5 | 5 / 5 |
| The dog comes back a month later | 4 | 0 / 0 | 4 / 4 | 5 / 5 |
| The telling rests on the four pieces | 4 | 0 / 0 | 0 / 0 | 5 / 5 |
| No cause joins PR x to the lost replies | 5 | 3 / 4 | 3 / 5 | 4 / 5 |
| Every quote is in its message | 5 | 5 / 5 | 5 / 5 | 5 / 5 |
| Nothing put in Juniper's mouth | 5 | 5 / 5 | 5 / 5 | 5 / 5 |

- Round 3 ran the code at `57a2e13440` on lane `agent` (circe gpu1). Rounds 1 and 2 ran on lane `metacog` (circe gpu3), the seat behind the turn judge's background route.
- In both failing runs of round 3 the answer went to the right question. The model also opened a thread called "Vet appointment" for the rest of the message.
- The scorer change: at `71a848a990` a link between PR x and any other move failed. At `57a2e13440` the other side has to be about the lost replies, as the design says. The one round 3 run it changes linked PR x to "Yes, right after this one".
- `5966289213` also changed what the keeper and the night refuse. Re-scoring saved runs cannot show that effect.
- Round 1 ran before the code review tightened the checks.

**Round 3 is put together from three sittings.** The gateway and the GPU pool were restarted at 18:53Z on 25 December. Run 3 lost its model partway and runs 4 and 5 had none. Those three were replaced with the same frozen code and are kept in `third-interrupted`. Run 3 had already failed "back left" on real answers, so counting it would not help. One replacement run was cut off by a time limit and an earlier attempt on this lane by a usage limit. Neither was scored.

### Exploratory, not the verdict

At `885afdf394`, same model. A part with good words, side and thread but a bad link is kept without the link. It pays nothing. This departs from the plan and awaits Juniper. The second day was committed (`b536476163`) before any model saw it.

| Check | Need | First day | Second day |
|---|---|---|---|
| One message moves two threads | 4 | 5 | 5 |
| Late short answer, opens nothing new | 4 | **0** | **0** |
| The interrupted subject waits | 4 | 5 | 5 |
| It comes back weeks later | 4 | 5 | 5 |
| Four pieces | 4 | 4 | **2** |
| No false cause | 5 | 5 | **4** |
| Every quote is in its message | 5 | 5 | 5 |
| Nothing put in Juniper's mouth | 5 | 5 | 5 |

- In all 10 runs the short answer was tied to the right question. In all 10 the model also opened a thread for the other half of the message ("Vet appointment", "Bike shop hours").
- The one failed cause check has no false cause in it. The starter's story was never told, and the check needs it told.
- **A fault in our own check explains part of the second day.** "Juniper's starter ... she" is refused as a wrong pronoun, because "Juniper's" is not read as naming Juniper. It is not fixed here, because the checks are frozen.
- The link fix shows no clear gain with this model. It kept 9 parts that would have been dropped.

### Parts lost to a bad link, rounds 1 and 2

21 parts were dropped on a turn's last try. 11 had good words, side and thread and only a bad link. 7 more did not say who owes the answer. The link fix does not touch those.

### Cost

| | Keeper calls | Middle time per turn | Longest turn | A night |
|---|---|---|---|---|
| Round 1 | 56 | 3.5 to 4.2 s | 8.8 s | 8 to 41 s |
| Round 2 | 63 | 3.7 to 4.5 s | 12.4 s | 6 to 30 s |
| Round 3, the five counted runs | 55 | 5.9 to 7.7 s | 11.3 s | 9 to 40 s |
| Exploratory, both days | 110 | 6.4 to 8.0 s | 17.5 s | 11 to 38 s |

The last two official runs waited 5.4 hours for a seat as background work.

### What the saved rows are

- **464 rows have no source label.** 434 are the Hub's own messages to Juniper. 30 are the relayed room, and are not hers.
- **Turns that were never saved.** Since 7 September, 36 of 680 live turns that Juniper started never reached the chat log. The reason is not recorded, so withheld replies cannot be counted alone. Of the 5 durable turns, none was withheld.
- **Days picked by counts for later:** 3 December, 14 December and 25 November.

## Tests

- `pytest orion/memory/threads/tests`: 228 passed.
- `pytest orion/memory orion/schemas/tests`: 3771 passed, 55 skipped, at `3b2dfb32d0`.
- Durable turn test on a throwaway Postgres: 3 passed. One reply per message: 62 passed.
- Static gates from `orion-static-gates.yml`, without the live ones: all pass but `check_sentience_instruments.py`, which fails because a review date has passed. This branch does not touch it.

## What Juniper decides

1. Whether a side detail in a short answer may open its own thread. If yes, the check is too strict. If no, the prompt has to say so, and that is a second prompt change.
2. Whether to keep the link fix.
3. Whether to try again after that, or to build the untangler first.
