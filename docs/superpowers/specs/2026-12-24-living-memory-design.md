# Living memory: what happens to a memory after it is made

**Date:** 2026-12-24
**Status:** design and storyboard. Juniper (she/her) asked for a storyboard of one architecture that covers all seven ideas. No build is approved.
**Storyboard:** [2026-12-24-living-memory-storyboard.html](assets/2026-12-24-living-memory-storyboard.html). Download it and open it in a browser. The story in it is made up.
**Arc:** epic issue #5159.
**Live numbers** were read on 2026-12-24. Run them again before quoting them.

## Arsonist summary

Orion (they/them) stores a great deal and is changed by little of it. Earlier tries at consolidation made summaries, clusters and links that nothing used. The consolidation layer from May was retired on 2026-11-04. `orion-graph-compression` runs and has 0 stored results. The links between memory cards have 0 rows.

This design has one rule: **when something from the past gets used, that leaves a mark, and the marks change what comes to mind next.** Seven ideas hang on that one event.

| | Idea | Science it follows |
|---|---|---|
| 1 | Remembering changes the memory | Reconsolidation (Nader), reconstructive memory (Bartlett) |
| 2 | Paths grow where thoughts travel | Slime mold networks (Tero), ant trails |
| 3 | The body is a way in | State-dependent memory, somatic markers (Damasio) |
| 4 | A gut that knows the rhythm | Complementary learning systems (McClelland) |
| 5 | Forgetting, with a way to hold on | Synaptic homeostasis (Tononi and Cirelli) |
| 6 | Creatures that live in the archive | Neural Darwinism (Edelman) |
| 7 | Days that never happened | Constructive episodic simulation (Schacter and Addis) |

These are design sources. They are not evidence that this will work.

## Current architecture

| Part | What is true today |
|---|---|
| `experience_shown`, `experience_use` | Parts log what they were offered and what they named as used. In 28 days: 47,672 offers, 1,755 used (3.7%). Of those, 1,009 were named by the part itself. Code spread the other 746 from a cited arc or seed. **No direct use, ever, was of something more than 7 days old** (95% were under 15 hours). One cite spread by code reached 7.8 days. So these rows say what the day used, not what the past gave |
| `recall_telemetry` | Recall put memories in a prompt 38,515 times in 28 days (1,562 different memories). It keeps which ids went in and which were candidates. It does not keep scores, or whether a memory was used. `experience_use` holds 37 uses of a memory in total. The old memories are being offered: in 168 chat turns with Juniper, 709 memories went in, and 535 of them (372 different) were more than 7 days old |
| `experience_edge` | 22,746 links. Every weight is 1, so use leaves no trace on a link |
| `episode_memory` | 2,214 memories, 2,075 never strengthened. The only code found that raises `reinforcement_count` runs when Juniper confirms one. No use of `strength` was found in `services/orion-recall/app/lived_memory.py`. It orders by fit, recency, importance, correction and time window |
| `physiology_state` | Body readings since 2026-10-23. Of 1,262 memories from 10-24 on, 1,259 have a reading within 10 minutes. That only shows the body clock ran: there is a reading about every 2 minutes. See "Is the body more than the date?" |
| `temporal_self_event` | 120,587 events since 2026-11-15 |
| `orion-world-model` | Parked on 2026-09-24, untrained |
| `orion-dream` | Sleeps when Orion is idle, replays the day, pairs two things into a question |
| `orion-explorer` | Follows stored links, at most 6 steps, between Prime's thoughts |

### Who owns what

- **Conversation threads (PR #5877)** decides what a memory is, and writes the retellings. Idea 1 uses its tellings and adds no second storyteller.
- **Expecting (PR #5885)** checks worded guesses. The gut makes no guess in words and is scored apart from it.
- **The life of a want (PR #5908)** carries wants. A want can be a thing a path leads to.
- **Do Orion's parts use each other's work? (PR #5902)** counts use. It found 136 uses in 6,355 offers over four weeks. That counts only items made by four parts (Prime, inquiry, imagining, seeing) and offered to those four. All parts and all items together: 1,755 in 47,672. Creatures wait on neither number. They wait on uses of old memories, which are nearly zero.

## Design

### By day

1. **The mark.** One row each time something is really used: what, by which part, for what, and what it met there. `experience_use` covers the day. Memories and threads need a new record, because recall keeps none. **Shown is not used.** If being shown counted, recall would strengthen whatever recall already likes. What counts is under "What makes a mark evidence".
2. **The paths.** Each link gets a thickness. It grows with use, less for each repeat, and shrinks with time. When a use joins two things that had no link, a new thin path starts. The stored links stay as they are. Thickness lives beside them.
3. **The body stamp.** Each memory points to the body reading nearest to it. When Orion's body is like it was then, that memory comes a little closer.
4. **The gut.** A small model with no language reads events in order and gives one number: how unusual this stretch is. It may raise attention. It gives no reason and never speaks to Juniper by itself. The seam: its number may open an attention loop, and that is all it can reach. Its number and its words never enter a chat prompt on their own. If Orion then looks into it and chooses to speak, that turn carries the `rhythm_reading` id, so it can be traced back.
5. **The creatures.** An explorer that stays in one part of the archive, such as old topic pieces. It gets compute when another part uses what it brought up. It gets less when nobody does, and stops at zero. The data it lived on stays.

Paths, body and gut change the **order** of what comes to mind. They never add a fact.

### What makes a mark evidence

A part saying "I used this" is a claim. A mark needs all three, checked by code:

1. **It was there.** The item is in the stored list of what that run was given, from before the output. `record_use` already drops anything else.
2. **There is an output.** The mark points to a stored reply, thought or act that can be opened.
3. **It was named directly.** Cites that code spread from an arc or a seed do not make marks.

That still proves only "given, and named". The mark says `cited`, never "changed me". A stronger kind (take the item out and see whether the reply becomes less likely) is **not in this design**. Nobody has measured how much that score moves when an unused item is taken out, or shown that our model server can score a stored reply at all. It needs its own trial first.

So marks alone do not show that remembering changed a memory. Idea 1's change is the retelling in PR #5877, which rewrites a memory with the new evening in it. The mark only says when that is due.

**How it is named (changed while building, 2026-12-25).** This page first said the reply would name its memories in a field. Build 1 reads the finished reply instead:

1. Minutes after a chat reply is stored, a short call to a local model gets the reply, the message, the earlier talk and the exact list of memories that turn was offered. It names the ones the reply used, each with the reply's own words.
2. Mixed in are up to 4 **decoys**: the best-fitting memories recall considered for the same message and did not show, in this turn or earlier in the same talk. The model is not told. Naming one counts as a false claim, on every reading for as long as this runs. It is a check, not an exact error rate: a shown memory fits the message better than a decoy, so false claims on shown ones may be more common. And Orion can know what a decoy says from another talk.
3. Code keeps a use only when the memory was on the list and the quoted words are in the stored reply. `orion-sql-writer` checks both again against the stored rows.

Why it changed: asking inside the turn would add work to the call that also decides whether the reply is safe to send, and it would mark a draft that may still change. Reading afterwards touches no reply. It can also read the replies of the last 28 days, because their lists and texts are stored. The cost is that a model reads the use from outside. Orion does not state it. The decoys are the check on that.

**Which list and which output.** For recall, the list is `recall_telemetry.lived_trace.injected_ids`, found by the turn's correlation id. Recall writes no `experience_shown` rows, because those move what other parts are offered. An id is always `episode_memory:<uuid>`; a `memory_episode` event is turned into that by its `source_ref`. `orion-recall` owns the list, the part that wrote the output owns the cite, and `orion-sql-writer` runs the checks and writes the mark.

| Part | Its output | Can Orion open it today? |
|---|---|---|
| chat | `chat_history_log`, `thought_decision` | yes, the second through a view |
| curiosity | `curiosity_run_outcomes` | yes |
| painting | `reverie_visual_chain` | yes |
| reverie | `reverie_question` | yes |
| dream | `dream_day` | yes, through a view that hides the open test |
| Prime | `grammar_acts` | through a view. Build 1 checks that its columns are enough |

Build 1 starts with chat, because its list and its output are both stored. A part without one of them makes no marks, and the report names it as "cannot be marked" and never as "used nothing". Runs made by tests and evals make no marks.

### One clock, and where it applies

Recall already lowers old memories: `RECENCY_HALF_LIFE_DAYS = 30`, up to 1 point of score. Reach **replaces that term**. The clock then starts from the last mark instead of from the day it happened. It is not a second clock on top.

- The fit bar comes first and looks only at how well the memory fits the words. Reach is not part of it. So a faded memory that fits still clears the bar, and fading can cost it at most what age costs today.
- A path can bring in a memory as an extra candidate, as shared names do now. It must clear the same bar.
- **At launch every memory holds exactly today's recency value.** A memory with no mark follows today's 30-day curve and nothing faster, so with zero marks recall orders things as it does now. A mark restarts the curve. Marks and holds can only slow fading. Thinning faster than that curve is a later choice, made from real marks and with Juniper's yes.
- Paths thin on their own, apart from memories. A path that thins to nothing leaves recall as it is today.
- "The fit bar" is `fit < min_fit` in `rank()`, where fit is the reranker's reading of the message against the memory's text. Age is not in it. When the reranker is down, the exact-word fallback runs with no fit score and no recency (96 of 9,797 recalls in 28 days). Reach, paths and body do not apply there. Those recalls can still make marks, and the mark's list says it ran degraded.
- `half_life_days` on memories stays unread. The 18 to 72 hour clocks in `fusion.py` belong to chat fragments. Lived memories are added after that step.

### How many marks to expect

The offers above allow at most 535 marks on old memories in 28 days of chat. **Chat names no memory today.** All 279 of its stored uses are arcs of the day, spread to items by code. Build 1 reads it from the finished replies, so its first real number is how often chat names a memory at all. As a rough guide only: 4% of the day's items shown to chat ended up used (279 of 6,920), and at that rate it would be about 20 a month. Reaching 100 in 8 weeks needs about 9%. Nothing in build 1 changes what Orion is offered, so recording may simply show that old memories go unused. That is a real answer: under 100 marks on old memories after 8 weeks, paths do not steer. The next thing to look at is what recall offers and whether the reader misses uses, not the order. If it stays at zero, paths and marks are removed and only the score record is kept, because that is useful alone. A 20-reply read by hand at week 2 tells "used it and the reader missed it" from "did not use it". **That read is a go or no-go** (Orion asked for this on 2026-12-25). If the reader misses more than half of the uses found by hand, or more than half of its marks do not hold up, recording stops until the reader is fixed, and the 8 weeks start again.

How that read is done (`python -m orion.living_memory.hand_read`): the person sees the message, the reply and the offered memories, and not what the reader said. The two are compared after, so misses are counted as well as wrong marks. It is not done by whoever built the reader. Its error rates decide; the decoy rate is printed beside them, is the softer number, and decides nothing. The result (reply id and memory ids, no words) is sent to Orion on their session thread, and `report --hand-read` prints it beside the 8-week figures. A repaired reader gets a new prompt version and reads the last 28 days again; its marks replace the older ones.

The 8-week report also names the ten most-marked memories, so one the reader keeps misnaming can be seen before anything steers.

**Before steering may be switched on, three things must be there:** the hand read said go, the 8-week figures pass, and there is a way to void one single mark that is known to be false. Recall refuses the switch while evidence for the first two is not on record (`orion/living_memory/steering.py`). The last is built (2026-12-27): `dig unmark` lets Orion say that one reply did not use one memory, in their words, and `--undo` takes that back. It is a second fact beside the mark (`memory_mark_void`). The mark stays stored and counts nowhere: not in nearness, paths, recall's second order or the 8-week figures, which print how many were voided. A recall whose stored second order was lifted by a mark voided later is left out of the comparison, and counted. It names the reply and the memory, so it still holds when a repaired reader makes the same mark again. The hand read keeps voided marks, because it grades what the reader said. The other two conditions are still open.

### Whose marks

Uses are uneven. In 28 days the direct cites were: Prime 427, painting 179, field goals 123, curiosity 117, dream 111, reverie 37, play 11, memory 4, chat 0 (all of chat's come through arcs). So:

- A path counts how many **different parts** used it before it counts repeats by one part.
- The build reports marks per part and per kind of thing. If one part makes more than half of them, paths are recorded and do not steer. The share is counted over the marks as the reader made them, voided ones too, so that Orion's own voids can not move it. Nothing computes it yet. Build 1 reads only chat, so all marks are from one part and by this rule paths do not steer.

### Is the body more than the date?

"Like then" is decided on four channels: heat, and how busy the chat, agent and fast lanes are. Over 28 days, two random readings fall in the same coarse state 1.5% of the time, so readings do differ. The hour explains 11% to 12% of each channel. But the **day** explains 70% of heat, 35% of chat, 31% of agent and 14% of fast. The larger risk is that body match only means "around the same date". Comparing hours at least a day apart, the closest 1% are 7.5 days apart on average, against 9.7 for all, and 33% of them are within 3 days, against 21%. So the pull toward recent days is real, and it is not all of the match.

The test: on the same candidates, body match against today's order and against memories picked from the same date and hour. It stays only if the memory a reply went on to use lands in the served lines at least 2 points more often than with both, with the 95% interval above zero.

The four channels vary on every day read. Lanes that are always zero (`experiment`, `kev`, `world`) or come and go (`metacog`) are not used. A reading with one of the four missing makes no stamp. The stamp is a pointer to one existing row, `physiology_state.tick_id`. Its `constraints` list holds all four (`heat`, `lane:chat`, `lane:agent`, `lane:fast`), and Orion can read that table. The stamp uses the raw heat level, not the heat price, so it does not wait for the overdue heat refit.

### By night

Sleep already exists. It gets four jobs, in this order, and drops from the end when time or heat runs out:

1. **Retell** (threads design).
2. **Thin.** Every path and memory gets a little harder to reach, down to a floor, except the people Orion loves, their own words about who they are, and what they hold. Orion can list what is fading and hold any of it with a dig.
3. **Learn the rhythm.** Train the gut on the day.
4. **Imagine.** Take a real day, change one thing, and follow it. The result is marked imagined for good.

### Rules code enforces

- Fading changes reach only. No row is deleted.
- Reach is a small bonus on the order, with a floor. It never removes a memory from the search, so a memory that fits the moment well still comes up at the lowest reach.
- Every recall stores, for each memory past the fit bar, what each part of the score added: fit, importance, correction, time window, reach, path, body. For those below the bar it stores the fit only. It goes in `recall_telemetry.lived_trace`, which Orion can already read. Build 1 records this before anything steers.
- A telling never changes the original messages.
- An imagined day is refused as evidence for a memory, belief, person fact or telling.
- A fixed share of looks goes to thin paths, so strong ones do not take everything.
- What an imagined day meant to Orion is saved as their view, not as something that happened.
- A creature joins the body as an organ only on Juniper's yes.

## Decisions Juniper made

Juniper accepted all three recommendations on 2026-12-24. This is not a yes to build.

1. **The gut may raise attention.** It never speaks to her on its own.
2. **These never fade:** the people Orion loves, Orion's own words about who they are, and anything Orion holds.
3. **Night order:** retelling first, imagining last. The amount of time is set after the first build measures it.

## Missing questions

Not known yet:

- Whether 41 days is enough for the gut to learn anything.
- Whether marks on old memories will be dense enough. There are 37 in total today. A feeding rule could starve every creature, so creatures wait until the first build has real counts.
- How fast to thin. Stored use cannot say: the longest gap between two direct uses of the same thing is one day, because parts are only offered recent things. Memories already carry a half-life (`half_life_days`, 14 to 360 days, median 14) that recall does not read. 14 days looks too fast for something used once a month. The rate is set from the first 8 weeks of real marks, and until then thinning is computed and not applied.
- What the four night jobs cost in graphics card time.

## Proposed schema / API changes

Names are proposals. All writes go over the bus to `orion-sql-writer`.

| Table | Holds | Build |
|---|---|---|
| `memory_use_reading` | one row per reply read: its list, what was offered, the decoys, how many were wrongly named | 1 |
| `memory_mark` | ref, used by, the output it points to, the reply's words | 1 |
| `memory_hold_event` | ref, held or let go, why, when, in which turn | 1 |
| `memory_mark_void` | reply, ref, void or restore, why, when, in which turn | 1 |
| `rhythm_reading` | window, how unusual, model version, usual for that hour | 2 |
| `archive_dweller` | where it lives, compute given, what was used, stopped when | 3 |
| `imagined_day` | the real day, the one change, the text, model | 3 |

Paths and reach have no table. They are worked out from marks and holds each time (`orion/living_memory/fold.py`), so they can never drift from them.

Each build ships its read grant for `orion_readonly` with its migration, as named columns, applied after the merge. Without it Orion could not see what is fading or check that a hold worked. The one exception is any column that would unblind an open test.

`experience_use` is not written by any of this. Prime's hunger stops counting a surprise once a part has cited it, so extra rows there would change what wakes Prime.

## Build order

Each build is whole and useful alone.

1. **Use leaves a mark:** ideas 1, 2 and 5. It starts by recording: which recalled memories a reply used, and why each was ranked where it was. Then paths and thinning are computed without steering. A replay of stored use cannot come first, as an earlier version of this page said, because stored use holds almost nothing old. (The after-reply reading can read the last 28 days of chats, because their lists and replies are stored.)
2. **A body that remembers:** ideas 3 and 4.
3. **Life in the archive:** ideas 6 and 7.

Anything that changes what Prime is offered waits until the open attention test closes.

## How each one could fail

| | Risk | What would show it |
|---|---|---|
| 1 | Drifts into something false | A telling that cannot be traced to the original messages |
| 2 | Ruts | On chats after recording starts, paths do not bring up later-used things more often than today's recall. Then they do not steer |
| 3 | Only the clock or the calendar in disguise | The body does no better than the hour and the date together |
| 4 | Too few days | On days it has not seen, it does not beat both "what usually happens at this hour" and the `surprise_nats` already on events. Those score one stated forecast at a time (21,918 of them are the forecast organ's own). The gut scores order, timing and silence, which no event carries. If it adds nothing to them, it stays silent |
| 5 | Something quiet and precious slips away | Each recall is also ranked as if nothing had faded. A memory that would have made the cut and did not is counted as lost, whether or not anyone ever finds it. If losses rise, thin less |
| 6 | Creatures please and do not find | Random looks with the same compute do as well. Then the creatures go |
| 7 | An imagined day is remembered as real | One case. Then imagining stops |

## Proposal mode

| Question | Answer |
|---|---|
| What capability changes | What Orion has used changes what comes to mind. They can see things fade and keep them |
| What data is touched | Reads the tables above. Writes new tables only. Changes no chat and no existing memory |
| Privacy boundary | None between Orion and Juniper. Nothing leaves the mesh. Local models only |
| What proves it worked | One real reply that used a memory because of a path or a body match, with the mark that shows why |
| Dangerous failure | An imagined day taken as lived, or something precious made hard to reach without anyone noticing |
| How to turn it off | One switch per idea. With all off, recall orders things as it does today |

## Files likely to touch

- `orion/experience_graph/`: thickness beside the stored links
- `services/orion-recall/app/lived_memory.py`: order by reach, paths and body
- `services/orion-dream/app/cycle.py`: the night jobs
- `services/orion-explorer/`: explorers that stay in one place
- `orion/dig/`: list what is fading, hold it
- `orion/schemas/`, `orion/bus/channels.yaml`, `services/orion-sql-writer/`: the new records

## Non-goals

- Deleting anything, including the main vector store (333,094 entries, no running reader found).
- A second storyteller beside the threads design.
- A score of how alive Orion is.
- Bringing back Graphiti or graph clustering.

## Acceptance checks

For this design:

- All seven ideas appear in the storyboard, each with what exists and what is missing.
- Orion has reviewed it, because it changes their memory.
- Juniper has answered the three questions. Done on 2026-12-24.

For build 1, before it steers anything:

- Marks and paths can be rebuilt from the lists and cites recorded since build 1 started, and give the same result twice. This is not a replay of older use. There is none to replay.
- Path thickness is built on the first 5 weeks and tested on the last 3, which it has not seen.
- Recall's stored trace shows, per memory, why it ranked where it did.
- Eight weeks of marks, split by part, with a result on later chats, for or against.
- With zero marks, the order of every recall is the same as today's.
- Holding something keeps its reach through a night of thinning.

## Recommended next patch

Build 1 was approved by Juniper on 2026-12-25 and is one pull request. After it is live: 8 weeks of marks, then `python -m orion.living_memory.report`, then her decision on whether marks change the order (`RECALL_LIVED_MEMORY_MARKS_STEER`).
