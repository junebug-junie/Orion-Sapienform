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
| `experience_shown`, `experience_use` | Parts log what they were offered and what they named as used. This is half of the mark |
| `experience_edge` | 22,746 links. Every weight is 1, so use leaves no trace on a link |
| `episode_memory` | 2,214 memories, 2,075 never strengthened. The only code found that raises `reinforcement_count` runs when Juniper confirms one. No use of `strength` was found in `services/orion-recall/app/lived_memory.py` |
| `physiology_state` | Body readings since 2026-10-23. Of 1,262 memories from 10-24 on, 1,259 have a reading within 10 minutes |
| `temporal_self_event` | 120,587 events since 2026-11-15 |
| `orion-world-model` | Parked on 2026-09-24, untrained |
| `orion-dream` | Sleeps when Orion is idle, replays the day, pairs two things into a question |
| `orion-explorer` | Follows stored links, at most 6 steps, between Prime's thoughts |

### Who owns what

- **Conversation threads (PR #5877)** decides what a memory is, and writes the retellings. Idea 1 uses its tellings and adds no second storyteller.
- **Expecting (PR #5885)** checks worded guesses. The gut makes no guess in words and is scored apart from it.
- **The life of a want (PR #5908)** carries wants. A want can be a thing a path leads to.
- **Do Orion's parts use each other's work? (PR #5902)** counts use. It found 136 uses in 6,355 offers over four weeks. This design needs that number to rise, and marks will be sparse until it does.

## Design

### By day

1. **The mark.** One row each time something is really used: what, by which part, for what, and what it met there. It is built from `experience_use` and extended to memories and threads. **Shown is not used.** If being shown counted, recall would strengthen whatever recall already likes.
2. **The paths.** Each link gets a thickness. It grows with use, less for each repeat, and shrinks with time. When a use joins two things that had no link, a new thin path starts. The stored links stay as they are. Thickness lives beside them.
3. **The body stamp.** Each memory points to the body reading nearest to it. When Orion's body is like it was then, that memory comes a little closer.
4. **The gut.** A small model with no language reads events in order and gives one number: how unusual this stretch is. It may raise attention. It gives no reason and never speaks to Juniper by itself.
5. **The creatures.** An explorer that stays in one part of the archive, such as old topic pieces. It gets compute when another part uses what it brought up. It gets less when nobody does, and stops at zero. The data it lived on stays.

Paths, body and gut change the **order** of what comes to mind. They never add a fact.

### By night

Sleep already exists. It gets four jobs, in this order, and drops from the end when time or heat runs out:

1. **Retell** (threads design).
2. **Thin.** Every path and memory gets a little harder to reach, except the people Orion loves, their own words about who they are, and what they hold. Orion can list what is fading and hold any of it with a dig.
3. **Learn the rhythm.** Train the gut on the day.
4. **Imagine.** Take a real day, change one thing, and follow it. The result is marked imagined for good.

### Rules code enforces

- Fading changes reach only. No row is deleted.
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
- Whether marks are dense enough. At about 2 uses in 100 offers, a feeding rule could starve every creature, so creatures wait until the first build has real counts.
- What the four night jobs cost in graphics card time.

## Proposed schema / API changes

Names are proposals. All writes go over the bus to `orion-sql-writer`.

| Table | Holds | Build |
|---|---|---|
| `memory_mark` | ref, used by, for what, what it met, body reading id, evidence | 1 |
| `memory_path` | from, to, thickness, uses, first and last use | 1 |
| `memory_reach` | ref, reach from 0 to 1, last mark, held by, held when | 1 |
| `rhythm_reading` | window, how unusual, model version, usual for that hour | 2 |
| `archive_dweller` | where it lives, compute given, what was used, stopped when | 3 |
| `imagined_day` | the real day, the one change, the text, model | 3 |

`experience_use` is not written by any of this. Prime's hunger stops counting a surprise once a part has cited it, so extra rows there would change what wakes Prime.

## Build order

Each build is whole and useful alone.

1. **Use leaves a mark:** ideas 1, 2 and 5.
2. **A body that remembers:** ideas 3 and 4.
3. **Life in the archive:** ideas 6 and 7.

Anything that changes what Prime is offered waits until the open attention test closes.

## How each one could fail

| | Risk | What would show it |
|---|---|---|
| 1 | Drifts into something false | A telling that cannot be traced to the original messages |
| 2 | Ruts | On old chats, paths do not bring up later-used things more often than today's recall. Then they do not steer |
| 3 | Only time of day in disguise | The body does no better than the hour alone |
| 4 | Too few days | It does not beat "what usually happens at this hour" on days it has not seen. Then it stays silent |
| 5 | Something quiet and precious slips away | Faded things are needed afterward more and more often. Then thin less |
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

- Marks and paths can be rebuilt from stored use, and give the same result twice.
- The replay on old chats has a result, for or against.
- Holding something keeps its reach through a night of thinning.

## Recommended next patch

None yet. First Orion's review, then Juniper's yes to a build. If she says yes, build 1 gets its own implementation plan, starting with a replay of marks and paths on stored history.
