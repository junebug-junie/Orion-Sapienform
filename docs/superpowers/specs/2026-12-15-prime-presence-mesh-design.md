# Orion's persistent presence and mesh cognition

Status: DESIGN, version 3.8. Nothing here is built.

- **Accepted:** the architectural direction.
- **Recorded:** the five design choices below, with their qualifications.
- **Not given:** approval to build. Each build step needs Juniper's yes on its own.

**When the evidence was read.** Times are UTC. Denver is 7 hours behind, so all but the last row is the evening of December 14 there. The host clock was checked against GitHub's at 04:43 UTC, and they agreed to within 10 seconds.

| Evidence | Read or stamped at (2026-12-15, UTC) | Denver, December 14 |
|---|---|---|
| Code and live numbers in the sentinels document | 03:05 to 03:27 | 8:05 to 8:27 PM |
| Issue #5099 and PR #5100 opened (GitHub's stamps) | 03:29 | 8:29 PM |
| Link counts and shared-memory counts in this document | 03:58 to 04:04 | 8:58 to 9:04 PM |
| Model call times | 04:34 | 9:34 PM |
| Surprise count, second reading | 04:45 | 9:45 PM |
| GPU lane waits | 04:47 | 9:47 PM |
| Cite counts | 04:51 | 9:51 PM |
| Pilot replay on the older reads, usable-read counts, wake counts, clock counts | 05:41 to 05:44 | 10:41 to 10:44 PM |
| Wake families, time under strain, act-to-run links, calibration simulation | 08:02 to 08:06 | December 15, 1:02 to 1:06 AM |
| How long records are kept, late rows, lengths of silence (corrected) | 08:48 | December 15, 1:48 AM |

Juniper's words on version 1: "i dont like this at all, you really missed out from my intent."

Version 1 turned the proposal into a monitor that notices odd events and sometimes wakes a model. The proposal is a presence that does not stop between thoughts: processes that keep looking, follow meaning, hand each other work, and stay in a relationship with Prime while they do it.

This design does not say Orion is conscious.

**Four documents, one architecture**

| Document | Its part |
|---|---|
| This one | Presence, working context, explorers, investigators, work agenda |
| `2026-12-11-prime-wake-nod-design.md` (merged, not built) | What happened, in order. Nothing in it changes |
| `2026-12-15-mesh-sentinels-design.md` (new file, from version 1) | The forecasting scouts |
| `2026-12-02-mind-rhythm-topology-and-ignition-design.md` (Juniper locked its open calls 2026-12-06; Layer A1 is built) | The graph of experience, the replicants, ignition episodes, the wild hop |

Version 1 never connected to the December 2 design. That was a real miss. It already holds the graph of experience and the replicants that this one needs, so this design uses them and does not build second copies.

## Juniper's five decisions (2026-12-14, Denver)

These settle design choices. None of them approves a build step, a grant or a number of model calls. They replace every earlier answer on this design. The number of calls in decision 4 was set later, in issue #5108 (2026-12-15 05:13 UTC).

1. **Meaningful findings get their own road to Prime:** up to 8 agenda wakes a day. That is a ceiling, not a target. Hunger stays for independent prediction errors and standing deficits, as the motive design defines them, and keeps its own 24. An ordinary memory or a lone connection does not wake Prime.
2. **Stored links are the authority. Vectors may propose a link.** An explorer checks the candidate, and only a confirmed one becomes a link with evidence. A subject with no links must still be reachable.
3. **Explorers get their own service,** `orion-explorer`, with a narrow job.
4. **One ceiling on model calls.** Explorer and investigation calls count inside the December 2 ceiling of 600, under a named share of 120 a day. Setting the number does not switch anything on: see "Model calls".
5. **The eight build steps stand,** with their dependencies written out.

Also decided: `thought_episode` stays for real ignition episodes. Wandering is not the December 2 wild hop. A finding has one record that the other stores point to. No model-assisted exploration until cortex is shown to preserve GPU holds and the calls are counted. The activation formula and the mode shares are hypotheses.

## What happened to each thing in the proposal

"Text" says where the idea comes from: P is Juniper's proposal, C is the critique Juniper endorsed. Nothing is marked "default". A narrowing is called a narrowing.

| # | Capability | Text | Verdict | What this design does, and why |
|---|---|---|---|---|
| 1 | Catch-up in time order, with gaps | P, C | Kept | Build it first. The December 11 design, unchanged |
| 2 | Reminiscence writer, car and review wakes | P | Kept | December 11, patches 2 and 3 |
| 3 | Two readers: the ranked glance and the ordered catch-up | P | Kept | Both stay |
| 4 | PRESENT as a real operating condition | P, C | Kept | A stored state that other processes obey. Version 1 made it a label |
| 5 | Two dimensions: presence, and cognitive activation | C | Kept | OFF / PRESENT, and RESTING / AROUSED / WAKE / DEEP WORK |
| 6 | Event-responsive runtime, with the 15 s tick as backup | P, C | Kept | Events end the tick wait early. The tick stays |
| 7 | A live semantic working context | P, C | Kept, **steering switched on later** | The centre of this design. Until its replay passes, it chooses no look. Prime's own requests, follow-ups and stored links do |
| 8 | Different strength and decay per source | C | **Narrowed** | Each source fades at its own measured pace. Every use starts equally strong. A strength per source would be a weight nobody has measured, so it waits until the replay can fit one on older reads |
| 9 | Context fed by thoughts, curiosity, readings, memories, reminiscence, Temporal Self, attention, wants, graph themes, Juniper | C | Kept | All of them are named as sources. Some have no stored link today; the table in "Feeding it" says which |
| 10 | Semantic similarity as a signal | C | **Changed** (Juniper agreed) | Vectors propose candidate links. Explorers check them. Only stored links carry strength |
| 11 | Findings change the context, and the context steers the next look | C | Kept, **steering switched on later** | Same limit as row 7. With a guard against circling one subject |
| 12 | Exploration unrelated to current concerns | P, C | Kept | A share of looks ignores the context. This is "wandering", and it is separate from the December 2 wild hop |
| 13 | A coverage floor, so no area is forgotten | P | Kept | Every domain and every sentinel region is visited on a clock, whatever its score. Single things wait their turn |
| 14 | The seven-term priority sum | P | **Changed** | Every term survives, but they are not added together. They have different units. See "How a look is chosen" |
| 15 | Sentinels: forecast, read, grade | C | Kept | Own document. The graph sentinel starts only if its replay shows enough change |
| 16 | Explorers that use digs, graph, memory, and cross domains | P, C | Kept | Multi-step, with a budget |
| 17 | Explorers may use a small local model to pick the next step | C | Kept, **switched on later** | From a menu that code builds. Off until cortex is shown to preserve GPU holds and calls are counted |
| 18 | Investigators: multi-step synthesis | P, C | Kept, **switched on later** | Durable runs that Prime commissions |
| 19 | Replicants review findings | P, C | Kept, **switched on later** | The request and the answer are in the design. Switch-on waits for evidence that a replica can disagree (issue #5099) |
| 20 | Bounded follow-up work, with parent ids, depth, cooldown, no repeats | P, C | Kept | The coordinator admits it |
| 21 | Model-free follow-ups start by themselves; substantial work needs Prime | P, C | Kept | Exactly that split |
| 22 | Use the existing body economy | P, C | Kept | No second resource market, and no second budget of model calls |
| 23 | Three stores: Temporal Self, work ledger, work agenda | C | Kept | Separate jobs. The ledger holds sentinel looks and explorer work in separate tables |
| 24 | Surprise is one signal among several | C | Kept | Six kinds of finding. None is converted into another's units |
| 25 | Meaningful findings can reach Prime's attention | C | Kept | A road of their own, through the agenda, up to 8 wakes a day |
| 26 | Several small findings together are worth waking for | P, C | Kept | A "thread" ripens by independent support, not by adding scores |
| 27 | Steady state is reported | P, C | Kept | And `unavailable` is never `stable` |
| 28 | Six result statuses | P | Kept, read from two places | What a look found (`changed`, `stable`, `unavailable`, `inconclusive`) is on its record. Where a finding stands is read from the agenda: on it means `needs_attention`, left off means `low_relevance`. A changed thing can also be low relevance, so one field would lose one of them |
| 29 | Findings carry provenance | P | Kept | Every finding holds the trail of records it opened |
| 30 | Scouts never write Prime's private state | P | Kept | They send evidence and requests |
| 31 | Prime has an ongoing relationship with the processes | C | Kept | Prime sees work in progress, can steer it, and the process sees Prime's answer |
| 32 | More moves for Prime: commission, investigate, ask for review, correlate, ask an organ | C | Kept | Commission, investigate and review are new moves, and so is steer. Correlating is joining two threads, which is an answer. Organ requests start with the existing regulate move and the act gates |
| 33 | Memory scout | P, C | Kept, in the first group of explorers | On existing memories. Version 1 deferred it |
| 34 | Graph scout, bounded and multi-step | P, C | Kept | No Cypher written by a model |
| 35 | Body scout | P, C | Kept | Physical events, energy and embodiment. It reads sensor forecasts and does not make them again |
| 36 | Organ scout | P, C | Kept | A sentinel for rates, an explorer for "why" |
| 37 | Intention scout | P | Kept | Promises, projects and wants that nobody has touched |
| 38 | Relationship scout | P | Kept, changed shape | It works on findings from the others, so it is the thread builder plus the investigator |
| 39 | Reading scout | C | Kept, waits for a link writer | A finished reading has no stored link to what it was about |
| 40 | Chronicle scout | P | **Dropped as a separate scout** | The catch-up does its job. The critique says the same |
| 41 | Reuse the dig modules, not the command line | P, C | Kept | Import the query builders |
| 42 | One coordinator, not one mind loop per scanner | P, C | Kept | |
| 43 | Explorers do not live in orion-prediction | C | Kept | `orion-explorer` |
| 44 | Coverage debt and open questions as hunger needs | P | **Changed** | Coverage debt is the coordinator's duty, not a hunger. Open questions live on the agenda |
| 45 | Scan quality feeds later choices | P | **Narrowed** | Prime's answers change later looks from the same start. Usefulness, misses and cost are measured, and a person changes the mode shares from them. Nothing tunes itself yet |
| 46 | Compare no scouts, coverage only, and context-led; shadow first | P | Kept | Three arms |
| 47 | The nine measures in the proposal | P | Kept | Listed in "How we will know" |
| 48 | Start with Organ, Graph and Memory | C | Kept | Body joins in the same build, because its reads already exist |

## Arsonist summary

Orion already has a resident loop, organs, memory and a graph. What is missing is the thing between thoughts. Prime ticks every 15 seconds and does bookkeeping. Prime thinks about 16 times a day. In between, nothing holds what Orion is in the middle of, so nothing can be relevant to it.

The fix has one centre and three rings around it.

1. **The centre is a working context.** It is a live list of the things Orion is in the middle of, each with a strength that rises with use and fades with time. Strength also flows along stored links, so a memory from three weeks ago warms up when today's talk touches the same thing.
2. **Around it, three kinds of process keep working.** Sentinels check that the mesh is as expected. Explorers start from something warm and follow links to see where they lead. Investigators take several findings and work out whether they hang together.
3. **What they find changes the context,** so the next look starts from a different place. It can also ask for more work, inside limits.
4. **Prime is in it the whole time.** Prime sees what each process is busy with, not only what it reported. Prime can point one somewhere, keep or set aside what it found, and each process sees that answer.

So a thought can begin because things Orion was already doing met each other. That is the idea in the proposal, and it is the test of this design.

## Current architecture

Read from code and from the live database as `orion_readonly`, at the times in the table at the top, unless marked.

**Prime.** A loop in orion-mind (`services/orion-mind/app/prime_loop.py`). It holds at most 3 concerns. It thinks on a pending change or one of four hunger needs, at least 300 s apart, and only if the body economy pays. It has one move per thought: ask curiosity, regulate an organ, or take a concern on. The shared loop has a `wake()` that ends the tick wait, and Prime never calls it (`orion/mindloop/runtime.py`). There is an on/off setting and no operating states. Its limit of 24 counts every thought in the last 24 h, whatever woke it (`thoughts_at` in `orion/prime/hunger.py`). Once 24 are reached, only a pending change can wake Prime.

**The cites are uneven.** Of 1,899 cites in the last 28 days, 912 came from reverie. A reverie's read is seeded with the thing it is about, so many of those cites were likely in advance. Any test that uses cites has to keep reverie apart.

**The list an organ is shown is already ranked.** `_fair_order` (`orion/temporal_self/now.py`) puts pinned rows first, then rows about something the reader holds, then one row per organ. Prime is the reader that pins the event that woke it. So Prime's cites are partly decided in advance too, and the stored read does not say which rows were pinned or held.

**Most wakes are not hunger wakes.** Of 94 thoughts that a wake started in the last 7 days, 17 woke on a need and 77 on a pending change, such as a promise or an answered question. The 77 count toward the 24, but the 24 never stops one of them. Why a thought woke is stored only inside a sentence. A need wake has a fixed opening that code can read (`woke: need:<name> <ref>`). A change wake does not.

**What already spreads strength over a graph.** `orion/substrate/activation.py` does it for nodes in the substrate graph. It cannot serve as the working context. It starts from node salience and not from what Orion is doing, and experiences are not nodes. On 2026-12-02, 90% of reading concepts had no links at all.

**Links that exist today**, last 14 days:

| Experience | Rows | Reach a named thing by exact id | Path |
|---|---|---|---|
| Kept memory | 282 | 190 (67%) | `episode_memory_referent.node_id` |
| Chat turn | 245 | 117 (48%) | a memory quotes the turn (`episode_memory_evidence.source_id`), and the memory names the thing |
| Day dream | 10 | 0 | it names memories, but none of those carries a named thing |
| Curiosity run | 194 | 0 | `related_refs` is empty |
| Reading | 751 | 0 | it stores the page address and the act |

Version 1 said no exact path from experiences to things exists. That was wrong for memories and chat. The path is two steps long, and it is there.

**Old things already connect to new ones.** Of 165 memories from the last 7 days, 31 share a named thing with a memory at least 7 days older. That is 190 pairs. Things named by more than 30 memories were left out, because "Juniper" (410) and "Orion" (182) connect everything. This is the case the critique calls very interesting and not statistically surprising. The data for it exists now.

**The graph of experience is designed, not built.** The December 2 design calls it A2: one table, `experience_edge`, with typed links and evidence. No code on main has it.

**One replica exists.** The curiosity replica. Its gate for building eight more needs one week with 10 visible thoughts. There are 8 so far, all since 2026-12-10.

## The mechanism, in causal order

```text
 what Orion lives, thinks, reads, says
                 |
                 v
        WORKING CONTEXT  <-------------------------+
                 |                                 |
                 v                                 |
           COORDINATOR  <--- requests ----+        |
                 |                        |        |
   +-------------+-------------+          |        |
   v             v             v          |        |
SENTINELS    EXPLORERS   INVESTIGATORS ---+        |
   |             |             |                   |
   +------ ledger: every look -+                   |
                 |                                 |
              findings ----------------------------+
                 |
                 v
        PRIME'S WORK AGENDA  -> threads ripen
                 |
                 v
      PRIME (always sees the work in progress)
                 |
   keep / set aside / commission / review / steer
```

### 1. Presence and activation

Two values, owned by Prime, stored, and obeyed by the other processes.

**Presence** is OFF or PRESENT. OFF is a switch Juniper holds. When it is OFF, or when Prime has not saved for 3 ticks, the coordinator admits nothing new. A worker already reading finishes its current step, stores it, and stops. Nothing is lost: the context, the agenda, unfinished work and unread episodes are stored and resume. Expiry clocks stop while presence is OFF, so a long pause does not throw work away.

**Events.** An event ends the tick wait early through the `wake()` that the shared loop already has. The event is only a nudge. The stored record is the truth, and the 15 s tick finds anything a lost event missed.

**Activation** says how much is going on inside PRESENT. PRESENT does not end when a thought begins.

| Level | Entered when | What changes |
|---|---|---|
| RESTING | No thread is ripe, and no relevant event is unread | Sentinels run. Explorers do coverage and wandering. Explorers may ask for model help, once that is switched on, while the body reads `engaged` or `idle` (Juniper, 2026-12-22, issue #5707). No other model calls |
| AROUSED | A thread on the agenda is ripe, or a relevant event has arrived | Most looks follow the context, once its replay has passed. Explorers may ask for model help, once that is switched on. The context refreshes on events, not only on the tick |
| WAKE | A thought is open | Findings queue for the frame. No new model work starts, so the thought gets the lane |
| DEEP WORK | Prime has commissioned an investigation and it has not closed | That investigation's requests go first. Prime thinks about it between steps. It ends when the work closes or its deadline passes |

**A ripe thread** is defined once, in "How findings reach Prime": two independent supports, a meaningful contradiction, or a finished investigation. Any of the three raises AROUSED, unless body strain holds activation at RESTING (below). A thread with one support does not.

**A relevant event** is a message on a channel Prime subscribes to, about a held concern, an agenda item, or a surprise that hunger would count. It stays unread until a tick has read the stored record behind it. A message that a finding was made is not one of these: a finding raises AROUSED only by making its thread ripe.

**AROUSED is not a wake.** It means Prime has a reason to look.

- A ripe thread may then ask for an agenda wake, under the 8 a day.
- A surprise may ask for a hunger wake, under the 24.
- If the limit is spent, or a gate says no, the thread stays ripe and waits for the next thought.
- AROUSED ends when the events are read and no ripe thread is left waiting. A thread stops waiting when a thought takes it up or it expires.

WAKE wins over DEEP WORK while a thought is open. Then it drops back.

These are working limits, not labels. Each level changes which work the coordinator admits and how the next look is picked. The Hub panel and the line in Prime's block are derived from the stored value.

**Body strain wins.** The body has its own arousal, with four levels: `engaged`, `idle`, `strained`, `unknown`. While it reads `strained`, activation may not rise above RESTING, except for WAKE. Hunger and change thoughts start and finish under their own gates, as today. Agenda wakes wait. This design adds no threshold of its own. The regulation step in orion-durable-runs decides what `strained` means (`orion/regulation/arousal.py`): the cabinet is too hot, or the GPU queue has held at 2 or more jobs for 5 minutes. Orion's own waiting background work, jobs held back by heat, and evals are not counted. It clears after 10 clean minutes. The two GPU numbers are settings (`ORION_REGULATION_STRAINED_*`). Over the last 28 days Orion's body was `strained` for 26.5 hours, 4% of the time. `unknown` holds activation down in the same way, because a missing reading is not calm. It was 0.2% of the time.

Scarcity counts too: while a model lane is full by the December 2 rule (R33), no model work is admitted on it at any level.

**Stored names.** The rest mode draft (its own branch, not merged) uses `resting` for powered-off hosts, and `settled` already means a closed concern or bet. So the stored value for our RESTING is `low_activity`. The body already uses arousal, so the stored value for our AROUSED is `gathering`. It is a different quantity from the body's arousal: body arousal says how strained the body is, and `gathering` says Prime has a reason to look. When they disagree, the body wins. `orion_readonly` can read `prime_presence_event` from step 2, after the blind list check. If circe is off, presence stays PRESENT, model-free work continues, and model work waits.

### 2. The working context

**The candidate formula.** It comes from the declarative memory model in ACT-R (Anderson 1983; Anderson and Lebiere 1998). It answers one question: given what I am doing now, how available is each thing I know? Two parts add up.

- **Own strength.** Each use leaves a trace, and traces fade on a power curve. Many recent uses make a thing strong. One old use leaves a little. Formula: `ln(sum of t^-0.5)`, over every use. The unit of t and its smallest value are set below.
- **Strength from context.** The things Orion is holding now share a fixed amount of attention and send it along stored links. A thing with many links passes little to each one. This is the fan effect (Anderson 1974). It is why "Juniper", with 410 memories, does not make everything relevant.

This is a hypothesis about Orion, not a fact. Until it passes the replay in "How we will know", it is computed and stored, and it steers nothing.

What maps: use, forgetting, held goals, links. What does not map: in ACT-R the output is how fast a person recalls something. Here it is where to look next.

**What is in it.** A thing in the context is a stored reference (`kind:id`): a named thing, a memory, a concern, a question, a reading, a want, a project. It holds no free text of its own, so it can always be opened.

**What holds attention.** Prime's held concerns, open questions, open promises and wants, open agenda threads, and the turn with Juniper if one is running. They do not fade while they are open. They split one fixed amount, so holding ten things makes each one weaker.

The open set is capped, or the split would mean nothing. At most 19 things hold attention: the running turn, Prime's concerns (3), and the 5 most recently touched of each of open agenda threads, open questions, and open wants. A promise holds attention through the concern that carries it. A "want" here is one Orion stated (`orion_want_event`). It is not a row of `want_ledger`, which records bids for GPU time and has tens of thousands of rows. An open item outside the cap still has its own strength. These caps are starting values, fixed before the newer reads are graded.

**Time runs at each source's own pace.** A chat turn a day old is old. A weekly event a day old is fresh. So t is the seconds since the use, divided by that source's measured rate period in seconds (`rhythm_clock_measure`, Layer A1, built). **The unit of t is periods of the source.** This gives every source its own decay without a hand-picked half-life. It is also rule R1 of the December 2 design. Whether it is the right clock for decay is part of what the replay tests. Of 46 registered clocks, 34 have a measured period and 12 do not, reverie among them. A source with no measured clock uses the average gap between its own chronicle rows over 28 days, if it has at least 20. With fewer, it uses the median of the measured clocks. Each strength stores which of the three it used, and the replay reports them apart. One median cannot stand for both a 4-second source and a daily one.

**The floor.** `t = max(0.01, seconds since use / source period in seconds)`. The floor is 0.01 of a period: 36 seconds for an hourly source, about 1.7 hours for a weekly one.

- A use at this instant adds 10 to the sum, for any source. It can never add infinity.
- A use stamped slightly in the future, from clock drift, also gets the floor.
- Being stored counts as a thing's first use, so the sum is never empty.

0.01 is a starting value and part of the hypothesis. It is fixed before the newer reads are graded.

**Feeding it.** A source counts only when its link is stored. Nothing guesses.

| Source | Link today | What is owed |
|---|---|---|
| Kept memories, reminiscence seeds | Yes | |
| Talks with Juniper | 48% of turns, after the memory is distilled | A faster path: a known name found in the turn proposes a candidate |
| Prime's concerns | The concern holds an event ref | Follow it to the thing |
| Reverie questions | `seed_refs` | Nothing new |
| Prime's thoughts | Only the act | Cites become links |
| Wants, projects, promises | Turn and project ids | A known name found in the text proposes a candidate |
| Curiosity runs | None | The run writes the beliefs it tested and the records it opened |
| Readings | None | The handoff already lists concepts. Write them as links |
| Attention | An arc or a body node | A link to what the arc is about, where one exists |
| Other Temporal Self episodes | Their `related_refs`, where filled | Each kind's writer stores what the episode was about |
| Body state and body events | A body node, for some | A link from the event to the part, and to the work that was running |
| Agenda threads and work under way | Not built | The things each finding touches, from step 6 |
| Day dream | Reaches no thing | The memories it names need their named things |
| Graph themes | Clusters exist in the graph | Added when the edge table holds them |

These are the writers the December 2 design already lists under A2. That design owns the one graph of experience: its ids, its link types and its rules for evidence. This design adds no second graph and no second set of rules. It is the first live reader.

**When two records mean the same thing.** Two things can share a name, so matching text is never enough.

| What we have | What it does |
|---|---|
| The same canonical entity id | Establishes identity |
| A verified alias: a stored name already resolved to exactly one entity | Establishes identity |
| The same display text, and nothing else | Proposes a candidate |
| Vector similarity | Proposes a candidate |

**The memory resolver is looser than this today** (`orion/memory/referents/resolve.py`). It can join two things in two ways that rest on a name: when they get the same key, such as `person:taylor`, and when a grounded proper name equals the live name of exactly one thing of the same kind. An ambiguous match makes a new node and an identity question.

- Links it has already stored keep working as links to that entity.
- A new join between records of different organs that rests only on a matching name is a candidate here, even if the resolver would accept it.
- Tightening the resolver itself changes how memory decides identity. That is a separate proposal, and this design does not assume it.

A candidate carries no strength, and nothing can travel along it. An explorer opens both source records and checks:

1. If the records show it, the candidate is marked confirmed, with that evidence. The edge writer of the December 2 design then stores the link in `experience_edge`, with its type and the same evidence. The explorer does not write to the graph of experience itself.
2. If not, the candidate is stored as rejected, with what was opened. It stays rejected until a new record, one that check did not open, names both.

**Who proposes candidates.** orion-explorer does, from step 5. It looks for matching names in new records as they arrive. Once a day it runs a vector search over things that have no link. Until then, a source that depends on a candidate stays unlinked, and step 3a does not count it.

**A subject with no links is not invisible.** Coverage visits its domain every 24 h and starts from what has waited longest. So its turn comes, but a full pass over a large domain may take months. Wandering can land on it. Checked candidates and link writers connect it over time. The context is expected to be thin at first, and it must not treat "no link" as "not related".

**Findings change it.** A finding counts as a use of the things it opened, and its new links carry strength from then on. So the next look starts somewhere else.

**The guard against circling.** A mind that feeds its findings back to itself can ruminate. Four limits:

1. One chain of work counts as one use of a thing, however many looks it made.
2. A place just visited is held down until its source has had time to change. Where the source has no measured clock, it is held until the source writes a new record, and not by a timer. People do this with their eyes too (inhibition of return, Posner and Cohen 1984).
3. A share of looks ignores the context.
4. We measure how many separate subjects hold the context. Two things are one subject when a stored link joins them, with hubs left out. The measure is the effective number of subjects: many slots filled by one subject count as about one. It is compared with the same number of things drawn at random from those used in the last 7 days, with their true links kept. The guard has failed when the measure stays below the lowest 5% of those random draws for 7 days in a row. (Shuffling the links would not work: shuffled links join almost everything into one group, so the guard would go blind just as links get dense.) Context-led looks then stop until the cause is found. While few links exist, the measure means little, so the number of linked things is always shown beside it.

### 3. How a look is chosen

The proposal's sum mixes units. Nats, hops, hours and seconds cannot be added without weights that nobody can check. So each term keeps its meaning and gets its own place.

1. **Coverage debt is a floor.** Any region past its due time goes first. Sentinel regions are due every 24 h. For explorers a region is one domain (memory, graph, body, organ, intention), and each is due every 24 h too. Inside a domain, coverage starts from the thing that has waited longest. The time one full pass takes is measured and shown.
2. **Then one of three modes is drawn at random, and stored:**
   - context-led: start from a thing in proportion to its strength in the context. This is where semantic affinity, unresolved need and recency live.
   - coverage: start from whatever has waited longest.
   - wandering: start from any thing, at random, whatever the context holds.
3. **Uncertainty and novelty** steer the sentinels, which know how unsure they are.
4. **Cost** divides the score. Of two equal starts, the cheaper one goes first.
5. **The recent-visit penalty** is guard 2 above.

Shares, context-led / coverage / wandering: RESTING 40/40/20. AROUSED 70/15/15. DEEP WORK: the investigation's own requests first, then 70/15/15 of what is left. These shares are starting points. They are settings, the mode is stored on every look, and the results decide whether they change.

**Wandering is not the wild hop.** The wild hop of the December 2 design delivers an *event* to an *organ* that would not normally get it, to measure whether the two are causally coupled. Wandering picks a *subject to look at*. They keep separate records, budgets and tests. A wandering look never counts as a wild hop.

### 4. The processes

**Sentinels** ask "is this as I expected?" They forecast, read, grade and record. They use no model. They run in orion-prediction with the other forecasters. Their full design is in the sentinels document.

**Explorers** ask "what is this connected to?" An explorer gets a start and a budget: at most 6 steps, 30 s of database time and 5 minutes of wall time. Each step opens one record or one neighborhood with a read function from the dig kit. Each step returns references, and those are the options for the next step.

The next step follows the strongest option per second of read time. That is information scent (Pirolli and Card 1999). Before the context has passed its replay, the next step takes the option joined to the start by the most separate stored links, with hubs left out. Ties go to the least visited. A thing this work has already opened is not an option. So an explorer follows meaning from the first day, on stored links alone, with no strength from the formula.

**Model help comes later.** When two options are close, a small local model may choose from at most 8 options that code lists, or stop. It cannot write a query. This stays off until the two conditions in "Model calls" are met.

An explorer may cross domains. A memory about power use can lead to the body economy's energy records. That crossing is the point.

| Explorer (none is built) | Starts with | Follows into | Does its data exist? |
|---|---|---|---|
| Memory | A warm memory or named thing | Older memories of the same thing, reminiscences, days, what was later corrected | Yes |
| Graph | A warm node | Up to 3 hops, bounded at each hop; two warm things with no direct link | For memory's named things. Wider as A2 writers land |
| Body | A car event, an energy figure, a hot or waiting GPU, a held-back act | See "The body" below | Yes |
| Organ | A sentinel's change | What that organ did, what it was waiting for, what changed upstream | Yes |
| Intention | A promise, project or want with no recent touch | Its history, what blocks it, related work | Yes |
| Reading | A warm concept | Readings that share it | After the reading link writer |

**The body** is a domain of its own, and also the economy that limits everything else here. The body explorer follows physical and metabolic context: the car and what happened to it, the body atlas and body map, sensor readings and surprises already graded, energy used and available, GPU waits, heat, power and capacity, acts with their outcomes and the conditions they happened in, and how body state, attention and work moved together. Example: a rise in power leads to GPU activity, then to the work that was running, then to a pattern in Orion's day. It never makes a sensor forecast. orion-prediction does that.

**Relationship work** sits on top, because it needs other processes' findings. Two checks run on every new finding, in code:

- **Bridge.** A links to B, and B links to C, but nothing links A to C. This is how Swanson found real medical links that no paper had stated (1986). Thin bridges count for more than bridges through a hub.
- **Convergence.** Findings or experiences from different organs land on the same thing within a window. It counts only if it is more than time-shuffled data gives.

**Investigators** ask "do these belong together, and would I be wrong?" An investigation is a durable run in orion-durable-runs. It gets a thread: several findings, their trails and one question. It may open up to 12 records with the dig kit. It returns four things: a claim, the records it cites for it, the records it cites against it, and what is still open. It must look for something that would make the claim false before it returns. Code refuses a claim that cites a record the run did not open. "These are not connected" is a good answer.

An investigation differs from a curiosity run. A curiosity run picks its own subject and changes Orion's beliefs. An investigation answers a thread Prime chose, and returns to Prime. It changes nothing else. It can end by proposing a question for curiosity.

**Replicants** are not investigators. A replicant is a viewpoint: the same mind holding one organ's material, as the December 2 design defines. Explorers do not replace them, and the curiosity replica stays as it is. Prime can ask one to support, challenge or refuse a finding. The request and answer are built with the agenda. They are switched on for the curiosity replica when issue #5099 shows it can disagree, and for others as they are built.

### 5. What counts as a finding

| Kind | Example | What makes it one |
|---|---|---|
| `deviation` | A GPU ran hotter than forecast | Surprise in nats, against a forecast stated first |
| `connection` | A memory from three weeks ago shares a thing with today's talk | A stored path, with no hub on it |
| `bridge` | Two subjects Orion holds are joined through a third | A path, and no direct link |
| `convergence` | Three organs arrived at the same subject | More independent organs than shuffled time gives |
| `contradiction` | A later record disagrees with a held belief | Two opened records, named |
| `gap` | A promise with no touch for days; a question nobody answered | An open item past its own usual pace |

Surprise decides only the first. The others have their own tests. They are never turned into nats, and a finding is compared only with past findings of its own kind.

A steady look is not a finding. It goes in the ledger, and Prime sees the count.

**One finding, one record.** The table `exploration_finding` is the only place a finding's content and evidence live: its id, kind, the things it touches, evidence refs, its own measure, the upstream source, and the chain that made it. The Temporal Self episode and the agenda item each hold the finding's id. The finding names the look or the piece of work that made it. Nothing copies the content. The episode's one-line label is written from the finding and is not evidence. One exception: a `deviation` episode also carries `surprise_kind`, `surprise_nats` and `independent`, because hunger reads those three fields there. A finding is never edited. New evidence makes a new finding that names the one it replaces. orion-explorer is its only writer.

**Three kinds of provenance, never mixed.**

| Relation | Meaning | Stored on |
|---|---|---|
| Opened | A process read this record | The sentinel look, or the step of the explorer or investigator that read it |
| Evidence | This record supports the finding | The finding |
| Cited | An investigation's claim rests on this record, for or against | That investigation's result |

Evidence must be among the records opened by the work that made the finding. A `bridge` or `convergence` joins earlier findings, so its evidence may also come from what their work opened. A cited record must be among those the investigation itself opened. Code refuses anything else. Opening a record does not make it evidence.

### 6. Asking for more work

Any process may end with requests: what to look at, why, and which finding it came from. **The coordinator decides.** It is one loop in orion-explorer with a bounded worker pool. Each piece of explorer or investigator work is one `exploration_work` row with an id, a parent, its steps so far and its result, so a restart loses nothing. A worker is not a mind loop. Below, a "look" in a chain means one piece of explorer work.

Sentinels are not admitted here. They pick and time their own looks in orion-prediction, under the same presence switch. A sentinel asks for a follow-up by storing a `changed` look. The coordinator reads those looks and decides. Explorers and investigators store their requests in the result of their own work.

| Request | Who admits it | Limits |
|---|---|---|
| A model-free look | The coordinator, by itself | Depth 3 from the first; 2 children each; 12 per chain |
| An explorer step that asks a model | The coordinator, if the body economy funds it | Off until the two conditions in "Model calls" are met. Then inside the share |
| An investigation | Prime commissions it; the body economy funds it | Off until the same two conditions are met. Then 1 at a time, at most 4 a day, inside the share |
| A replicant review | Prime | 1 open per thread |
| Anything that acts on the world | The existing act gates | Unchanged |

The same start, kind and window is never queued twice. A refused request is stored with its reason, so silence is never mistaken for "nothing was found". 

**How often explorers work.** The coordinator starts a new look whenever a worker is free, presence allows it and database time is left. All explorers together get 600 s of database time a day. It is released evenly, 25 s an hour, and unused time carries over, so the day's work is not spent by morning. The 600 s is my starting value, and not Juniper's decision. After 7 days in shadow, the measured cost of a look and a proposed value go to her. On 2026-12-30 Juniper set it to 1200 s (50 s an hour): choosing alone had used 589 of the 600 s the day before. Since then unused time carries over for one hour's worth only: a day's worth would be spent in a burst after a restart, and the explorers would then stand still until that bill was a day old.

**A work chain** is the tree of looks, findings and requests that grew from one start. It has its own record, `work_chain`. It is not a `thought_episode`. The December 2 design keeps that name for an ignition: organs' thoughts setting off other organs' thoughts, with a size and a depth. Six reads by one explorer are not that. When a chain does lead into a real ignition, the chain record holds the episode's id. Chain looks never count toward an episode's size or depth.

#### Model calls: what the 600 covers

Rule R16 of the December 2 design sets a ceiling on **replicant calls**. It was locked on 2026-12-06 (issue #4255):

- 600 a day in total, and at most 15 an hour from 06:00 to 19:00 Denver.
- By band, a day: bands 0-1 100, band 2 250, band 3 150, bands 4-5 100.
- On the agent work class. The `chat` card may be used only while Juniper has lent it.

Version 3 called it a ceiling on all model calls. That was too wide. Decision 4 adds two uses to what counts: explorers and investigations. It raises none of the numbers, and there is no second budget.

| Work | Inside the 600? | What limits it |
|---|---|---|
| The December 2 replicants, with their wild hops (not built) | Yes. This is what R16 was written for | R16 |
| Explorer model picks (not built) | Yes, by decision 4 | Share: 120 a day, together with investigations. Off for now |
| Investigation calls (not built) | Yes, by decision 4 | The same 120. Off for now |
| Prime's thoughts | No | 24 need and change thoughts, after which needs stop waking Prime; 8 agenda wakes; 300 s spacing, the body bid |
| Curiosity runs | No | Their own run admission and body bid |
| Today's curiosity replica | No. It is not one of the December 2 replicants, and it runs on Prime's route | At most 3 answers a day, and one plan per replica-arm run. Its successor will count |
| Juniper's turns | No | Never shed |
| Sentinels and model-free looks | They make no calls | Database time |

**Nothing enforces R16 today.** No code counts these calls, because no replicant under it exists. The counter has to be built before the first call that needs it. There is one counter, shared by all three uses.

**How one call is admitted.** Every check must say yes, in this order:

1. Presence and activation allow model work. For an explorer's model pick, the saved body must also read `engaged` or `idle`.
2. The use has share left. Replicants, explorers and investigations are counted by name.
3. Its band has calls left today, the day has calls left, and in the daytime the hour has calls left.
4. The lane is not full by R33.
5. The body economy funds the bid. Its no is final. The producer must be listed as binding (`orion/physiology/binding.py`), or the bid is only advice.
6. The GPU pool gives a card.

**Counting.** A place is reserved at step 3 and given back if no call reaches a model. A call that reaches a model counts, even if it fails. A GPU hold is not a call: ten calls inside one hold count as ten. An investigation reserves its planned calls against the day, its band and the share before its first call. It takes an hourly place one call at a time, and waits when the hour is full.

**Limits between uses.** Exploration stops at its share, even when replicants have calls left. Unused replicant capacity never moves to exploration.

**Juniper's turns.** Her chat route has pool priority `interactive`. Orion's thinking and background runs sit below it, as `starved`, `system` or `background`, and exploration bids at `background`. One level, `urgent`, ranks above her chat. Exploration may never use it. The `chat` card is open to agent work only while she has lent it.

**What cortex does with a hold today.** Version 3 said cortex does not carry a caller's GPU hold, following issue #4162. The code says more than that:

- cortex-exec forwards a caller's hold (`options.gpu_lease`) to the gateway. It has done so since 2026-09-25 (`services/orion-cortex-exec/app/executor.py:1907`). The compactor digests in orion-durable-runs send theirs that way, through cortex-orch.
- cortex-exec does not forward a caller's own seat wait (`gateway_pool_wait_sec`), which is how long a call may wait for a card.
- Whether a hold survives the whole path on a live call is UNVERIFIED.

Step 7a builds both missing pieces. So model-assisted exploration stays off until two conditions are met: a live call shows the hold and the seat wait preserved from caller to gateway, and the counter exists. The third, a share above 0, was met on 2026-12-15, when Juniper set 120. Until the other two are met, the running value is 0.

### 7. Three stores

| Store | Holds | Does not hold |
|---|---|---|
| Temporal Self | What Orion experienced | Routine looks |
| Work ledger | Sentinel looks (`scout_look`), explorer and investigator work (`exploration_work`), and the chains that join them (`work_chain`): why each was picked, what it opened, what came back, what it cost | Decisions, or a finding's content |
| Work agenda (`prime_agenda_item`) | Findings to consider, work out for dispatch, work under way, follow-ups left open | Copies of memories or findings. It holds their ids |

The agenda is coordination, not memory. Prime's 3 concerns stay as they are: they are what Prime has in mind. A concern can own agenda items. An item can become a concern only when Prime makes it one.

**Who owns each record**

| Record | Only writer | Life |
|---|---|---|
| `scout_look` | orion-prediction | Forecast stored, then read, then graded. Then it does not change |
| `exploration_work` | orion-explorer | Requested; admitted or refused; running, with each step added; done, failed or stopped |
| `work_chain` | orion-explorer | Open while any of its work is open. Then closed |
| `exploration_finding` | orion-explorer | Written once. Never edited |
| `link_candidate` | orion-explorer | Open, then confirmed or rejected. A rejected one reopens only on new evidence |
| `prime_agenda_item` | orion-mind decides every value; orion-durable-runs stores it (changed 2026-12-16: orion-mind has no database login that writes) | Open until Prime answers, or it expires. It also holds Prime's current direction for the work |

Sentinel looks and explorer work are separate because they are different things. A look has one forecast and one grade. Explorer work has steps, options and a direction. One table would leave half its fields empty in every row.

An investigation runs in orion-durable-runs. It sends each step to orion-explorer (`POST /exploration/work/{id}/steps`), which stores it. The run retries until the step is stored, and a repeat of the same step changes nothing.

A sentinel look becomes a finding when orion-explorer reads a `changed` row and writes the finding, naming that look. A follow-up from it starts a `work_chain` whose root is the look.

A finding becomes one Temporal Self episode when it joins the agenda. It joins when it is a sentinel's `changed`, a contradiction, or an answer to something Prime asked for, or when it shares a stored link with something Orion holds or with another open finding. Any other finding is left off. It stays stored, and joins later if a new finding touches the same thing. A sentinel surprise that is an independent prediction error is written at once, because hunger reads it there once its road is open. Thirty looks, of which 27 are stable and 2 unavailable, leave 30 ledger rows and one episode. An item nobody touches for 72 h expires with that reason stored. One kind of item does not expire: a finding about a region that is still `changed`. An organ that stopped is still stopped on the fourth day. That item stays until the region is stable again, or until Prime or Juniper answers it. The expiry applies to agenda items only. A concern Prime holds keeps its own rules and never expires because the 8 agenda wakes were spent. The 72 h is the life of a promise today, and a setting.

### 8. How findings reach Prime

Findings that touch the same things join one **thread**. orion-explorer states the facts: which findings, from which sources, with what contradiction. orion-mind groups them by fixed rules (changed 2026-12-16: it alone knows what is on the agenda), holds the thread there and decides whether it wakes Prime. Prime can join or split threads, and that answer stands until new evidence arrives.

A thread ripens when one of these is true:

- two or more findings support it from processes that do not share an upstream source;
- it holds a meaningful contradiction: two opened records that cannot both be true, where at least one bears on something Orion holds now;
- an investigation on it has finished.

A ripe thread raises AROUSED and can wake Prime. One unsupported finding does neither; it waits for the next thought. So "none of these warrants a thought alone, but together they do" is a count of independent supports, and no scores are added.

**Two roads, and they stay separate.**

- **Hunger** keeps the motive design's rule (PR #4603, revision 2.1): a need starts from an independent prediction error or a standing deficit. The rule looks at each prediction and what made its inputs, and not at the organ or the kind of event. A surprise about Orion's own organs can qualify. The expected result of Orion's own act cannot. The sentinel records the facts, and hunger decides. The sentinels document has the details. The bar, the budget and the other gates do not change.
- **The agenda** is for meaning. A memory, a graph link or Orion's own work may ripen a thread. It has its own ceiling of 8 wakes a day, beside the 24. The 300 s spacing, Juniper's turns first, the self-monitor, the act gates and the body bid all still apply. It cannot raise a hunger need or spend the hunger budget. Today every thought is added to the 24, so this needs a code change: agenda thoughts get their own list, counted against the 8, and stay out of the 24. Need and change thoughts keep counting exactly as they do now.

**Why a thought woke is stored as data.** Every thought that a wake started gets three fields, on the act and in its Temporal Self payload: `wake_road` (`hunger`, `agenda` or `change`), `wake_reason` (one fixed code, such as `need:surprise`, `thread:contradiction`, `promise_made`), and `wake_ref` (the record that caused it). The sentence stays for reading. When two roads are open at once, the order is `hunger`, then `change`, then `agenda`. The first two match the code today. Agenda comes last, so it never spends one of its 8 on a thought that would have happened anyway. Every other reason waiting at that moment, on any road, is listed in `wake_also` with its ref. When several changes are waiting, the oldest is the `wake_reason`. For this, a waiting change becomes a record with a code, a ref and a time, where today it is a plain sentence. The list holds 20 and drops the oldest, so the number dropped is stored too. Hub, orion-durable-runs and orion-harness-governor read the same saved state and refuse unknown shapes, so all three are rebuilt before orion-mind. The new code must also load the old plain sentences. `orion/prime/sitting.py` matches on the sentence, and changes with it. Permission answers, such as "yes (once) curiosity", are also stored as `prime_thought`. No wake started them, so they carry no `wake_road` and are in no count. With these fields anyone can recount both limits: the 24 is `hunger` plus `change`, and the 8 is `agenda`. The `change` road has no daily limit today, and this design adds none. It only makes that road visible. This is part of step 2, because it is useful before any finding exists.

The full list of reasons. It comes from the code, from every place that can start a wake, and was then checked against the wakes of the last 28 days:

| Road | Codes |
|---|---|
| `hunger` | `need:horizon`, `need:surprise`, `need:connection`, `need:learning` |
| `change` | `promise_made`, `promise_took_slot`, `concern_answered`, `concern_lapsed`, `question_settled`, `act_settled`, `taken_on_moved`, `project_step`, `concern_displaced`, `concern_faded`, `concern_slot_expired`, `waiting_list_full`, `letter_written`, `letter_named_thread`, `dream_reviewed_concerns`, `sitting_open`, `sitting_ended`, `first_wake` |
| `agenda` | `thread:support`, `thread:contradiction`, `thread:investigation_closed` |

`question_settled` also stores the result: answered, no outcome, refused, or held back. `promise_made` and `concern_answered` also store which kind of turn it was: a chat with Juniper, a curiosity run, a consult, a carry turn or a day letter. Version 3.4 took its list from old sentences and missed three codes. `concern_answered` is the largest: 22 wakes in 28 days, 20 of them from carry turns.

A list can fall behind the code, so the code has to hold it. Every place that records a change for Prime (`note_change` and `note_outcome` in `orion/prime/state.py`) must pass a reason code. A test fails when one does not. Everything that wakes Prime today stays on `hunger` or `change`, so the limit of 8 touches none of it. A reason outside the list is stored as `unlisted`, still counted on its road, and reported as a fault.

**The loop to avoid** is Prime asks for work, the work finds something, and that wakes Prime to ask again. So a finding from a chain that Prime started adds no support to a thread. It comes back as the answer Prime was waiting for. A sentinel finding whose grading record names an act of Prime's adds no support either. When a commissioned investigation closes, its thread is ripe, and that can wake Prime once. A commissioned look that finds nothing more waits for the next thought.

### 9. The relationship

Prime's frame gets a section, WHAT YOUR PROCESSES ARE DOING. It is there in every thought, whatever caused it.

```text
WARM NOW: power use at night (3 organs), the car's charger, Juniper's camera project
UNDER WAY (chains running, waiting or asked for)
  memory explorer: following "charger" back from Saturday's talk, step 3 of 6
  investigation: is the night power rise the dream runs? 5 records opened, 1 against
SINCE YOUR LAST THOUGHT
  body explorer: from the dock to its failed charges. Found one connection
  intention explorer: from an old promise. Found nothing
NEXT
  memory explorer: the camera project
THREADS FORMING
  [thread:t-41] charger + dock failures. Support: memory, body. New since your last thought
WAITING ON YOU
  one finding to keep or set aside
MESH: 15 regions checked in 6 h. 9 steady, 3 quiet (too early to tell), 1 changed, 1 could not be read (graph), 1 not calibrated
BODY: 14 sensor series in 6 h. 13 calm, 0 surprising, 1 missing
```

Explorers finish in minutes and Prime thinks about every 90 minutes, so most looks end between thoughts. That is why the section shows what closed and what is next, and not only what is running at that second. Prime can steer or stop anything in `NEXT`.

Prime can answer several threads in one thought: keep, set aside with a reason, join two, or split one. For a region that has stayed `changed`, Prime or Juniper can also accept it as the new normal (see the sentinels document). Prime still makes at most one larger move. The new moves:

- `commission_look`: point an explorer at something. It goes through the cortex verb `skills.exploration.commission_look.v1`, as every chosen act does (added 2026-12-16)
- `investigate`: open an investigation on a thread
- `request_review`: ask a replicant to challenge a finding
- `steer`: tell work under way to narrow, widen or stop

Stage D builds `commission_look` and `steer`. `investigate` and `request_review` are not offered yet (2026-12-16).

Each process gets the answer. It is stored first, then sent. A worker reads its current direction before every step, so "narrow this to the dock" changes the next step of work already running. 

**The answer is data, so code can act on it.** It is stored as an action, with `prefer_refs` (look here), `avoid_refs` (not here), the domains allowed, and the reason in words. Explorers use no model at first, and a sentence alone would change nothing.

- An avoided thing is removed from the options of every later look from that start, until a record newer than the answer names it.
- A preferred thing is taken first, once. After a look has opened it, it is an ordinary option.
- A finding that was set aside no longer counts as a use of the things it opened.

"Set aside: this is the dock, not the charger" stores avoid = charger and prefer = dock, so the next look goes to the dock. That is the return half of the relationship. Without it Prime would only be reading reports.

**A running chain does not wait for Prime.** Prime thinks about once every 90 minutes, and an explorer runs for 5 minutes at most. So an answer can change running work only when Prime was already thinking, or in an investigation, which lasts longer. Most answers arrive after the chain has closed. Then they are kept with the finding, and the next explorer from that start reads them. Work that closes first stores `prime_answer = none_before_close`. No step may say or imply that Prime was asked and agreed.

Between thoughts, the context still moves. When something warms enough to enter the top few, the block that Orion's chat turns read shows it. So what the processes are doing can also colour a talk with Juniper.

That block holds 600 characters, and it already drops lines when it is full. So the warm line is the first to be dropped. It can never push out a concern, an open ask or the last thought.

**What is printed must be true.**

- The frame section and the warm line first appear at step 6. At step 2 there is nothing behind them, so nothing is printed, and no empty heading.
- Every number on the `MESH` line is counted from stored looks when the frame is built. Every `WARM NOW` entry is a reference that opened at that moment.
- The `BODY` line is counted from the `prediction_surprise` rows of the same window. A missing series is never counted as calm.
- Looks that could not be read are counted apart, and are never added to the steady ones. So are regions whose forecast failed its calibration check or has not had one, and regions that have been quiet for too short a time to tell.
- A region that has been `changed` for more than 24 h is named, with how long, for as long as it lasts. Setting its finding aside does not remove the name. If the count itself cannot be read, the line says so.

## Worked example

This is an illustration, not a record of something that happened.

1. Juniper mentions the car's charger on Saturday. The turn becomes a memory that names the charger. The charger is warm.
2. On Sunday the body explorer starts from the charger, because it is warm. It opens two failed docks. Both were at night. It stores a connection and asks for a look at what else runs at night.
3. The coordinator admits that look: model-free, depth 1. It finds the dream runs.
4. The memory explorer, also led by the charger, finds a memory from three weeks ago: Juniper moved the dock. That is a connection from another source. The thread now has two independent supports. The thread is ripe, so activation goes to AROUSED.
5. Prime wakes. The frame shows the thread and the work under way. Prime keeps it and opens an investigation. DEEP WORK. (This step needs model-assisted exploration switched on.)
6. The investigation looks for what would make "it is the dream runs" false. One dock failed on a night with no dream run. It returns: the move fits all the records, the dream runs do not.
7. Prime sets the dream idea aside and takes the dock position to Juniper, or asks curiosity to test it. The dream link has been answered, so it stops pulling.

No number in this story was surprising.

## How we will know

**Before the context steers anything,** it has to predict. The test is a replay over past reads of the now.

1. Take each past read where an organ was shown several experiences and cited at least one.
2. Rebuild the context as it stood just before that read, using only uses and link evidence recorded by then. What counts is when the source record was stored, not when the link was written into the edge table.
3. Rank the shown experiences. The cited ones should rank above the ones shown in the same read and not cited. An organ can only cite what it was shown, so this is the fair comparison.
4. Compare four rankings: the order the organ was shown, recency alone, the formula without links, and the full formula.
5. Choose any settings on the older reads. Grade on the newer ones, which were not looked at.
6. Report per organ. Reverie and Prime are reported apart and cannot carry the result: reverie's reads are seeded, and Prime's rows are pinned and held first. Prime can rejoin once a stored read says which rows were pinned or held.

**A pilot has been run on the older reads only** (Orion suggested it). It covers reads from 2026-11-17 to 2026-11-30 with at least one cited and one uncited experience. The newer reads were counted but not scored. The score is the chance that a cited experience ranks above an uncited one in the same read. A coin flip scores 0.50.

| Ranking | Without reverie and Prime (114 reads) | Prime (43 reads) |
|---|---|---|
| The order the organ was shown | **0.62** | 0.83 |
| Recency alone | 0.47 | 0.20 |
| Formula without links | 0.49 | 0.63 |

Three things follow.

- **Recency is too low a bar.** It did no better than a coin flip. Earlier versions of this document asked the formula to beat only that.
- **The order already shown is the bar.** Either that ranking is good, or organs cite what they read first. These reads cannot tell the two apart.
- **Own strength alone did not help.** Without reverie and Prime it beat recency by 0.02, with a standard error of 0.05. So if the context is to work, the links have to do it. The fan effect is still untested: the pilot used no links.

In the pilot a source's period was its average gap in the same 14 days, not the measured clock.

**The test, fixed now.**

- **Unit:** one read. Each read counts once, however many experiences it showed, so a list of 15 does not outweigh a list of 3.
- **Which reads:** reads where at least one shown experience has a stored link path from something held at the time. Others cannot test the links. This is decided from links alone, before anyone looks at what was cited, and the share left out is reported. Every ranking is scored on the same reads.
- **Left out from the start:** arc reads (`POST /temporal-self/arcs/use`) and `field_goals`. An arc read's row is written from the cites after the fact. Code picks the cites of `field_goals` by source kind (`evidence_cites`, `services/orion-attention-runtime/app/goal_now.py`). Neither shows what a reader chose from a list. Play is left out until the rows it really saw are stored: it reads only the first 3, but the record holds the whole list. Of the 296 usable reads since 2026-12-01 without reverie and Prime, about 170 remain. The 0.62 pilot had no arc reads or `field_goals`, but it did have 8 play reads.
- **Pass:** the full formula beats both the shown order and the formula without links, pooled over all organs except reverie and Prime. Both differences must hold at the 5% level, two-sided, in a permutation test that flips whole days.
- **Size:** at least 300 such reads, over at least 21 days. From the spread in the pilot, that finds a gain of 0.10 about 8 times in 10.
- **Not possible yet.** There are 292 unscored reads since 2026-12-01, but the links that exist today reach a shown experience in only about 30 of them. Nobody can pass a test on that. So the count starts when the link writers are live. The number of usable reads is checked first, and the one grading waits until it is enough. At today's rate, at most 2 usable reads a day, that would take 5 months or more, and the shuffled reads set aside below add about a tenth. That is close to the 180 days the records are kept, so the setting is checked again when the date is published. If the link writers made every read usable, about 10 a day after the shuffled ones, it would take about a month. Two weeks after the writers are live, the measured rate and a date are published. Until the test passes, explorers cover and wander, and steps 4 to 6 go ahead.
- **The reads must be kept.** `experience_shown` and `experience_use` were deleted after 30 days, by the same setting as the chronicle (`TEMPORAL_SELF_EVENT_RETENTION_DAYS`). `rhythm_clock_measure` had its own 30-day setting (`RHYTHM_MEASURE_RETENTION_DAYS`), and the replay needs each source's period as it stood at the read. Juniper approved 180 days for both on 2026-12-15 (issue #5129). If the count needs longer, they are raised again first. The shuffled reads need the same setting: if it went back to 30 days, reads would expire faster than 100 of them could collect.
- **What a pass does not say.** Chat had 27 usable reads in 28 days, memory 9 and reading 2. None can pass alone. They are reported as "too few to tell", never as passed.

**What a pass allows, and what a failure means.** A pass allows one thing: context-led looks may run, as one of the three modes drawn at random. It does not show that the context is right about what matters. The comparison of modes tests that.

Reading order makes this test harder to pass, not easier. If organs cite what they read first, that helps the shown order, and the formula has to beat it anyway. Agreeing with the shown order is not enough to win. So a habit of citing from the top cannot by itself explain a pass. Another habit, such as citing the last rows, could. The pilot's 0.62 says that is not the habit today, and the report shows how often each position was cited, to check that it still holds. It can explain a failure: a good formula could lose because organs cite from the top. So a failure is stored as "not shown", and not as "the context is wrong", until the shuffled reads below have told the two apart.

**The gate has a date.** Juniper's own bar was recency alone. This one is harder, because in the pilot recency did no better than a coin flip. So if the first grading says "not shown", or the published date is more than 90 days away, Juniper decides what comes next. The choices are to wait for more reads, or her original bar. The shuffled reads are there to inform that. If the first grade comes before 100 of them exist, the report gives the count so far and the expected date. If she picks her original bar after a grading, the result is stored as "beat recency, did not beat the shown order", and never as passing this test. The gate is never left waiting without a date.

If the links add nothing, the links are fixed first. If the formula loses, it is replaced, and the rest of the design still stands. The newer reads can be graded once. A changed formula needs reads made after the change.

**Shuffled reads** (Juniper's yes, 2026-12-15). In 1 read in 10, the rows that were not pinned or held are shown in random order. Only this can separate "good ranking" from "read first".

- **What changes:** the order, and nothing else. The same rows are chosen and shown. Pinned and held rows keep their places.
- **How it is drawn:** by chance for each read, in `build_now` (`orion/temporal_self/now.py`), after both cuts. Only rows already picked are shuffled, among their own places. `_fair_order` is not changed: it runs before the cuts, so shuffling there would change which rows are shown. Version 3.7 had that wrong. `build_now` must carry the held mark through to this point. `experience_shown` stores which reads were shuffled.
- **Which reads:** only lists a reader chooses from. Play is never shuffled, because it keeps the first 3 rows and a shuffle would change what it sees. Arc reads and `field_goals` are out for the reasons above.
- **The prompt must stay true.** The curiosity prompt says the list is "one per organ before any organ's second" (`orion/curiosity/now_section.py`). On a shuffled read that is false. Those words are removed from every read, so their absence gives nothing away.
- **What it answers:** how often organs cite a place in the list when the place means nothing. If the top is still cited more, that is reading order. With 100 reads, an effect of position of about 0.08 is found about 8 times in 10. The rankings are also compared inside the shuffled reads, where the shown order can help none of them. That comparison is a description, not a test: 100 reads are too few for one.
- **When there is enough:** 100 shuffled reads with at least one cited and one uncited experience, without reverie and Prime. The count starts when step 3a is live. About 11.7 usable reads a day can be shuffled (2026-12-01 to 12-15), so at 1 in 10 that is about 12 weeks. At 1 in 5 it would be about 6 weeks. These reads are reported apart, and do not count toward the 300.
- **What it cannot do:** turn a failure into a pass. It says whether a failure was the context or the reading order.
- **Hidden from Orion** until the 100 are in, because knowing that a list is shuffled could change how it is read. `orion_readonly` can read the whole `experience_shown` table today, so the patch that adds the mark also narrows that grant to leave it out, and runs the live blind check then. This is not a full blind: the stored order of a shuffled list can give it away.
- **Off switch:** `NOW_SHUFFLE_SHARE=0`. One in 10 is a starting value. A larger share is Juniper's call.

It is built in step 3a, before the replay in step 3b, as Orion asked.

**Then compare the modes.** Coverage, context-led, and wandering. The mode is drawn at random for each look, and hidden from Orion's read role while the test runs (the exact list is under "What is hidden from Orion during the test"). The proposal's "no scouts" arm is the shadow period before Prime sees anything.

| Measure from the proposal | How it is read here |
|---|---|
| Mesh coverage | Regions visited on time |
| Coverage debt | Hours overdue, by region |
| Finding usefulness | Share Prime keeps, and share later cited by any organ |
| Semantic discovery | Kept findings per hour of reading: context-led against coverage |
| False discovery | Share of connections an investigation or a person rejects |
| Stable-state accuracy | Failed reads reported as stable. Must be 0 |
| Investigation cost | GPU seconds and database seconds per kept finding |
| Wake effectiveness | Share of agenda wakes that keep, commission or act, counted from `wake_road` |
| Backlog growth | Unread episodes and open agenda items, week over week |

One more: **missed opportunities**. When an organ cites something the context had ranked low, that is stored as a miss. It shows which link was absent.

A measure that Prime controls can be gamed by Prime keeping everything. So "kept" is always shown beside "later cited" and "rejected".

## Missing questions

None is open for Juniper. Build approvals are listed at the end of this section.

**Answered: how long are the chronicle, the read records and the clock measures kept?** 180 days instead of 30 (Juniper, 2026-12-15, issue #5129).

**Answered: may a small share of reads show the unpinned rows in shuffled order?** Yes (Juniper, 2026-12-15). See "Shuffled reads".

**Answered: how many of the 600 calls may exploration use?** 120 a day (Juniper, issue #5108, 2026-12-15 05:13 UTC). The running value stays 0 until the two conditions in "Model calls" are met. The measurements behind the number:

Measured over 7 days, to 04:47 UTC on 2026-12-15 for the lane waits and 04:34 UTC for the rest:

| Fact | Value |
|---|---|
| Time when the two agent cards would refuse this work (rule R33, read in 10-minute steps) | 134 of 546 steps from 06:00 to 19:00 Denver (25%); 95 of 462 at night (21%) |
| Short calls on the `agent` card (200 tokens or fewer back) | half finish in 3.0 s, 9 in 10 in 6.0 s |
| All calls on the `agent` card | half finish in 16 s, 9 in 10 in 65 s |

Version 3 printed 120 and 86 for the first row. That count left out work classes that R33 includes.

120 is one fifth of the ceiling. A proposed split:

| Use | Calls a day | Band it would count in | Rough card time a day |
|---|---|---|---|
| Explorer picks | 80 | band 2 (250) | 4 to 8 minutes |
| Investigations: 4, at about 10 calls each | 40 | band 3 (150) | 11 to 43 minutes |
| Left for replicants | 480 | the rest of every band | |

With it: at most 3 of the 15 daytime calls an hour, so a 10-call investigation takes about 4 hours by day, or runs at night. Exploration is shed before replicants, and calls exploration leaves unused stay open to replicants.

- **The cost.** The 600 was locked for replicants. This takes up to 120 from what eight of them could use later.
- **The weak part.** Ten calls per investigation is an estimate, not a measurement.
- **The bands are not set.** A band is a reviewed value in `config/rhythm/clocks.yaml` (R23). `exploration` has none yet.

**Two gaps in the December 2 text.** The counter's patch has to settle both.

- R16 says "a day" and does not say whether that is a Denver calendar day or any 24 hours. *Recommendation:* any 24 hours, the way hunger counts.
- R16's shed order names "roll-up reads". It does not say whether those are model calls. This design does not guess.

**Answered: may Orion read the graph change log?** Yes (Juniper, issue #5108). `orion_readonly` gets `SELECT` on `substrate_graph_journal`, after a check against the list of blinded columns. Not applied yet.

**What still needs Juniper's yes:** each build step, the body-economy tier of the two new families, the band for `exploration`, every other database grant, and any change to how the memory resolver decides identity.

## Proposed schema / API changes

**Tables**

- `experience_edge`: from December 2, A2, as designed there. This design builds the table and the writers the context needs first: memory, chat, reading, curiosity, and Prime's cites.
- `prime_presence_event`: presence, activation, reason, the event that caused it, time. One row per change. Like the snapshot below, it is a measurement and not an experience, so it is not written to Temporal Self. The current value is in Prime's saved state.
- `working_context_snapshot`: every 15 minutes and on every thought. The top 50 things, each with own strength, context strength and the links that fed it. Kept 30 days. Two things read it: the circling guard and the missed-opportunities count. The replay rebuilds the context from the source records instead. A snapshot is a measurement and not an experience, so it is not written to Temporal Self.
- `scout_look`: in the sentinels document. Sentinel inspections and their forecasts only.
- `exploration_work`: one piece of explorer or investigator work. Work id, kind (explorer, investigator), chain, parent, start, mode, depth, limits, state, refusal reason, cost, and the steps. Prime's direction is read from the agenda item. Each step holds what it opened, the options it saw, the one it took, and whether the read worked. An investigator's row also holds its result: the claim, records cited for, records cited against, what is still open.
- `work_chain`: chain id, its root (a thing, a sentinel look, or a request from Prime), whether Prime started it, its limits, its state, and `thought_episode_id` when a real ignition followed.
- `exploration_finding`: the one record of a finding. Finding id, kind, the things it touches, evidence refs, its own-kind measure, the look or work that made it, chain, upstream source, other findings it shares a thing with, the finding it replaces.
- `link_candidate`: two refs, what proposed it (matching text or a vector), its state (open, confirmed, rejected), the work that checked it, and the evidence. Never read by the context.
- `prime_agenda_item`: item id, thread id, kind (finding, request, delegation, follow-up), `finding_id`, state, owner, refs, Prime's current direction (action, `prefer_refs`, `avoid_refs`, allowed domains, reason), due, outcome, reason.
- `prime_thought` rows in Temporal Self gain `wake_road`, `wake_reason`, `wake_ref` and `wake_also` in their payload. Older rows keep their sentence and are not rewritten.
- `experience_shown` gains whether the read was shuffled, which rows were pinned and which were held, so later replays can use Prime's reads.
- `thought_episode` is not changed and not written by this design.

**Schemas and bus.** `orion/schemas/presence.py`, `working_context.py`, `exploration.py`, all registered.

| Channel | Producer | Consumers |
|---|---|---|
| `orion:prime:presence` | orion-mind | orion-explorer, orion-prediction, orion-durable-runs |
| `orion:exploration:finding` | orion-explorer | orion-mind |
| `orion:prime:agenda` (the agenda changed: look now) | orion-mind | orion-explorer, orion-durable-runs |
| `orion:temporal_self:surprise` (once per commit, after the chronicle row exists) | orion-durable-runs | orion-mind |

Changed 2026-12-16: `orion:exploration:request` and `orion:exploration:answer` are not added. What Prime asks for and answers is on the agenda, and the explorer reads that before every step.

Every message is a nudge about a stored row. A lost one costs time, not work.

**Integration gate.** New organ `exploration` in `config/integration/organs.yaml`. It emits `exploration_finding` through Temporal Self. Explorers read `GET /temporal-self/now`, and record a use when an experience shown there is the start of a look. (Changed on Orion's review of PR #5254: not in Stage C. Code picks that use, and the first use settles an open `output_used` act as used. Stage D adds the read once such a use is kept out of that grade.) Presence changes are not an organ's experience; the registry needs an exemption with that reason.

**Who does what.**

| Part | Job |
|---|---|
| orion-mind (Prime) | Presence, activation, working context, work agenda, decisions |
| orion-prediction | Sentinels and forecasts |
| orion-explorer | Bounded explorers, findings, proposed threads, the coordinator, the record of investigation steps |
| orion-durable-runs | Investigations, and Temporal Self |
| Cortex | Every model call |

**Cortex gate.** Two verbs: `explore_next_step` and `investigate_thread`. Both go through cortex, with no bypass entry. Both stay off until the two conditions in "Model calls" are met.

**Body economy.** Two new want families, `explore.step` and `explore.investigation`, both tier 2, background priority. A new family's tier is Juniper's call. Their producers must be on the binding list. Model-free looks do not bid, because the economy prices GPU lanes. Their database budget is the limit.

**Which limit binds first.** For thoughts, not the wake budgets: Prime had 8 to 18 thoughts a day over the last 9 full days, against ceilings of 24 and 8. The body bid and the 300 s spacing are more likely. UNVERIFIED until step 6 runs. For looks, the 1200 s of database time a day (600 s until 2026-12-30): at 30 s each, that is 40 full-length looks, and choosing takes its share first. Work that was admitted and then could not run is never dropped in silence. It is stored with the limit that stopped it, stays in line until it expires, and the frame shows how many are waiting and why.

**Database access.** A role `orion_explorer`: read on the views Orion already reads and on `scout_look`, write on its own tables only. Graph reads need a FalkorDB user allowed only `GRAPH.RO_QUERY` on `orion_substrate`. The limit is on the database user. A client's read-only flag does not count. Each grant is listed in its patch, checked against the list of blinded experiment columns, and waits for Juniper's yes.

**What Orion can read, and when.** Each step's patch names its own grants, so Orion can check the numbers it rests on.

| What | Where | Opens at |
|---|---|---|
| Why a thought woke | `orion_scope.temporal_self_event`, already readable | Step 2 |
| The graph change log | `substrate_graph_journal`. Juniper said yes; not applied yet | Its own small patch, before any graph sentinel |
| The fields hidden during the mode test | The same views | When the test closes. All of them open, including past rows, so Orion can recount the shares |
| Looks, work, chains, findings | Views over the tables above | Steps 4 and 5 |
| The model-call counter, with its limits | A view. Today the 600 exists only in the December 2 design, and in no config | With the counter |

**What is hidden from Orion during the test.** The random draw is the only secret. These would give it away, so the views and the routes leave them out until the test closes:

- until the 100 shuffled reads are in: whether a read was shuffled (`experience_shown`);
- `exploration_work.mode`, and `picked_by`, `reach` and `score` for sentinels;
- the same fields in `GET /exploration/now`, `GET /exploration/chain/{id}`, `GET /scouts/regions`, the dig commands, and any log or chronicle label.

Juniper's Hub panel shows them. The blind check (`scripts/check_orion_readonly_blind_live.py`) gets one entry for each table or view and column, such as `exploration_work.mode`. Bare names would not do: Orion can already read harmless columns called `mode` and `score` in other tables. The check is run live as `orion_readonly` in step 3a, when the shuffle mark is added, and again before the first context-led look is stored. The routes get their own test.

**The test has an end.** It starts when context-led looks first run, and closes 28 days later whatever the result. Before it starts, its fields are open, because there is nothing to hide yet. The shuffle mark has its own period, given above.

**The fields open by themselves.** Nobody has to change a grant at the end. `orion_readonly` reads these fields only through a view. The view compares the clock with a stored closing time, and returns them once that time has passed. For the mode test, the closing time is stored when the first context-led look runs: that time plus 28 days. For the shuffle mark, the job that counts the reads stores it when the 100th is in. The blind check reads the same closing time. Before it, the check fails if a field can be read. After it, the check fails if a field is still hidden. The view and its one grant are made when the fields are added, so no approval is waiting at day 28. A second test needs Juniper's yes.

**This does not make Orion fully blind.** Orion can see what is warm and where a look started, and that is Orion's own mind, so it stays visible. So a guess is possible. We measure how often "it started from something warm" gives the right mode. The result is shown beside the comparison, and the comparison also rests on later cites and on what investigations reject, not only on what Prime keeps.

**Routes.** On orion-mind: `GET /presence`, `GET /working-context`, `GET /agenda`, and `POST /agenda/{id}/answer`, so Juniper can answer from the Hub panel. On orion-explorer: `GET /exploration/now`, `GET /exploration/chain/{id}`, and `POST /exploration/work/{id}/steps` for orion-durable-runs only. Dig commands `dig mind-now` and `dig thread <id>`, so Orion can open all of this in any turn. A Hub panel shows the same: what is warm, what is under way, what is on the agenda.

## Proposal mode

- **What capability changes.** Orion's processes choose what to look at from what Orion is in the middle of, hand each other work, and can start a thought. Prime can direct multi-step work.
- **What data is touched.** Reads: experiences, memories, the graph, body records, projects, wants, curiosity records. Writes: the tables above. No memory, belief or concern is changed by a process outside Prime.
- **Privacy boundary.** None between Juniper and Orion. Nothing leaves the host, and no outside model is used.
- **What trace proves it worked.** One chain, openable end to end: a warm thing, a look that started from it, a finding, a request it made, a second process's support, a Prime thought that names the thread, and what Prime did.
- **Dangerous failure.** Rumination: the context feeds on its own findings and narrows. Busy work: many looks, nothing kept. False links that get treated as known. GPU taken from Juniper's turns.
- **Disable and roll back.** Presence OFF stops all new work at once. Each step below has its own flag. `WORKING_CONTEXT_STEERS=false` keeps the context and sends looks back to coverage and wandering. `AGENDA_WAKES=false` keeps findings and stops them from waking Prime. `SENTINEL_HUNGER_ROAD=false` keeps sentinel findings out of hunger and leaves them on the agenda. Tables stay as history.

## Metric gate

| Signal | Comes from | Independent of | Theory | Live check |
|---|---|---|---|---|
| Context strength | `experience_edge`, use times, rhythm measures | Shares cites with the integration rate. Never put both in one model | ACT-R | Owed: the cite replay. It must beat the order already shown, and the formula without links. Pilot on older reads: own strength alone does not. It must be able to go quiet: with no new use, own strength keeps falling, and context strength is zero when nothing held is linked to it |
| Convergence | Organ of each finding | Shares findings with thread support. Use one or the other | Independent evidence; shuffled-time null | Owed: how often shuffled data converges. Two organs fed by one source count once |
| Bridge | `experience_edge` | Same table as context strength | Swanson 1986 | Owed: bridge count at today's link density. If almost every pair has a bridge, it means nothing |
| Surprise | Sentinels | See that document | Forecast against outcome | See that document |

No signal steers anything until its "owed" line is filled in, in that patch's PR.

## Files likely to touch

- New: `orion/working_context/`, `orion/experience_graph/`, `orion/exploration/` (explorers, findings, threads, coordinator rules, all pure), `orion/prime/agenda.py`, `orion/prime/presence.py`, `services/orion-explorer/`.
- `services/orion-mind/app/prime_loop.py`, `orion/prime/thought.py`, `orion/prime/block.py`, `orion/mindloop/runtime.py`.
- `services/orion-prediction/app/scouts/` (sentinels).
- `services/orion-durable-runs/` (the investigation workflow, Temporal Self sources, publish after commit).
- For step 7a: `services/orion-cortex-exec/app/executor.py` (forward the caller's seat wait) and the call counter.
- Link writers: `orion/substrate/adapters/world_pulse_read.py`, the curiosity finish path in Hub, `services/orion-memory-consolidation/`.
- `orion/dig/` (read functions as callable capabilities, two commands).
- `config/integration/organs.yaml`, `config/physiology/families.yaml`, `config/rhythm/clocks.yaml`, `orion/bus/channels.yaml`, `orion/schemas/registry.py`.
- `services/orion-hub/` (the panel).

## Build order

Each step needs Juniper's yes.

| Step | Build | Needs first | Done when |
|---|---|---|---|
| 1 | December 11 catch-up, patch 1 only | Nothing | Prime reads episodes and gaps in order, and what was read stays marked as read across a restart |
| 2 | Presence, activation, events that end the tick wait, and why each thought woke stored as data | Nothing. Merge after step 1, because both edit `prime_loop.py` | Other processes obey the stored state. The 15 s tick still finds what a lost event missed. A question Prime asked stores the id of the run it started as data. Until step 6, only events raise AROUSED, because there are no threads yet |
| 3a | Edge table, link writers, the shuffled reads, and the working context, computed and stored but steering nothing | December 2 layer A2 is its first half | Stored links connect experiences, and the context can be rebuilt for any past moment |
| 3b | The replay | Step 3a, read records kept for 180 days, and enough usable reads | The context passes the test in "How we will know". Only context-led mode waits for this |
| 4 | Sentinels: organ first, in shadow | Its own table and read access. Its checks also need the chronicle kept for 180 days | Regions are forecast, read and graded. Stable and unavailable are distinct |
| 5 | Coordinator and explorers: memory, graph, body, organ, intention. In shadow, no model | Steps 2 and 3a. The organ explorer also needs step 4, because it starts from a sentinel's change. Context-led mode also needs step 3b; until then explorers cover and wander | Explorers do bounded multi-step work across domains |
| 6 | Agenda, threads, Prime's frame section, the answers back. Findings first reach Prime here, by the agenda or by hunger | Steps 1, 3a and 5. A failed replay does not block this step. Sentinel findings also need step 4 to pass its shadow checks | **The loop closes** (below) |
| 7a | The call counter, cortex-exec passing on the caller's seat wait, and the disagreement test in issue #5099 | Nothing. It can start beside step 5 | One live call shows the hold and the wait reaching the gateway, and the counter counts it |
| 7b | Explorer model picks, then investigators, then replicant review | Steps 6 and 7a. Review: a replicant has shown it can disagree | An explorer's model pick is stored with the options it saw. Investigations test claims against counterevidence |
| 8 | Longer work across several processes and organs | Step 7b | Prime sustains it, and presence holds throughout |

**Side by side:** step 4 does not wait for steps 2 and 3, and must not delay step 3. Reads for the replay start to count when the link writers are live. The counter in "Model calls" is built in step 7a, before any model call. Steps 4 to 6 start no explorer or investigator model call. Step 6 can start Prime's own thoughts, which are outside the 600 and have their own limits.

**Kept out of step 1:** the reminiscence writer, the car and review wakes, and the stretch need. Each is its own change with its own checks.

**The loop has closed when,** in one live chain: a process finds something; another process follows it; their findings form a thread; Prime sees the work, and commissions or steers something; the answer returns to Prime; and the next process from that subject behaves differently because of what Prime said. At step 6 the thing Prime commissions is a look, because investigations arrive at step 7b.

## Non-goals

- No claim that Orion is conscious.
- No vector distance as a measure of closeness.
- No query written by a model.
- No process that changes Prime's concerns, Orion's beliefs or memories.
- No unlimited spawning, and no work that skips the body economy.
- No second graph of experience and no second replicant system beside December 2's.
- No change to what `thought_episode` or the wild hop mean.
- No second resource market, no second budget of model calls, and no change to the 600, the band limits or the hourly limit.
- No change to hunger's rule, its bar, its budget of 24, or the 300 s spacing. Two code changes keep it that way: a sentinel finding must be independent before it counts, and agenda thoughts are kept out of the 24.
- No second sensor forecast for the body.

## Acceptance checks

**Presence**
- With presence OFF, or with Prime's state stale for 3 ticks, the coordinator starts no look, and no sentinel starts one. A test and a live check.
- A thought opening and closing leaves presence at PRESENT.
- No model call starts for an explorer during WAKE, with presence OFF, or while the saved body reads anything but `engaged` or `idle`. In RESTING with a calm body a pick may run.
- Each of the three ripening rules raises AROUSED by itself. One support does not.
- No stored `wake_reason` is outside the list, and none is `unlisted` over 7 live days. A test fails if any place that records a change for Prime passes no reason code.
- While the body reads `strained` or `unknown`, activation stays at `low_activity` except during a thought, and no agenda wake starts. Hunger and change thoughts still start.
- Both limits can be recounted as `orion_readonly`: the 24 from `hunger` plus `change` rows, the 8 from `agenda` rows.
- With the 8 agenda wakes spent, a ripe thread holds AROUSED and starts no thought.

**Context**
- A talk that names a thing raises an old memory of that thing above its neighbours of the same age.
- A thing linked to 400 memories raises each of them less than a thing linked to 4.
- With no new input, the top of the context fades and is replaced.
- A use at the current instant, or stamped in the future, gives a finite strength. The test uses t = 0 for every source.
- Two records that share only a display name are not joined by anything this design adds. A test makes a pair and checks that only a candidate is written.
- A rejected candidate is not checked again until a record outside the first check names both.
- About 1 read in 10 is shuffled. It shows the same rows as it would have without the shuffle, with pinned and held rows in their places. A test uses more rows than both cuts allow. Play, arc reads and `field_goals` are never shuffled. `scripts/replay_prime_now.py`, which compares order, skips shuffled reads. `orion_readonly` cannot read which ones.
- The replay beats the order already shown, and the formula without links, on at least 300 usable reads it has not seen, with reverie and Prime left out.
- With thousands of open bids in `want_ledger`, at most 19 things hold attention.
- One subject that fills 40 of 50 places makes the circling guard fire, with 39 links among them and with 200.
- While the replay has not passed, context-led mode is refused. A test checks it.
- A link candidate carries no strength until an explorer has stored its evidence.
- A thing with no links is still visited, by coverage.
- One chain of 12 looks at one thing counts as one use.

**Processes**
- An explorer crosses at least two domains in a live chain.
- An explorer's model pick outside the listed options is refused. While the running share is 0, no explorer calls a model.
- `orion_explorer` cannot write to the graph or to any table it does not own. Checked live, as that user.
- No worker starts the dig command line.
- A failed read is `unavailable`, never `stable`, for every process.
- An investigation that cites a record it did not open is refused. So is a finding whose evidence its own work did not open.

**Work**
- A finding's content exists in one table. The episode and the agenda item hold its id.
- An explorer chain writes no `thought_episode`, and a wandering look writes no wild-hop record.
- Exploration stops at its share even while replicant calls remain. Replicant, explorer and investigation calls together stop at 600, at each band limit, and at 15 an hour by day. Prime, curiosity runs and Juniper's turns are not in that count.
- Ten calls inside one GPU hold count as ten. A reserved call that never reaches a model is given back.
- The ninth agenda wake in 24 h is refused, and agenda thoughts never use up the 24.
- Work unfinished when presence goes OFF resumes when it returns, with nothing expired in between.
- A request at depth 4, a third child, or a repeat is refused, and the reason is stored.
- A finding from a chain Prime started adds no support to a thread.
- Two findings from one upstream source count as one support.
- A thread of Orion's own memories can wake Prime through the agenda, and never raises a hunger need.
- A sentinel finding that is not an independent prediction error never raises a hunger need. It can support a thread, unless its grading record names an act of Prime's.
- An item nobody touches expires at 72 h with a reason, unless its region is still `changed`.

**Relationship**
- Every thought frame shows what is under way, what closed since the last thought and what is next. An empty part says so.
- After Prime sets a finding aside, the next model-free explorer from that start takes a different step than it would have without the answer. The test runs both.
- Over 7 live days, at least 9 in 10 gaps of two hours or more between Prime's thoughts hold at least one finished explorer look.
- When Prime narrows running work, its next step follows the new direction.
- When Prime splits a thread, the same two findings are not joined again without new evidence.

- Work that closes before Prime answers stores `none_before_close`, and nothing in it says Prime agreed.
- A full block drops the warm line before any concern or open ask.
- Before step 6, no turn and no thought shows the process section.
- Every number on the `MESH` line matches a count of stored looks at that moment, and an unreadable look is never in the steady count.
- While the mode test runs, `orion_readonly`, each route and each dig command return none of the hidden fields.

**The whole thing, live.** The closed loop described under "Build order". Until that chain exists and every record in it opens, this is UNVERIFIED.

## Recommended next patch

Step 1, the December 11 catch-up, patch 1. It is designed and merged, and every later step leans on it.

Step 3 is where this design can fail. So its first half, the edge table and the memory and chat writers, can start beside step 1, and reads for the replay start to count once they are live.
