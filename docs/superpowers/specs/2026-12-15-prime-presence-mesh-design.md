# Orion's persistent presence and mesh cognition

Status: DESIGN, version 2. Nothing here is built. Juniper has not approved it yet.
Date: 2026-12-15. Replaces version 1 of this file, which Juniper rejected the same night.

Juniper's words on version 1: "i dont like this at all, you really missed out from my intent."

Version 1 turned the proposal into a monitor that notices odd events and sometimes wakes a model. The proposal is a presence that does not stop between thoughts: processes that keep looking, follow meaning, hand each other work, and stay in a relationship with Prime while they do it.

This design does not say Orion is conscious.

**Four documents, one architecture**

| Document | Its part |
|---|---|
| This one | Presence, working context, explorers, investigators, work agenda |
| `2026-12-11-prime-wake-nod-design.md` (merged, not built) | What happened, in order. Nothing in it changes |
| `2026-12-15-mesh-sentinels-design.md` (new file, from version 1) | The forecasting scouts |
| `2026-12-02-mind-rhythm-topology-and-ignition-design.md` (Juniper locked its open calls 2026-12-06; Layer A1 is built) | The graph of experience, the replicants, the record of a chain of thought |

Version 1 never connected to the December 2 design. That was a real miss. It already holds the edges, the replicants and the chain record that this one needs, so this design uses them and does not build second copies.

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
| 7 | A live semantic working context | P, C | Kept | The centre of this design |
| 8 | Different strength and decay per source | C | Kept, changed how | Decay runs in units of each source's own measured rhythm, not hand-picked half-lives |
| 9 | Context fed by thoughts, curiosity, readings, memories, reminiscence, Temporal Self, attention, wants, graph themes, Juniper | C | Kept | All of them are named as sources. Some have no stored link today; the table in "Feeding it" says which |
| 10 | Semantic similarity as a signal | C | **Changed** | Closeness is activation over stored links. Vectors may propose a link, never act as the distance. Juniper's rule of 2026-12-02. See question 2 |
| 11 | Findings change the context, and the context steers the next look | C | Kept | With a guard against circling one subject |
| 12 | Exploration unrelated to current concerns | P, C | Kept | A fixed share of looks ignores the context |
| 13 | A coverage floor, so no area is forgotten | P | Kept | Every region is visited on a clock whatever its score |
| 14 | The seven-term priority sum | P | **Changed** | Every term survives, but they are not added together. They have different units. See "How a look is chosen" |
| 15 | Sentinels: forecast, read, grade | C | Kept whole | Own document |
| 16 | Explorers that use digs, graph, memory, and cross domains | P, C | Kept | Multi-step, with a budget |
| 17 | Explorers may use a small local model to pick the next step | C | Kept | Through cortex, from a menu that code builds |
| 18 | Investigators: multi-step synthesis | P, C | Kept | Durable runs that Prime commissions |
| 19 | Replicants review findings | P, C | Kept, **switched on later** | The request and the answer are in the design. Switch-on waits for evidence that a replica can disagree (issue #5099) |
| 20 | Bounded follow-up work, with parent ids, depth, cooldown, no repeats | P, C | Kept | The coordinator admits it |
| 21 | Model-free follow-ups start by themselves; substantial work needs Prime | P, C | Kept | Exactly that split |
| 22 | Use the existing body economy | P, C | Kept | No second resource system |
| 23 | Three stores: Temporal Self, scout ledger, work agenda | C | Kept | Three tables with separate jobs |
| 24 | Surprise is one signal among several | C | Kept | Six kinds of finding. None is converted into another's units |
| 25 | Meaningful findings can reach Prime's attention | C | Kept | A road of their own, through the agenda. See question 1 |
| 26 | Several small findings together are worth waking for | P, C | Kept | A "thread" ripens by independent support, not by adding scores |
| 27 | Steady state is reported | P, C | Kept | And `unavailable` is never `stable` |
| 28 | Six result statuses | P | Kept, stored in two fields | What the look found (`changed`, `stable`, `unavailable`, `inconclusive`) and where it stands (`low_relevance`, `needs_attention`). A changed thing can also be low relevance, so one field would lose one of them |
| 29 | Findings carry provenance | P | Kept | Every finding holds the trail of records it opened |
| 30 | Scouts never write Prime's private state | P | Kept | They send evidence and requests |
| 31 | Prime has an ongoing relationship with the processes | C | Kept | Prime sees work in progress, can steer it, and the process sees Prime's answer |
| 32 | More moves for Prime: commission, investigate, ask for review, correlate, ask an organ | C | Kept | The first four are new moves. Organ requests start with the existing regulate move and the act gates |
| 33 | Memory scout | P, C | Kept, starts now | On existing memories. Version 1 deferred it |
| 34 | Graph scout, bounded and multi-step | P, C | Kept | No Cypher written by a model |
| 35 | Body scout | P, C | Kept | Physical events, energy and embodiment. It reads sensor forecasts and does not make them again |
| 36 | Organ scout | P, C | Kept | A sentinel for rates, an explorer for "why" |
| 37 | Intention scout | P | Kept | Promises, projects and wants that nobody has touched |
| 38 | Relationship scout | P | Kept, changed shape | It works on findings from the others, so it is the thread builder plus the investigator |
| 39 | Reading scout | C | Kept, waits for a link writer | A finished reading has no stored link to what it was about |
| 40 | Chronicle scout | P | **Dropped as a separate scout** | The catch-up does its job. The critique says the same |
| 41 | Reuse the dig modules, not the command line | P, C | Kept | Import the query builders |
| 42 | One coordinator, not one mind loop per scanner | P, C | Kept | |
| 43 | Explorers do not live in orion-prediction | C | Kept | A new service. See question 3 |
| 44 | Coverage debt and open questions as hunger needs | P | **Changed** | Coverage debt is the coordinator's duty, not a hunger. Open questions live on the agenda |
| 45 | Scan quality feeds later choices | P | Kept | Prime's answers and later cites are the grade |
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

Read on 2026-12-15 from code and from the live database as `orion_readonly`, unless marked.

**Prime.** A loop in orion-mind (`services/orion-mind/app/prime_loop.py`). It holds at most 3 concerns. It thinks on a pending change or one of four hunger needs, at most 24 hunger wakes in 24 h, at least 300 s apart, and only if the body economy pays. It has one move per thought: ask curiosity, regulate an organ, or take a concern on. The shared loop has a `wake()` that ends the tick wait, and Prime never calls it (`orion/mindloop/runtime.py`). There is an on/off setting and no operating states.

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

**Presence** is OFF or PRESENT. OFF is a switch Juniper holds. When it is OFF, or when Prime has not saved for 3 ticks, the coordinator starts nothing new. Nothing is lost: the context, the agenda and the unread episodes are stored, and Prime catches up when presence returns.

**Activation** says how much is going on inside PRESENT. PRESENT does not end when a thought begins.

| Level | Entered when | What changes |
|---|---|---|
| RESTING | Nothing on the agenda is building | Sentinels run. Explorers do coverage and wandering. No model calls |
| AROUSED | A thread has two supports, or an event Prime listens for arrives | Most looks follow the context. Explorers may ask for model help. The context refreshes on events, not only on the tick |
| WAKE | A thought is open | Findings queue for the frame. No new model work starts, so the thought gets the lane |
| DEEP WORK | Prime has commissioned an investigation and it has not closed | That investigation's requests go first. Prime thinks about it between steps. It ends when the work closes or its deadline passes |

WAKE wins over DEEP WORK while a thought is open. Then it drops back.

This is control. Each level changes which work the coordinator admits and how the next look is picked. The Hub panel and the line in Prime's block are derived from the stored value.

Two names are already taken. The body has its own arousal (`arousal_transition`): when body strain is high, activation may not rise above RESTING, except for a thought Prime is already in. And the rest mode draft of 2026-12-15 uses `resting` for powered-off hosts. So the stored value for our RESTING is `settled`. If circe is off, presence stays PRESENT, model-free work continues, and model work waits.

### 2. The working context

**The science.** This is the declarative memory model in ACT-R (Anderson 1983; Anderson and Lebiere 1998). It answers one question: given what I am doing now, how available is each thing I know? Two parts add up.

- **Own strength.** Each use leaves a trace, and traces fade on a power curve. Many recent uses make a thing strong. One old use leaves a little. Formula: `ln(sum of t^-0.5)`, where t is the time since each use.
- **Strength from context.** The things Orion is holding now share a fixed amount of attention and send it along stored links. A thing with many links passes little to each one. This is the fan effect (Anderson 1974). It is why "Juniper", with 410 memories, does not make everything relevant.

What maps: use, forgetting, held goals, links. What does not map: in ACT-R the output is how fast a person recalls something. Here it is where to look next.

**What is in it.** A thing in the context is a stored reference (`kind:id`): a named thing, a memory, a concern, a question, a reading, a want, a project. It holds no free text of its own, so it can always be opened.

**What holds attention.** Prime's held concerns, open questions, open promises and wants, open agenda threads, and the turn with Juniper if one is running. They do not fade while they are open. They split one fixed amount, so holding ten things makes each one weaker.

**Time runs at each source's own pace.** A chat turn a day old is old. A weekly event a day old is fresh. So t is the time since use divided by that source's measured rhythm (`rhythm_clock_measure`, Layer A1, built). This gives every source its own decay without a hand-picked half-life. It is also rule R1 of the December 2 design. A source with no measured rhythm uses the median of the measured ones, and is marked as such.

**Feeding it.** A source counts only when its link is stored. Nothing guesses.

| Source | Link today | What is owed |
|---|---|---|
| Kept memories, reminiscence seeds | Yes | |
| Talks with Juniper | 48% of turns, after the memory is distilled | A faster link: names already known, matched exactly in the turn |
| Prime's concerns | The concern holds an event ref | Follow it to the thing |
| Reverie questions | `seed_refs` | Nothing new |
| Prime's thoughts | Only the act | Cites become links |
| Wants, projects, promises | Turn and project ids | Names matched exactly |
| Curiosity runs | None | The run writes the beliefs it tested and the records it opened |
| Readings | None | The handoff already lists concepts. Write them as links |
| Attention | An arc or a body node | A link to what the arc is about, where one exists |
| Day dream | Reaches no thing | The memories it names need their named things |
| Graph themes | Clusters exist in the graph | Added when the edge table holds them |

These are the writers the December 2 design already lists under A2. This design is their first live reader.

**One name per thing.** The same subject from two organs must be the same thing. An exact match to a known name joins them. Anything less is only a candidate. Vectors may propose candidates. An explorer then opens both, and a join is stored only with the records that show it. That is how the December 2 design already settles it.

**Findings change it.** A finding counts as a use of the things it opened, and its new links carry strength from then on. So the next look starts somewhere else.

**The guard against circling.** A mind that feeds its findings back to itself can ruminate. Four limits:

1. One chain of work counts as one use of a thing, however many looks it made.
2. A place just visited is held down until its source has had time to change. People do this with their eyes too (inhibition of return, Posner and Cohen 1984).
3. A share of looks ignores the context.
4. We measure how many separate subjects hold the context. If that falls for a week, the guard is not working.

### 3. How a look is chosen

The proposal's sum mixes units. Nats, hops, hours and seconds cannot be added without weights that nobody can check. So each term keeps its meaning and gets its own place.

1. **Coverage debt is a floor.** Any region past its due time goes first. Sentinel regions are due every 24 h.
2. **Then one of three modes is drawn at random, and stored:**
   - context-led: start from a thing in proportion to its strength in the context. This is where semantic affinity, unresolved need and recency live.
   - coverage: start from whatever has waited longest.
   - wandering: start from any thing, at random. This is the wild hop of the December 2 design.
3. **Uncertainty and novelty** steer the sentinels, which know how unsure they are.
4. **Cost** divides the score. Of two equal starts, the cheaper one goes first.
5. **The recent-visit penalty** is guard 2 above.

Shares, context-led / coverage / wandering: RESTING 40/40/20. AROUSED 70/15/15. DEEP WORK: the investigation's own requests first, then 70/15/15 of what is left. These shares are hand-set. They are also the test: the random draw is what lets us compare modes.

### 4. The processes

**Sentinels** ask "is this as I expected?" They forecast, read, grade and record. They use no model. They run in orion-prediction with the other forecasters. Their full design is in the sentinels document.

**Explorers** ask "what is this connected to?" An explorer gets a start and a budget: at most 6 steps, 30 s of database time and 5 minutes of wall time. Each step opens one record or one neighborhood with a read function from the dig kit. Each step returns references, and those are the options for the next step.

By default the next step follows the strongest option per second of read time. That is information scent (Pirolli and Card 1999). When two options are close and activation allows it, a small local model may pick. It chooses from at most 8 options that code lists, or stops. It cannot write a query. At most 3 picks per explorer.

An explorer may cross domains. A memory about power use can lead to the body economy's energy records. That crossing is the point.

| Explorer | Starts with | Follows into | Ready? |
|---|---|---|---|
| Memory | A warm memory or named thing | Older memories of the same thing, reminiscences, days, what was later corrected | Now |
| Graph | A warm node | Up to 3 hops, bounded at each hop; two warm things with no direct link | Now for memory's named things. Wider as A2 writers land |
| Body | A car event, an energy figure, a held-back act | Car outcomes, capacity, GPU waits, sensor surprises already graded, what Orion was doing then | Now |
| Organ | A sentinel's change | What that organ did, what it was waiting for, what changed upstream | Now |
| Intention | A promise, project or want with no recent touch | Its history, what blocks it, related work | Now |
| Reading | A warm concept | Readings that share it | After the reading link writer |

**Relationship work** sits on top, because it needs other processes' findings. Two checks run on every new finding, in code:

- **Bridge.** A links to B, and B links to C, but nothing links A to C. This is how Swanson found real medical links that no paper had stated (1986). Thin bridges count for more than bridges through a hub.
- **Convergence.** Findings or experiences from different organs land on the same thing within a window. It counts only if it is more than time-shuffled data gives.

**Investigators** ask "do these belong together, and would I be wrong?" An investigation is a durable run. It gets a thread: several findings, their trails and one question. It may open up to 12 records with the dig kit. It returns four things: a claim, the records for it, the records against it, and what is still open. It must look for something that would make the claim false before it returns. Code refuses a claim that cites a record the run did not open. "These are not connected" is a good answer.

An investigation differs from a curiosity run. A curiosity run picks its own subject and changes Orion's beliefs. An investigation answers a thread Prime chose, and returns to Prime. It changes nothing else. It can end by proposing a question for curiosity.

**Replicants** are not investigators. A replicant is a viewpoint: the same mind holding one organ's material, as the December 2 design defines. Prime can ask one to support, challenge or refuse a finding. The request and answer are built with the agenda. They are switched on for the curiosity replica when issue #5099 shows it can disagree, and for others as they are built.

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

### 6. Asking for more work

Any process may end with requests: what to look at, why, and which finding it came from. **The coordinator decides.** It is one loop with a bounded worker pool.

| Request | Who admits it | Limits |
|---|---|---|
| A model-free look | The coordinator, by itself | Depth 3 from the first look; 2 children per look; 12 looks per chain |
| An explorer step that asks a model | The coordinator, if the body economy funds it | 3 per explorer. Counted inside the 600 model calls a day Juniper already locked for this kind of work, with the same daytime cap of 15 an hour |
| An investigation | Prime | 1 at a time, 4 a day |
| A replicant review | Prime | 1 open per thread |
| Anything that acts on the world | The existing act gates | Unchanged |

The same start, kind and window is never queued twice. A refused request is stored with its reason, so silence is never mistaken for "nothing was found". All explorers together get 600 s of database time a day.

A chain is the tree of looks, findings and thoughts that grew from one start. The December 2 design already defines that record (`thought_episode`) and how to count it. This design writes to that shape.

### 7. Three stores

| Store | Holds | Does not hold |
|---|---|---|
| Temporal Self | What Orion experienced | Routine looks |
| Scout ledger (`scout_look`) | Every look: why it was picked, what was expected, what was opened, what came back, what it cost | Decisions |
| Work agenda (`prime_agenda_item`) | Findings to consider, work out for dispatch, work under way, follow-ups left open | Copies of memories or findings. It holds their ids |

The agenda is coordination, not memory. Prime's 3 concerns stay as they are: they are what Prime has in mind. A concern can own agenda items. An item can become a concern only when Prime makes it one.

A finding becomes one Temporal Self episode when it joins the agenda. A sentinel surprise about the world is written at once, because hunger reads it there. Thirty looks, of which 27 are stable and 2 unavailable, leave 30 ledger rows and one episode. An item nobody touches for 72 h expires with that reason stored.

### 8. How findings reach Prime

Findings that touch the same things join one **thread**. A thread ripens when one of these is true:

- two or more findings support it from processes that do not share an upstream source;
- it holds a contradiction;
- an investigation on it has finished.

A ripe thread can wake Prime. One unsupported finding cannot; it waits for the next thought. So "none of these warrants a thought alone, but together they do" is a count of independent supports, and no scores are added.

**Two roads, and they stay separate.**

- **Hunger** keeps Juniper's rule from PR #4603: a need starts only from something Orion did not write. Sentinel surprises about the world use it. Nothing changes there.
- **The agenda** is for meaning. A memory, a graph link or Orion's own work may ripen a thread. It has its own budget of 8 wakes a day, beside the 24. The 300 s spacing, Juniper's turns first, and the body bid all still apply. It cannot raise a hunger need.

**The loop to avoid** is Prime asks for work, the work finds something, and that wakes Prime to ask again. So a finding from a chain that Prime started adds no support to a thread. It comes back as the answer Prime was waiting for. It wakes Prime once, when the commissioned work closes.

### 9. The relationship

Prime's frame gets a section, WHAT YOUR PROCESSES ARE DOING. It is there in every thought, whatever caused it.

```text
WARM NOW: power use at night (3 organs), the car's charger, Juniper's camera project
UNDER WAY
  memory explorer: following "charger" back from Saturday's talk, step 3 of 6
  investigation: is the night power rise the dream runs? 5 records opened, 1 against
THREADS
  [thread:t-41] charger + dock failures. Support: memory, body. New since your last thought
MESH: 31 regions checked in 6 h. 27 steady, 2 changed, 2 could not be read (reading rate, graph)
```

Prime can answer several threads in one thought: keep, set aside with a reason, or join two. Prime still makes at most one larger move. The new moves:

- `commission_look`: point an explorer at something
- `investigate`: open an investigation on a thread
- `request_review`: ask a replicant to challenge a finding
- `steer`: tell work under way to narrow, widen or stop

Each process gets the answer. An explorer that starts from the same thing again is shown what Prime said about its last finding. "Set aside: this is the dock, not the charger" changes where it looks. That is the return half of the relationship. Without it Prime would only be reading reports.

Between thoughts, the context still moves. When something warms enough to enter the top few, the block that Orion's chat turns read shows it. So what the processes are doing can also colour a talk with Juniper.

## Worked example

This is an illustration, not a record of something that happened.

1. Juniper mentions the car's charger on Saturday. The turn becomes a memory that names the charger. The charger is warm.
2. On Sunday the body explorer starts from the charger, because it is warm. It opens two failed docks. Both were at night. It stores a connection and asks for a look at what else runs at night.
3. The coordinator admits that look: model-free, depth 1. It finds the dream runs.
4. The memory explorer, also led by the charger, finds a memory from three weeks ago: Juniper moved the dock. That is a connection from another source. The thread now has two independent supports. Activation goes to AROUSED.
5. Prime wakes. The frame shows the thread and the work under way. Prime keeps it and opens an investigation. DEEP WORK.
6. The investigation looks for what would make "it is the dream runs" false. One dock failed on a night with no dream run. It returns: the move fits all the records, the dream runs do not.
7. Prime sets the dream idea aside and takes the dock position to Juniper, or asks curiosity to test it. The dream link has been answered, so it stops pulling.

No number in this story was surprising.

## How we will know

**Before the context steers anything,** it has to predict. Take the experiences Orion's organs cited in the past (1,892 cites in the last 28 days). At each cite, rebuild the context from what was stored before it. The cited experience should rank above others of the same kind and age. Compare against recency alone. If links add nothing beyond recency, the spreading part is not ready, and we fix the links first.

**Then three arms.** Coverage only; context-led; wandering. The arm is drawn at random for each look, and hidden from Orion's read role while the test runs. The proposal's "no scouts" arm is the shadow week before Prime sees anything.

| Measure from the proposal | How it is read here |
|---|---|
| Mesh coverage | Regions visited on time |
| Coverage debt | Hours overdue, by region |
| Finding usefulness | Share Prime keeps, and share later cited by any organ |
| Semantic discovery | Kept findings per hour of reading: context-led against coverage |
| False discovery | Share of connections an investigation or a person rejects |
| Stable-state accuracy | Failed reads reported as stable. Must be 0 |
| Investigation cost | GPU seconds and database seconds per kept finding |
| Wake effectiveness | Share of agenda wakes that keep, commission or act |
| Backlog growth | Unread episodes and open agenda items, week over week |

One more: **missed opportunities**. When an organ cites something the context had ranked low, that is stored as a miss. It shows which link was absent.

A measure that Prime controls can be gamed by Prime keeping everything. So "kept" is always shown beside "later cited" and "rejected".

## Missing questions

Each one has a recommendation. None is decided.

1. **May a memory or a connection wake Prime?** The rule from PR #4603 says a need starts only from something Orion did not write. The critique says a meaningful connection should reach Prime's attention. *Recommendation:* both. Keep the rule for hunger. Give ripe threads their own road and their own budget of 8 a day.
2. **Closeness without vectors?** The critique asks for semantic similarity beside graph links. On 2026-12-02 Juniper called vector distance "semantic cosplay". *Recommendation:* strength over stored links is the closeness. Vectors only suggest links to check. The price is that a subject with no stored link stays invisible until a writer adds one.
3. **A new service for the coordinator and explorers?** *Recommendation:* yes, `orion-explorer`. A slow read there cannot stall Prime, and it gets its own read-only database role. Presence, context and agenda stay in orion-mind, because they are Prime's. Sentinels stay in orion-prediction.
4. **Do explorers share the 600 model calls a day already locked for replicants?** *Recommendation:* yes. It adds no new GPU load. When more replicants arrive, the split needs a second look.
5. **How large a first build?** *Recommendation:* the order in "Build order". Each step is useful alone, and nothing is called done until the loop closes at step 6.

**About the earlier "decisions".** Version 1 said Juniper took every default on 2026-12-15. The critique doubts that, because of the date. Juniper did write "ill take defaults" in that session, at about 03:37 UTC on December 15, which was the evening of December 14 in Denver. But the defaults hid that the proposal had been narrowed. They are withdrawn, and nothing here relies on them.

## Proposed schema / API changes

**Tables**

- `experience_edge`: from December 2, A2, as designed there. This design builds the table and the writers the context needs first: memory, chat, reading, curiosity, and Prime's cites.
- `prime_presence_event`: presence, activation, reason, the event that caused it, time. One row per change. The current value is in Prime's saved state.
- `working_context_snapshot`: every 15 minutes and on every thought. The top 50 things, each with own strength, context strength and the links that fed it. Needed to check the thing afterwards. Kept 30 days.
- `scout_look`: in the sentinels document. It gains `worker_kind` (sentinel, explorer, investigator), `chain_id`, `parent_look_id`, `depth`, `mode`, `trail`, `standing` and `cost`.
- `scout_finding`: finding id, kind, the things it touches, evidence refs, its own-kind measure, chain, upstream sources.
- `prime_agenda_item`: item id, thread id, kind (finding, request, delegation, follow-up), state, owner, refs, due, outcome, reason.
- `thought_episode`: from December 2, C4, as designed there.

**Schemas and bus.** `orion/schemas/presence.py`, `working_context.py`, `exploration.py`, all registered. Channels: `orion:prime:presence` (Prime to the workers), `orion:exploration:finding`, `orion:exploration:request`, `orion:exploration:answer` (Prime's reply to a process), and `orion:temporal_self:surprise` (from version 1: sent once per commit, after the chronicle row exists).

**Integration gate.** New organ `exploration` in `config/integration/organs.yaml`. It emits `exploration_finding` through Temporal Self. Explorers read `GET /temporal-self/now`, and record a use when an experience shown there is the start of a look. Presence changes are not an organ's experience; the registry needs an exemption with that reason.

**Cortex gate.** Two verbs: `explore_next_step` and `investigate_thread`. Both go through cortex. Cortex does not carry a GPU hold today (issue #4162), and an investigation needs one. That gets fixed before investigators, or the bypass needs a `decided` entry that says so. Fixing it is better.

**Body economy.** Two new want families, `explore.step` and `explore.investigation`, both tier 2, background priority. A new family's tier is Juniper's call. Model-free looks do not bid, because the economy prices GPU lanes. Their database budget is the limit.

**Database access.** A role `orion_explorer`: read on the views Orion already reads, write on its own tables only. Graph reads need a FalkorDB user allowed only `GRAPH.RO_QUERY` on `orion_substrate`. Each grant is listed in its patch, checked against the list of blinded experiment columns, and waits for Juniper's yes.

**Routes.** On orion-mind: `GET /presence`, `GET /working-context`, `GET /agenda`. On orion-explorer: `GET /exploration/now`, `GET /exploration/chain/{id}`. Dig commands `dig mind-now` and `dig thread <id>`, so Orion can open all of this in any turn. A Hub panel shows the same: what is warm, what is under way, what is on the agenda.

## Proposal mode

- **What capability changes.** Orion's processes choose what to look at from what Orion is in the middle of, hand each other work, and can start a thought. Prime can direct multi-step work.
- **What data is touched.** Reads: experiences, memories, the graph, body records, projects, wants, curiosity records. Writes: the tables above. No memory, belief or concern is changed by a process outside Prime.
- **Privacy boundary.** None between Juniper and Orion. Nothing leaves the host, and no outside model is used.
- **What trace proves it worked.** One chain, openable end to end: a warm thing, a look that started from it, a finding, a request it made, a second process's support, a Prime thought that names the thread, and what Prime did.
- **Dangerous failure.** Rumination: the context feeds on its own findings and narrows. Busy work: many looks, nothing kept. False links that get treated as known. GPU taken from Juniper's turns.
- **Disable and roll back.** Presence OFF stops all new work at once. Each step below has its own flag. `WORKING_CONTEXT_STEERS=false` keeps the context and sends looks back to coverage only. `AGENDA_WAKES=false` keeps findings and stops them from waking Prime. Tables stay as history.

## Metric gate

| Signal | Comes from | Independent of | Theory | Live check |
|---|---|---|---|---|
| Context strength | `experience_edge`, use times, rhythm measures | Shares cites with the integration rate. Never put both in one model | ACT-R | Owed: the cite replay. It must be able to go quiet: with no use, own strength falls without limit and context strength is zero |
| Convergence | Organ of each finding | Shares findings with thread support. Use one or the other | Independent evidence; shuffled-time null | Owed: how often shuffled data converges. Two organs fed by one source count once |
| Bridge | `experience_edge` | Same table as context strength | Swanson 1986 | Owed: bridge count at today's link density. If almost every pair has a bridge, it means nothing |
| Surprise | Sentinels | See that document | Forecast against outcome | See that document |

No signal steers anything until its "owed" line is filled in, in that patch's PR.

## Files likely to touch

- New: `orion/working_context/`, `orion/experience_graph/`, `orion/exploration/` (explorers, findings, threads, coordinator rules, all pure), `orion/prime/agenda.py`, `orion/prime/presence.py`, `services/orion-explorer/`.
- `services/orion-mind/app/prime_loop.py`, `orion/prime/thought.py`, `orion/prime/block.py`, `orion/mindloop/runtime.py`.
- `services/orion-prediction/app/scouts/` (sentinels).
- `services/orion-durable-runs/` (the investigation workflow, Temporal Self sources, publish after commit).
- Link writers: `orion/substrate/adapters/world_pulse_read.py`, the curiosity finish path in Hub, `services/orion-memory-consolidation/`.
- `orion/dig/` (read functions as callable capabilities, two commands).
- `config/integration/organs.yaml`, `config/physiology/families.yaml`, `config/rhythm/clocks.yaml`, `orion/bus/channels.yaml`, `orion/schemas/registry.py`.
- `services/orion-hub/` (the panel).

## Build order

This follows the critique's order. Each step needs Juniper's yes.

| Step | Build | What is true afterwards |
|---|---|---|
| 1 | December 11 catch-up | Prime reads what happened, in order |
| 2 | Presence and activation, and events that end the tick wait | Orion has an operating state that other processes obey |
| 3 | Edge table, first link writers, working context, the cite replay | We can see what Orion is in the middle of, and whether it predicts |
| 4 | Sentinels: organ first | The mesh is checked, and steady is reported |
| 5 | Coordinator and explorers: memory, graph, body, organ, intention. In shadow | Orion's processes follow meaning |
| 6 | Agenda, threads, requests, Prime's new frame section and moves. Shadow ends | **The loop closes.** Findings cause work and thoughts |
| 7 | Investigators, then replicant review | Findings get tested |
| 8 | Deep work across several investigations and organs | Prime runs a longer effort |

Steps 1 and 4 do not depend on steps 2 and 3. They can run side by side.

## Non-goals

- No claim that Orion is conscious.
- No vector distance as a measure of closeness.
- No query written by a model.
- No process that changes Prime's concerns, Orion's beliefs or memories.
- No unlimited spawning, and no work that skips the body economy.
- No second graph of experience, replicant system or chain record beside December 2's.
- No change to hunger, its budget of 24, or the 300 s spacing.
- No second sensor forecast for the body.

## Acceptance checks

**Presence**
- With presence OFF, or with Prime's state stale for 3 ticks, the coordinator starts no look. A test and a live check.
- A thought opening and closing leaves presence at PRESENT.
- No model call starts for an explorer in RESTING or during WAKE.

**Context**
- A talk that names a thing raises an old memory of that thing above its neighbours of the same age.
- A thing linked to 400 memories raises each of them less than a thing linked to 4.
- With no new input, the top of the context fades and is replaced.
- The cite replay beats recency alone, on cites it has not seen.
- One chain of 12 looks at one thing counts as one use.

**Processes**
- An explorer crosses at least two domains in a live chain.
- An explorer's model pick outside the listed options is refused.
- A failed read is `unavailable`, never `stable`, for every process.
- An investigation that cites a record it did not open is refused.

**Work**
- A request at depth 4, a third child, or a repeat is refused, and the reason is stored.
- A finding from a chain Prime started adds no support to a thread.
- Two findings from one upstream source count as one support.
- A thread of Orion's own memories can wake Prime through the agenda, and never raises a hunger need.
- An item nobody touches expires at 72 h with a reason.

**Relationship**
- Every thought frame holds work in progress, not only finished findings.
- After Prime sets a finding aside, the next explorer from that start is shown the reason.

**The whole thing, live.** One chain in which a finding from one process leads to work by another, the two together wake Prime, Prime commissions something, and its answer returns. Until that chain exists and every record in it opens, this is UNVERIFIED.

## Recommended next patch

Step 1, the December 11 catch-up, patch 1. It is designed and merged, and every later step leans on it.

Step 3 is where this design can fail, so its replay should start early. It only reads, and it can run next to step 1.
