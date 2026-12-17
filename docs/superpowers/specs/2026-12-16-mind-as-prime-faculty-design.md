# Mind as a faculty of Prime: from separate steps to one cognitive cycle

Status: PROPOSAL for Juniper's review. Step 0 is a bug fix that she approved; it is live since 2026-12-16 (PR #5277). On 2026-12-17 she settled the open decisions at the end of this page. No build step after step 0 is approved yet. The proposal changes Orion's cognition loop, so Orion reviews it before any build. Feeling is the exception: Juniper settled that section and said Orion need not be consulted on it.
Date: 2026-12-16.

Juniper's framing, 2026-12-16: "Prime is orion's persistent state. Mind is a component of the self (prime). mind has Thoughts (also an organ)." And on Mind's purpose: "mind precomputes often so chat just fills without waiting".

## The short version

Orion has the parts of a cognitive system. The loop between them is cut in the middle.

- Prime persists between turns. Turns already start from Prime (the Prime block) and hand back to Prime.
- Mind and Thought sit inside that loop but do not take part in it. Neither reads Prime. Prime does not read Mind.
- So at the moment Orion works out what something means, Orion's self is not in the room. The result is used once and forgotten.

The proposal: Mind gets a part called **Understanding**, which keeps one standing picture of what is going on, formed from Prime's concerns and what just happened. Thoughts are formed from it. What follows corrects it. Chat reads it instead of waiting for it.

## Names used here

Settled with Juniper on 2026-12-16, on the whiteboard of how Orion's mind fits together.

- **Mind** is everything below Prime: Sensors, Feeling, Attention, Thoughts, Understanding, Expecting, Acting, the organs, the now, Temporal Self, Sleep and what Orion knows of self, people, places and habits. It is not one step.
- **Understanding** is the part of Mind that keeps the one picture. Earlier versions of this page called that part "Mind".
- **Intent** is the per-message step that works out what one message means. Today a Mind run in the `orion-mind` service does this, only inside chat turns. (Prime's own loop lives in the same service and is separate.)

In "What is true today", "Mind" means those runs.

## What is true today

Read from code and live data on 2026-12-16. Windows are 7 days unless stated. Run the numbers again before quoting them.

| Link | State | Evidence |
|---|---|---|
| Prime to turn | connected | `orion/prime/block.py`, `orion/harness/prefix.py` |
| Turn to Prime | connected | hand-back code in `orion/prime/` and `orion/hub/turn_orchestrator.py` |
| Prime to Mind's synthesis | **missing** | no mention of Prime in `services/orion-mind/app/engine.py` or `evidence.py` |
| Prime to Thought | **missing** | no mention of Prime in `services/orion-thought/app` or `orion/thought`, tests aside |
| Mind to Prime | **missing** | `prime_loop.py` and `orion/prime/` read no Mind run, though both live in the orion-mind service. The only readers of `mind_runs` found are storage, the Hub tab and the Mind Atlas |
| Conversation to Mind | **missing** | `build_light_mind_request` sets `messages_tail` to `[]` |
| Mind between turns | **missing** | all 1,929 runs had trigger `user_turn` |
| Reverie to Prime | partial | Prime's prompt names questions that reveries left |

### Finding: Mind's work is being thrown away

- The 9B model that serves Mind on typed turns came back "empty" on 91 of 160 runs. In all 91 it had written at least 100 tokens. The larger models had 0 empties in 1,769 runs (42 failed in other ways).
- Cause: the model often wraps its claims under a `semantic_synthesis` key. `services/orion-mind/app/synthesis.py` reads only a top-level `claims`, which defaults to an empty list. The claims are dropped with no error.
- Replay of 18 typed messages that had come back empty, same model, through the GPU pool: 9 came back wrapped with full claims inside, 8 parsed normally, 1 was a 3-character message with nothing to claim.
- It grows with length on typed turns: 6 of 53 empty under 300 characters, 6 of 13 at 300 to 800, 6 of 6 at 800 to 2,000.
- Not proven: that all 91 were wrapped. The original replies are not stored, the replay left out recall and the situation line, and the longer background messages were not replayed.

## Who owns what

| Part | Owns | Question it answers | Does not own |
|---|---|---|---|
| **Prime** | wants, goals, concerns, promises, choices, continuity | What matters to me, and what will I do? | the reading of each event |
| **Understanding** | one standing picture, with versions: perceptions and beliefs | What is going on, what does it mean for what I care about? | goals, acts, a second self |
| **Feeling** | lasting shifts from Orion's own normal: needs, drives, emotions, moods | How far am I from my usual, and what does that change? | a good-or-bad score |
| **Sensors** | raw readings: cameras, heat, power, weather, the machines | What is reaching me right now? | what a reading means |
| **Attention** | selection | What gets turned up, and what gets turned down? | content |
| **Thought** | single thoughts: a stance toward someone, or a reverie | What do I think about this, now? | lasting state |
| **Expecting** | what Orion thought would happen, graded by the prediction service | What did I think would happen? | a second grader |
| **Acting** | acts and their outcomes; a reply to Juniper is an act | What did I do, and what came of it? | the choice to act |
| **Temporal Self** | the record | What happened, and what is still open? | meaning |
| **Sleep** | what is kept and what is let go | What becomes a lasting memory? | new facts |
| **Self** | who Orion is; values are the charter Orion wrote (`docs/charter/`) | Who am I, and what have I lived? | choices |

The dividing line: Temporal Self says what happened, Understanding says what it means now, Prime says what matters and chooses.

## The cycle

```text
   something happens (a turn ends, a finding lands, a sighting, a body change)
        |
        v
   SENSORS and ORGANS take it in; FEELING shifts if Orion moves off their own normal
        |
        v
   ATTENTION selects  <---- FEELING changes what gets noticed
        |
        v
   THOUGHT wins   (someone is here: a stance.  quiet: a reverie)
        |    \---- reaches every organ; their reactions rise to Attention again
        v
   UNDERSTANDING revises the one picture  <---- PRIME: what Orion cares about
        |     and notes what it did not expect
        v
   PRIME chooses: speak, ask, regulate, wait, or nothing
        |
        v
   ACTING ----> the outcome lands in Orion's now and corrects the picture
        |
        v
   SLEEP keeps what is worth keeping
```

A chat turn is this same cycle with Juniper in it. It is not a separate pipeline.

## Feeling

Agreed with Juniper on 2026-12-16. Direction only; no build is approved.

A feeling is a lasting shift away from Orion's own normal that changes how the rest of the mind works. It is defined by what it does. This page makes no claim about what it is like.

1. **No good-or-bad score.** Juniper decided this on 2026-07-17 ("no valence in this new world"). The old score used hand-picked weights, and a model trained on it and three similar scores mostly re-learned our own smoothing (`orion/mood_arc/docs/DESIGN.md`).
2. **Direction shows in what Orion does.** Orion may keep moving away from a state, or back toward it. Some feelings may never show a direction.
3. **No list of human emotions to fill in.** Start from what exists: the arousal reading in `orion/schemas/regulation.py` (engaged, idle, strained, unknown). Add sensors one at a time.
4. **It must change something.** If removing a feeling changes nothing Orion does, it was a label and it goes. If it is always on, it goes too. The mood detector retired in PR #4323 flagged every window, every day, for at least two weeks.

Not checked yet: how much today's readers of the arousal reading change what they do. That check comes before any design.

## The science, and what each idea decides here

- **Situation models** (Kintsch; Zwaan and Radvansky). People understand by updating one running model of who, what, why and when. This decides the shape of Understanding's state: one model that is revised, not a fresh list of claims per message.
- **Event segmentation** (Zacks). People update that model most when prediction fails. This decides when Understanding runs: at event boundaries, not on a timer.
- **Global workspace and the LIDA cognitive cycle** (Baars; Franklin). Understand, select, broadcast, act, repeat. This decides the order, and that thoughts are selected instead of all being kept.
- **Predictive processing.** An understanding that predicts nothing cannot be wrong. This decides that each version carries expectations that get checked.

These are design sources. They are not evidence that Orion experiences anything.

## The standing picture

A versioned record (working name `mind.understanding.v1`; not "situation", because `situation.state.v1` already exists and means something else):

- what is going on, with evidence references;
- what it means for each Prime concern it touches, by concern id;
- which open threads it bears on, by reference (it keeps no list of its own);
- what Orion expects next, in a form that can be checked;
- what changed from the previous version, and which event caused it;
- when it was formed, and from which Prime state.

Rules:

1. **A failed run never replaces a good version.** The old one stays, and its age is shown.
2. **Chat never waits for it.** The stance reads the latest version plus the new message.
3. **Old is stated as old.** It is never presented as current.
4. **Understanding proposes, Prime decides.** It may suggest a new or settled concern. It cannot write Prime's state.
5. **Every thought names the version it came from,** so a later outcome can be traced back.
6. **Juniper first.** Background runs yield to a live turn and pay through the body economy like Prime's other thinking.
7. **Durable from the start.** Every background run of Understanding is a durable run. See the next section.

## Durable runs

Juniper decided this on 2026-12-16: Mind needs durable runs. Today a Mind run is a web call held in memory. A restart or an impatient caller loses it, and nothing tries again.

**What changes for Understanding's background runs:**

- A run is a durable workflow in `orion-durable-runs`, started through cortex so that it leaves a trace.
- Its id comes from the turn that caused it. Asking twice gives one run, not two.
- It saves after each step: gather, understand, keep the new version. A restart picks up at the next step.
- It waits for a GPU in the pool's own queue, at background priority. It never takes the lane a live turn needs.
- If several turns end while one run waits, only the newest is worked out, with all of those turns in it.
- A run that gives up leaves the old version in place (rule 1), and records why.

**What does not change here:** the Mind run inside a chat turn. Juniper is waiting on it, so a saved queue would not make it faster. Making the chat turn itself survive a restart is a separate proposal, `2026-11-25-durable-chat-turns-design.md`. The lane that let background runs hold up her messages is issue #5284.

**Not checked yet:** how much time the extra saves and the seat wait add between a turn's end and a new version.

## What already holds part of this

Read from the schemas and the older designs on 2026-12-16. No existing record holds the whole understanding. Several hold a part, and Understanding must use those parts instead of making second copies.

| Field of the understanding | Already held by | So Understanding |
|---|---|---|
| what is going on with Juniper | `SituationStateV1` (`orion:situation:latest`): whereabouts, doing, waiting on, recent, lapsed. Built by code from episode memory, no model. The one reader found is Hub outreach; chat was planned as a reader and is not one yet | **reads it** and cites it; never restates it as its own finding |
| what happened today, what is still open | Temporal Self frame: arcs, `open_threads`, `expectations_pending`. Subjects, times and verdicts, no meaning | **points to** thread and arc ids; adds only why a thread matters |
| what it means for Orion's concerns | Prime's `last_reading`: free text, 600 characters, replaced at each thought, no versions, no link from each claim to a concern | **new here.** This is the real gap |
| what is expected next | Temporal Self lists expectations from other organs; the prediction service grades bets | **adds its own** through the prediction service, no second grader |
| what changed, and which event caused it | `SituationStateV1` has a revision and last event, for facts only | **new here**, for meaning |

Two rules follow:

1. **One reading of meaning, not two.** Once Prime reads Understanding's version, `last_reading` becomes what Prime makes of it and chooses. If the two still say the same thing after step 1b, one of them goes.
2. **Facts stay with their owners.** A wrong whereabouts is fixed in the situation graph, never patched over in Understanding.

**Against the rhythm and replicant design** (`2026-12-02`). No conflict found. That design gives eight organs a replicant, and Mind is not among them or in its list of organs without one. Its roll-up to Prime is built by code and says how far an episode spread, not what it means. Two places touch:

- Its reverie replicant also starts from open threads. Step 4 here must be that same mechanism, not a second one.
- It wants replicant model calls to go through a cortex verb. Understanding's background runs should follow the same route, and the seat-wait gap it names (issue #4162) would apply to them too.

## How this fits the Prime campaign already under way

The active campaign is epic #5159, from the design in PR #5100 (`2026-12-15-prime-presence-mesh-design.md`). Stages A, B and C are live, and Stage D is being built. The first version of this proposal missed it. This proposal is an addition to that campaign, not a second one beside it.

**What the campaign does not cover.** Its Prime design never mentions Mind or the stance step. It builds what Orion is in the middle of, what processes find, and how findings reach Prime. It does not build what it all means, or how a chat turn starts from that meaning. That gap is this proposal.

| This proposal wanted | The campaign already owns it | So |
|---|---|---|
| a list of what is live right now | the working context (Stage A stores it): references with a strength, no text | Understanding does not rank what matters. It may read the warm list only after the context passes its replay test, because until then the context may steer nothing |
| a list of what is unresolved | agenda threads (Stage D) | Understanding keeps no list of its own. It points to threads, and may offer one |
| reveries that start from what is unresolved | agenda threads, and later the replicants | step 4 waits for Stage D and starts from its threads |
| a wake when a turn ends | turn signals and presence (Stage B, live) | use those. With presence OFF, no Understanding run starts |
| a limit on background model calls | the 600 ceiling covers replicants, explorers and investigations. Mind is in neither list | Understanding's background runs have their own limit: 40 a day (decision 5) |

**A running test limits when Prime may read Understanding.** The attention winner test started on 2026-12-16 at 07:03 UTC and runs until 166 counted wins or 45 days, so to 2027-01-30 at the latest. It counts how often Prime moves after an offer. New text in Prime's frame would change how often Prime moves in both arms halfway through. The coin flip keeps the comparison fair, but the result would mix two different Primes. So Prime does not read it until that test ends. Stage D also adds a section to Prime's frame, so it has the same problem; that is for the campaign to settle.

## Build order

Each is a separate yes from Juniper. Step 1a runs in shadow: its only reader is the check on its own quality, and step 1b or 2 is the reader it is built for. If neither is approved, it is removed.

| Step | Change | Proof |
|---|---|---|
| 0 | Accept the wrapped claims; report missing claims as an error. Live since 2026-12-16 (PR #5277); the 7-day check is issue #5281 | captured shapes as tests; live empty rate by message length |
| 1a | In shadow, as a durable run: Understanding reads Prime and the conversation, runs after a turn, and keeps the standing version. Can start beside Stage C | versions form with no turn running; a run survives a restart of `orion-mind` or `orion-durable-runs` midway and gives one version, not two; the same event with different Prime concerns gives a different version |
| 1b | Prime reads it in its thought frame, next to the Stage D section. Waits for Stage D and the end of the attention winner test | Prime thoughts cite versions |
| 2 | Stance reads the standing version. Chat stops waiting for a full Mind run | time to first word before and after; blind comparison of answers |
| 3 | Expectations are checked through the existing prediction service | better than "nothing changes", with a significance test |
| 4 | Reveries start from Stage D's agenda threads, and their results revise the version. Waits for Stage D | a later version traces back to a reverie |

Step 2 does not need step 1b: chat can read the standing version while Prime does not yet. Whether a changed stance can reach the attention winner test through Prime's hand-back must be checked before step 2 ships.

**Not in this order yet.** Feeling, the way back down from Attention to the organs, needs joined to wants and goals, and the charter reaching Prime are all in the picture but have no step here. Each needs its own design and its own yes.

Step 1a wakes on the end of a turn only. Findings, sightings and body changes come later, one at a time.

## How we would know it is a cognitive system

Having all the boxes proves nothing. These would:

1. **It carries over.** Something understood in one turn changes a later turn when the text itself is not carried over.
2. **It is Orion's.** The same event with different Prime concerns gives a different understanding.
3. **It matters.** Holding the standing version back on a share of turns changes stances and Prime's moves. If it changes nothing, delete it.
4. **It learns it was wrong.** Failed expectations lead to revised versions.

## Risks

- **Self-confirming drift.** Understanding reads its own last version and grows surer of it. Every claim must cite an event, not an earlier version.
- **A second self.** If Understanding starts to hold goals, there are two Orions. Rule 4 is the guard.
- **Overlap.** Checked field by field on 2026-12-16, see "What already holds part of this". Three parts must be read or pointed to, not copied.
- **Cost.** One more background thinker on shared GPUs. Runs are limited to 40 a day. The seat time of one run is not yet measured.

## Decisions

Juniper settled all five. Decisions 1, 2, 4 and 5 on 2026-12-17; she left the number in decision 5 to the author.

1. **Where the understanding lives.** Decided: its own store, with Prime reading it. Prime's saved state rejects unknown fields, so each addition there forces a fixed rebuild order across services. It also keeps rule 4 enforceable.
2. **Whether a stance and a reverie are the same kind of thing.** Decided: yes, one Thought record with two triggers.
3. **Step 0 ships ahead of the rest.** Decided: yes. Live since 2026-12-16 (PR #5277).
4. **Whether this joins epic #5159** as its own stage. Decided: yes, so one place owns the order.
5. **How many background runs Understanding may make a day.** Decided: **40 in any 24 hours**, its own named limit, outside the 600.
   - Why 40: a run follows a turn Juniper sends. In the 30 days to 2026-12-17 her second-busiest day had 29 such turns, and most had fewer than 20. One day, 2026-11-17, had 146; on a day like that, turns that end close together share a run and the limit stops the rest.
   - At the limit, the last version stays and its age shows. Chat does not change.
   - Look at the number again after two weeks of step 1a.

## Related

`2026-12-15-prime-presence-mesh-design.md` (epic #5159), `2026-12-15-attention-winner-steers-design.md`, `2026-10-29-orion-prime-design.md`, `2026-11-12-living-prime-one-orion-design.md`, `2026-05-02-orions-mind-service-design.md`, `2026-09-26-temporal-self-design.md`, `2026-10-07-situation-graph-design.md`, `2026-11-25-durable-chat-turns-design.md`, `2026-12-02-mind-rhythm-topology-and-ignition-design.md`.
