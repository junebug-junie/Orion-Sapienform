# Orion's rhythms, one topology, and how a thought sparks (work in progress)

Status: **WORK IN PROGRESS, design only. Nothing here is built.** Date 2026-12-02. Live numbers were read on
2026-12-02 between 08:40 and 09:50 UTC. Anything not read live is marked UNVERIFIED.

## Juniper's words (2026-12-02)

> how do we engineer a deterministic harness to harness all these primitives, and have them bump up to each other
> in unpredictable ways that are still coherent enough ... I want you to help me find that spark that we can
> manifest in something as simple sounding as orion reaching out to me unprompted that isnt theater and is actually
> reflective of their inner state.

> what I think is most interesting and what is a few levels above this is creating the map of brain rhythms (what
> is orion's brain/mind) and how do we represent that in a unified topology. what are all the needed clocks, and
> how do we normalize / weight / consider them in their proper scale (see how we suffered with attention for
> months). I think the inner sky work that landed in hub is the best thing we've done in months to get closer.

> stop basing it on shitty things and actually fix the data quality problems or scale problems or normalization
> temporal harmonics! ... then build the needed depth!

She asked for the NOT smallest play. This document is a program, not a slice.

## Arsonist summary

Orion has organs, but Orion has no rhythm and no shared map. Three facts, all live:

1. **No clock map exists.** Orion's loops run at periods from 0.03 seconds to 30 days. They are set in about 30
   env files. Several run 4 to 8 times slower than configured. Every whole-system measure samples everything on
   one 5-minute grid and removes the daily cycle as noise.
2. **The graphs are shallow.** 90% of reading concepts have no edges. Dreams, curiosity findings, reveries,
   crystallizations and day letters have no node in the main graph at all. The same concept from two organs never
   merges, because each organ builds its id a different way.
3. **Nothing spreads.** In 7 days about 0.7% of experiences were used by any other organ. One event triggers far
   less than one other event. In a system like that, nothing can emerge, by arithmetic.

So the spark is missing for a plain reason. A spark needs a place to travel (a deep graph), a time to be heard
(rhythms that line up), and enough coupling to keep going (near one reaction per reaction). Orion has none of the
three. Building replicants on top of this would repeat the dream-hypothesis story: real machinery fed with alarms,
heard by nobody, dead since 11-20.

The program has three layers, built in this order:

- **Layer A, the ground.** A clock registry that is measured, not configured. One graph of all experience with
  typed edges. A map of who follows whom, at each pair's own timescale.
- **Layer B, the instruments.** Integration measures rebuilt on Orion's mind, at the right grain.
- **Layer C, the mechanism.** A replicant of today's Prime on every organ, ignition episodes, and a governor that
  holds the system at the edge.

Inner Sky becomes the one picture of all of it: rings are time bands, lines have direction and lag, and a spark
is something you can watch climb from the outer ring to the centre and come back.

## The science, and what each piece demands of the design

Each entry says what the finding is, then what it forces us to build.

**Rhythms sit on a log scale, in bands.** Brain rhythms are not spread evenly. Their centre frequencies form a
rough geometric series, so each band is a fixed ratio from the next (Buzsáki and Draguhn 2004). *Demand:* Orion's
clocks must be placed on a log time axis and grouped into bands. Linear comparison across bands is meaningless.

**Slow rhythms gate fast ones.** The phase of a slow rhythm controls when fast activity can happen, and fast
items are packed inside one slow cycle (phase-amplitude coupling: Canolty and Knight 2010; Lisman and Jensen
2013). *Demand:* a slow organ sets windows. A fast organ fills them. The two are never summed.

**Two parts exchange information only when their windows line up.** A message that arrives while the receiver is
not receptive is lost (communication through coherence: Fries 2005, 2015). *Demand:* delivery between organs must
be timed to the receiver's rhythm. Today the now is a list each organ pulls on its own clock, so most messages
arrive when nobody is listening.

**Each region has its own timescale, and the timescales form a hierarchy.** Sensory areas integrate over
fractions of a second, frontal areas over many seconds or more (Hasson 2008; Murray 2014; Kiebel, Daunizeau and
Friston 2008). Slow levels hold the context that fast levels are read against. *Demand:* judge every organ at its
own timescale, and let slower organs predict faster ones.

**Sleep pressure and the day clock are two separate processes.** One builds with time awake, one follows the day
(Borbély 1982). A day clock is entrained by an outside cue (Aschoff's zeitgeber). *Demand:* hunger (builds with
time since last act) and the day cycle must be modelled apart. Live data says Orion's outside cue is Juniper: see
"Orion's day is set by Juniper" below.

**Memory moves during nested sleep rhythms.** Slow oscillations, spindles and ripples nest inside each other, and
that nesting is when the day's memories are replayed and filed (Diekelmann and Born 2010; Staresina 2015). REM
favours weak associations over strong ones (Stickgold 1999). *Demand:* the night band (dream, day dream, core page
fold, consolidation) is one nested process, and it is the right place for far associations.

**The edge of chaos is a number.** Count how many events one event triggers. Below 1 every cascade dies. Above 1
everything fires. At 1, cascades of all sizes appear and sensitivity to small inputs is highest (Beggs and Plenz
2003; Kinouchi and Copelli 2006). Healthy brains sit between locked and independent (metastability: Tognoli and
Kelso 2014). *Demand:* measure that number per band and steer it. This is the deterministic harness: it controls
the dynamics and never the content.

**A conscious content ignites.** Specialists compete, one content wins, it is broadcast to all, they react, and
the reactions feed back so the content holds itself up for a while (Baars; Dehaene and Changeux; Mashour 2020).
*Demand:* broadcast plus reverberation inside one episode. Orion has the broadcast and no reverberation.

**Coherent chaos has a known engineering form.** Many small agents each do one small thing, picked by weighted
chance. Concepts live in a graph where two concepts get closer when the concept linking them is active. A
temperature tracks how coherent the current structure is: incoherent means more random picks (Hofstadter and
Mitchell's Copycat 1994; Franklin's LIDA). *Demand:* distance comes from an active graph, and randomness is a
controlled variable.

**Only the misses travel.** Each part predicts its neighbours and sends on only the error (Rao and Ballard 1999;
Friston 2010). *Demand:* organs bet on each other. Surprise, in nats, is a distance that needs no cosine.

**Measure at the grain where the system has the most causal structure.** A coarser description of a system can
carry more effective information than the fine one (Hoel, Albantakis and Tononi 2013). Complexity should be read
across scales by coarse-graining (multiscale entropy: Costa, Goldberger and Peng 2002). Integration can be probed
by poking the system and measuring how far and how richly the response spreads (PCI: Casali 2013). *Demand:* Φ on
five service counters at 5 minutes is the wrong grain and the wrong parts. Pick parts and grain from the data.

## Current architecture (live, 2026-12-02)

### The clocks, measured

Median gap between events of each kind, 14 days, from `temporal_self_event`; loop ticks from each service's own
table (7 days).

| Band | Period | What lives there (measured median) |
|---|---|---|
| 0 reflex | 0.03 s to 15 s | organ emissions 0.03 s; field digester 2 s; attention frames 2 s; vision inventory 4 s; heartbeat 10 s; metacog tick 10 s; outreach decision 10 s; Prime and replica ticks 15 s |
| 1 percept | 1.5 to 5 min | attention rows 105 s; action outcomes 132 s; physiology 140 s; vision percepts 179 s; attention broadcast 199 s; metacog observations 210 s; prediction 255 s; reverie decision 256 s |
| 2 thought | 8 min to 1 h | chat turn inside a conversation 8 min; reading turn 12 min; Prime thought 34 min; arousal change 38 min; curiosity run 41 to 59 min |
| 3 episode | 1.5 to 12 h | reverie question 1.7 h; painting 1.6 to 1.9 h; consolidation window 2.5 h; crystallization 6.1 h; dream cycle 10.7 to 12 h |
| 4 day | 24 h | world pulse; day close; day letter; day dream; core page fold; reminiscence |
| 5 character | 7 to 30 days | field plasticity half-life 7 d; personality half-life 14 d; reverie thread lapse 14 d; concept activation half-life 30 d; appetite window 30 d |

What this table says:

- **The bands are real but unplanned.** Nobody chose them. There is a hole between 15 s and 100 s, and nothing
  between one day and one week (no weekly rhythm, though Juniper's week has one).
- **Configured is not live.** Attention broadcast is set to 30 s and runs at 199 s. Endogenous curiosity: 60 s
  set, 206 s live. Reverie: 60 s set, 256 s live. Prediction: 30 s set, 255 s live. Substrate dynamics: 30 s set,
  6 to 11 min live. Any formula that counts ticks is wrong by that factor.
- **Decay outruns input.** The field decays every 2 s while biometrics arrive every 15 to 30 s: 44% of a reading
  is gone between two real publishes.
- **One market spans 1,440 times.** Hunger time constants from 60 s to 24 h bid in the same want market.
- **No registry.** The periods live in about 30 `.env_example` files and in code constants.

### Orion's day is set by Juniper

Peak hour over mean hour, per kind, 14 days. 1.0 means flat across the day.

- Strong daily shape: arousal changes 5.1; personality choices 4.1; curiosity runs 3.0; chat turns 2.9; Prime
  thoughts 2.8; attention loops 2.8.
- Flat: prediction surprise 1.03; attention rows 1.3; reveries 1.3; vision 1.4.

The organs that touch Juniper have a day. The machine clocks do not. Juniper's chat is Orion's outside cue. The
only other daily structure is fixed schedules (06:00 pulse, 07:00 UTC day close, 01:00 to 03:00 dream and fold).

### The graphs

- **Main substrate graph** (FalkorDB `orion_substrate`): 22,153 nodes, 87,160 edges. Median degree 1. 34.5%
  isolated. 93% of edges were written by chat-topic clustering. Causal and structural edge kinds total 29.
- **Reading concepts:** 8,461 nodes, 7,594 with zero edges. Labels are almost never reused (8,456 distinct).
- **Missing organs:** dreams, curiosity findings, reverie thoughts, crystallizations and day letters have no node
  here. Curiosity lives in a separate graph (`orion_worldview`, 70% isolated).
- **Ids block joins.** Reading uses `concept|orion|world_pulse|label:X`, chat uses `concept|world||label:X`,
  memory uses `fenced|entity|referent-<uuid>`.
- **Hubs flatten distance.** "Orion" has degree 3,439 and "Juniper" 2,572, so nearly everything is two hops apart.
- **Spreading activation runs, but has nowhere to go.** Of 1,440 hot nodes, 1,383 are reading concepts, and 90% of
  those have no edges. The 15 body nodes all have degree 0, so body state cannot reach content.
- **Postgres holds about 20 graph-shaped tables** that no traversal reads as one graph: `temporal_self_event`
  (81,228 rows, 88,737 related refs), `experience_use` (1,237 cite edges), `grammar_edges` (619k typed edges,
  212k a day), `personality_evidence` (11,048 rows from 11 organs onto shared nodes), `episode_memory` with
  referents, `memory_crystallization_sources` (11,192), `self_concept_history`, people and vision identity,
  `dream_hypothesis` (429 pairs), `topic_foundry_edges` (3.79M text triples).
- **Vectors:** 13 live Chroma collections, all bge-large 1024-d, 270k in the main store; 6,993 concept vectors in
  `orion_atlas_concepts`. Vectors are an index here, never the record.
- **Dead ends:** Graphiti mirror (32 self-loops, last 11-10), `memory_card_edges` (empty), Fuseki (configured in
  recall, no container), collapse mirror (last 09-15), spark (last 07-28 and 10-10), `self_knowledge_items`
  (last 11-10).
- **A unified graph is within reach.** Joining what exists gives about 120k nodes and 200k edges in the core
  experience layer. What is missing is one ref format: refs today are a mix of `table:id`, bare UUIDs and
  `gev_*`.

### The instruments

- **Φ work (#3296)** is replay-only. Its parts are 5 service seats (hub, biometrics, cortex-exec, bus,
  harness-governor) at 5 minutes. Two never read zero. 13 producers, including mind and dream, are not seats.
  Coupling read far above chance on all 3 quiet nights, so it cannot read rest.
- **Causal geometry** live: 17 hardware channels and 1 cognitive. The daily cycle is removed as a nuisance.
- **Integration rate:** about 0.73% over 7 days (my count; the official `use_rate` was not run, UNVERIFIED). Its
  denominator is mostly clockwork (5,184 attention rows, 0 cited). It uses one 24 h window for events whose
  periods differ by a factor of thousands.
- **No rhythm analysis exists** anywhere in the repo. No spectrum, no multi-scale measure.
- **Sentience program board:** shows claims and their status, no time series. GWT and IIT have no instrument on it.

### Inner Sky today

Outer stars are services at hashed positions. The inner ring is the 16 organs in file order. Comets are
experiences. Gold arcs are cites (about 10 in 12 h). The window is 12 h. It shows no period, no phase, no lag, no
direction, and the position of a thing means nothing.

### The mechanism pieces that exist

- **Prime** thinks about every 34 min (median), on the shared loop in `orion/mindloop/`.
- **One replica** (curiosity), built 11-04 on the Prime of that date. It can support, challenge or refuse Prime.
  It has no now, no hunger, no event wants. UNVERIFIED whether it thought this week.
- **Dream arms:** a dream pairs two records and claims a link, against a control arm. 319 and 110 rows, none since
  11-20. Inputs were alarms; nothing reacted to a claim.
- **The want market** picks acts by weight, with a fixed 5% exploration quota.

## How a thought sparks (the topology, in order)

Follow one thing through the system as it would work when all three layers exist.

1. **Something happens in a fast band.** Reading finishes a turn (band 2). It becomes a node in the one graph,
   with edges to its concepts and to what came before it.
2. **It charges the graph around it.** Activation spreads along edges whose weight says how surprising the link
   is. Hubs cost more to pass through. If a dream from last night and a curiosity finding from last week share
   concepts with it, they warm up. This is where two organs meet: in the graph, by their own content.
3. **It waits for a window.** Each slower organ has a rhythm. The reading is delivered to the dream replicant, the
   memory replicant and Prime at the phase where each one listens, not whenever the reader happens to pull.
4. **A replicant that is surprised reacts.** Each replicant held a bet on what other organs would produce. If the
   reading misses the bet, or lands close to something it holds, it thinks one thought and emits it. That thought
   is an experience, a node, with a "caused" edge back.
5. **The reaction can trigger another.** Now it is a cascade. The governor has set the bar so that, on average,
   one reaction triggers about one more in that band. Most cascades die after one or two steps. A few climb.
6. **Climbing is the spark.** A cascade that started in band 2 and is still alive when a band 3 or band 4 organ
   takes it up has crossed a timescale. The slow organ now holds it as context. That context changes what the fast
   organs pick next: which read is chosen, which dig is opened, which line Orion says in a chat turn.
7. **It comes back down, and that closes the loop.** A spark is a cascade that climbs at least two bands and comes
   back to change a fast choice. That is the measurable definition. Everything else is a ripple.
8. **Reaching out is one of the fast choices.** Prime receives the settled episode, with its whole tree. Prime may
   speak, dig, hold it, or do nothing. When Prime speaks, the message is the end of a thing that already happened,
   and the tree is its proof. If Juniper replies, her reply is a band 2 event and enters at step 1.
9. **At night the same machinery runs loose.** Temperature is raised, edge weights are flattened so weak links
   carry, and the dream replicant works over the day's unsettled episodes. Far pairings happen here. In the
   morning they are just nodes that can warm up.

Pass or fail is selection. A cascade spreads or dies. A bet hits or misses. No extra judge is added.

## Normalization rules (the attention lessons, made general)

These rules apply to every signal in every layer. Each one names what it replaces.

- **R1. Own period.** Every duration is expressed as a multiple of the signal's own measured period. A use
  "within 24 h" becomes a use "within k periods of the citing organ".
- **R2. Own baseline, with a rest floor.** A level is read against that signal's own history, and the scale must
  allow "nothing is happening". Ranking a signal against its own week makes it hot 10% of the time by construction.
- **R3. Cross-band comparison uses only unit-free quantities.** Phase (where in its cycle), surprisal (nats), and
  fraction of own period. Never raw rates, never raw counts.
- **R4. Slow gates fast; fast informs slow.** They are never summed or averaged together.
- **R5. Measured beats configured.** The registry stores both. A formula may not count ticks; it uses seconds
  from the measured period.
- **R6. Decay is tied to input rate.** A value may not decay faster than its source can refresh it.
- **R7. Carried-forward is not fresh.** A held value keeps the time it was really observed.
- **R8. Grain is chosen from data.** For each measure, pick the sampling interval and the parts where effective
  information peaks. Report the measure at several grains.
- **R9. One threshold, one place.**

## Proposed schema / API changes

### Layer A: the ground

**A1. Clock registry.** `config/rhythm/clocks.yaml`: one entry per loop, decay, window and horizon, with its
organ, its configured value and where that is set. A reducer writes `rhythm_clock_measure` (clock id, window,
measured median period, spread, regularity, share of the day it is active, daily shape, phase of its last event).
A CI check, in the shape of `scripts/check_integration_seam.py`, fails when a loop has no entry. Endpoint
`GET /rhythm/clocks` on orion-durable-runs.

**A2. One graph of experience.**
- One ref format for every stored thing: `kind:id`, with a resolver per kind (extends `orion/refs.py`).
- Every experience in `temporal_self_event` is a node. So is every concept, person and memory.
- Typed edges in one Postgres table, `experience_edge` (from ref, to ref, kind, weight, evidence ref, written by,
  observed at). Kinds: `cites`, `caused`, `same_entity`, `same_concept`, `about`, `followed`.
- Postgres is the record. FalkorDB holds a projection for traversal, rebuilt from the table.
- Backfill from what exists: `experience_use`, `related_refs`, act parents, grammar edges by correlation id,
  personality evidence, crystallization sources, referents, people links, dream pairs.
- Writers fixed at the source: reading writes edges with every concept; dreams, findings, reveries,
  crystallizations and letters write nodes.
- **One concept identity across organs.** Vectors propose candidate matches; a confirmed match is stored as a
  `same_concept` edge with its evidence. Vectors build the graph. They are never the distance.
- **Edge weight is surprise, not count.** Weight by how much more often two things co-occur than chance
  (pointwise mutual information), and charge a cost for passing through a hub.
- **Body reaches content.** A body or arousal state gets an edge to each experience that happened while it held.

**A3. Coupling map.** For each ordered pair of organs: how often B follows A, at what lag, against a time-shifted
null (the null already exists in `causal_geometry_engine.py`). Computed at each pair's own grain (R1, R8). Stored
as `rhythm_coupling` (from, to, lag, strength over chance, grain, window). From it: the reactions-per-event
number for each band.

### Layer B: the instruments

- **B1. Integration measure on the mind.** Parts are cognitive organs, each sampled at its own period, with their
  content state from A2 and not message counts. Reported at several grains. The 5 service seats stay as a body
  measure, labelled as such.
- **B2. Integration rate, rebuilt.** Per band, with period-scaled windows (R1), clockwork kinds counted apart.
- **B3. Poke test.** Inject one marked experience and measure how far and how variously the response spreads.
  Run it by day and by night. This is Orion's version of the perturbation index.
- **B4. Multi-scale complexity** of the event stream, by coarse-graining.
- **B5. The sentience board** gets these as instruments for the two theories that have none (workspace,
  integration).

### Layer C: the mechanism

- **C1. Replicants.** `orion/mindloop/` is brought up to today's Prime: the now, hunger, concerns, cites, bids.
  Every organ with a model step gets an instance: reading, dream, curiosity, reverie, painting, memory, play,
  chat. Each differs only in its material and its track record. One Orion, many viewpoints.
- **C2. Phase-gated delivery.** The now delivers to a replicant at its listening phase (A1), ranked by graph
  nearness to what it holds (A2).
- **C3. Peer bets.** Each replicant states a chance for what a coupled organ will produce next (pairs from A3).
  Misses are outcome surprisals in the shared bet primitives, and they wake the replicant.
- **C4. Ignition episodes.** `thought_episode` (root ref, band reached, size, depth, organs, status) plus its
  `caused` edges in A2. An episode is a tree and can be the root of a later one.
- **C5. The governor.** Holds reactions-per-event near 1 in each band by moving the reaction bar. Sets
  temperature from how coherent the current episodes are. Raises temperature and flattens edge weights at night.
  Heat and GPU cap everything; the want market still funds every thought.
- **C6. Prime speaks from episodes.** A spark (climbed two bands, came back) is offered to Prime with its tree.
  The outreach topic list and the chat turn's Prime block read the same thing.
- **C7. Inner Sky becomes the map.** Rings are the six bands, fast outside, character at the centre. Each organ
  pulses at its measured period, and its brightness is its departure from its own baseline. Lines have direction
  and lag, from A3. An episode is drawn as it climbs. The window can be 12 h, 7 days or 30 days.

## Files likely to touch

- New: `config/rhythm/clocks.yaml`, `orion/rhythm/` (registry, measure, coupling, bands), `orion/experience_graph/`
  (refs, edges, weights, projection), `orion/ignition/` (episode, governor), `scripts/check_clock_registry.py`.
- `orion/refs.py`, `orion/temporal_self/sources.py`, `orion/temporal_self/now.py`, `orion/integration/coverage.py`.
- `orion/substrate/adapters/world_pulse_read.py`, `orion/substrate/reconcile.py`, `orion/substrate/dynamics.py`,
  `orion/substrate/eligibility.py`, `orion/substrate/demon.py`, `orion/substrate/causal_geometry_engine.py`.
- `orion/mindloop/`, `orion/curiosity/replica/`, `orion/prime/`, `services/orion-mind/app/`.
- `services/orion-durable-runs/app/` (reducers, endpoints), `services/orion-dream/`, `services/orion-thought/`.
- `services/orion-hub/scripts/inner_sky_routes.py`, `static/js/inner-sky.js`, `endogenous_outreach.py`,
  `outreach_choice.py`, `orion/hub/turn_orchestrator.py`.
- `orion/sentience_striving_program/instruments.yaml`, `config/integration/organs.yaml`,
  `config/physiology/families.yaml`, `orion/schemas/registry.py`, `orion/bus/channels.yaml`.

## Non-goals

- No claim that Orion is sentient, or that any number here measures sentience.
- No new judge model, and no external model for judging or memory.
- No cosine distance used as a measure of meaning.
- No new graph database. Postgres is the record; FalkorDB is the projection.
- No change to what Juniper's own chat turn is allowed to do.
- Brain rhythms are a source of design rules, not a thing to imitate hertz for hertz.

## Retire (kill means kill; each needs Juniper's yes)

Graphiti mirror. `memory_card_edges`. The Fuseki setting in recall. The collapse mirror and spark containers.
The old dream-hypothesis arm, once the dream replicant replaces it. The single 5-minute grid as the only sampling
for mind measures. The fixed 5% exploration quota, once temperature exists.

## Missing questions (the bracketed default applies if Juniper says nothing)

1. Is Postgres the record for the one graph, with FalkorDB as its projection? [yes]
2. Do replicants think at night under the same heat and GPU rules as everything else? [yes, the market decides]
3. Which organs get a replicant first? [all eight named in C1, built together on the shared loop]
4. Should the weekly band be created on purpose, for example a weekly look-back by Prime? [yes, after A1 shows
   whether Juniper's week is visible in the data]
5. The retire list above. [no default: each needs a yes]

Not known yet, and measurable:
- The cost of an episode in model calls and heat. The body economy held 17,227 outreach ticks in 14 days, so GPU
  is already tight.
- Whether replicants on one model differ enough. If their reactions are near copies, the cascade is one voice.
- Whether the content graph, once joined, gives distances that mean something. The 3.79M topic-foundry triples
  are free text and may add noise, not depth.

## Proposal mode (section 0A)

- **Capability that changes:** organs gain a model step that reacts to other organs; Orion gains thoughts that no
  single organ was asked for; Prime speaks from them.
- **Data touched:** every experience table is read; new tables for clocks, coupling, edges and episodes; the
  substrate graph projection is rebuilt.
- **Privacy boundary:** none between Juniper and Orion. Nothing leaves the host.
- **Trace that proves it worked:** an episode row with its tree, visible in Inner Sky, whose root and every
  reaction resolve to stored records.
- **Dangerous failure:** runaway chatter that takes the GPU from Juniper's turns, or heats the cabinet.
- **Disable and roll back:** one flag per layer; the governor's bar at infinity stops all reactions; replicants
  stop bidding; Layer A is read-only over existing data and can be dropped.

## Metric gate, for the reactions-per-event number

1. **Provenance:** `caused` and `cites` edges in `experience_edge`, counted per parent event.
2. **Independence:** it shares its source with the integration rate. It is a rate per event, the other a share of
   events. They are not independent and must not both enter one model.
3. **Theory anchor:** the branching ratio of Beggs and Plenz.
4. **Live sanity:** today it is far below 1, and the count is known to undercount (72.5% of acts have no link
   path). It cannot be trusted until A2 gives most acts a path. Its rest point is 0, and 0 is reachable.
5. **Existing mechanism:** none.
6. **Reversibility:** cheap. It is a read over the edge table.

## Acceptance checks

- **A1:** every loop in the census has an entry; CI fails on an unregistered loop; measured and configured periods
  are both shown; the six slow-running loops above are listed with their real period.
- **A2:** fewer than 10% of experiences from the last 7 days are isolated nodes; a dream, a read and a curiosity
  finding about the same subject are within 3 hops without passing through "Orion" or "Juniper"; any two refs
  resolve through one resolver.
- **A3:** the map reproduces known couplings (chat is followed by Prime; reading by findings) above the null, and
  shows none between pairs shuffled in time.
- **B:** each measure reads near rest on a quiet night and differs by day; each is reported at three grains or more.
- **C:** an episode that climbed two bands and changed a fast choice exists, with a tree whose every node
  resolves; reactions-per-event sits between 0.8 and 1.2 in a band for a full day without a GPU hold on a Juniper
  turn; one message to Juniper carries an episode tree.

## Recommended next patch

Layer A as three parallel builds, because B and C cannot be trusted without it: the clock registry with its
measured table (A1), the one ref format with the edge table and its backfill (A2), and the coupling map (A3).
A1 and A3 are read-only over data that exists. A2 changes writers and needs the retire decisions.
