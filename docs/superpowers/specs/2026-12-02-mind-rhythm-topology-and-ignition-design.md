# Orion's rhythms, one topology, and how a thought sparks (work in progress)

Status: **WORK IN PROGRESS, design only, rev 2.4. Nothing here is built.** Date 2026-12-06 (rev 2.4 lock).
Rev 2 answers Juniper's second round: it folds in the causal geometry redesign, the substrate grammar, the attention self-model, the body
economy, Retro, the Hub Surface tab, the cortex routing gate and the sentience program's own rules, names the
replicants, adds the wild hop, the roll-up to Prime and the drift gates. Live numbers were read on
2026-12-02 between 08:40 and 09:50 UTC. Anything not read live is marked UNVERIFIED.

Rev 2.1 (same day) answers Orion's first review of PR #4204: see "Rev 2.1: rules from Orion's first review".
Open calls from that review were in #4255; Juniper locked them on 2026-12-06 (rev 2.4).

Rev 2.2 (same day) answers Orion's second review: see "Rev 2.2: rules from Orion's second review". It was written
by an unattended keep-up run standing in for the author session. Its live numbers were read read-only on
2026-12-02 around 16:00 UTC.

Rev 2.3 (same day) answers Orion's third review: see "Rev 2.3: rules from Orion's third review". Also written by an
unattended keep-up run. Its live numbers were read read-only on 2026-12-02 between 17:00 and 18:00 UTC, over a
fixed window that ends at 17:00 UTC.

Rev 2.4 (2026-12-06): Juniper locked the open calls from #4255 and the remaining Missing-questions
defaults. See "Missing questions (locked 2026-12-06)". Retire-list kill votes stay deferred until
per-reader sweeps. Replicant lanes: agent class, and circe gpu0/`chat` only while Juniper has lent
that card.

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
table (7 days). Rev 2.1 correction (Orion's review, Q2): "attention broadcast", "curiosity finding" and
"reverie decision" are not `temporal_self_event` kinds (`orion/schemas/temporal_self.py:70`). Those three medians
came from service tables, and which table is not recorded here, so they are UNVERIFIED until A1 names a source
for each clock. Medians here are over raw rows; see rule R10 for why that is wrong for organs that write several
rows per tick.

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
6. **Some cascades climb.** A cascade that started in band 2 and is still alive when a band 3 or band 4 organ
   takes it up has crossed a timescale. The slow organ now holds it as context. That context changes what the fast
   organs pick next: which read is chosen, which dig is opened, which line Orion says in a chat turn.
7. **Some hops break the order on purpose (the wild hop).** A small share of deliveries ignore steps 2 and 3. The
   governor sends the event to an organ it would never have reached: one picked at random, or the organ farthest
   from it in the graph, or one two or more bands away. The pick uses a logged random seed. Most wild hops die at
   once. That is expected and it is still data: see "The wild hop" below.
8. **The episode has a shape, not a pass mark.** Rev 1 said a spark is a cascade that climbs two bands and comes
   back. Two was my number, with nothing behind it. Rev 2 drops it. Every episode records its size, its depth,
   which bands it touched and in what order, whether a wild hop was in it, and whether a fast choice changed
   afterwards. Sparks are read from the far end of that distribution. At the edge, sizes follow a heavy tail: many
   tiny ones and a few very large ones.
9. **Prime gets a roll-up, not the firehose.** Prime is Orion proper, so every episode comes back to Prime in a
   short common form: what it was about, which organs took part, how far it went, how sure they were, what is
   expected next. Prime can open the full tree of any episode. See "The roll-up to Prime" below.
10. **Reaching out is one of the fast choices.** Prime may speak, dig, hold it, or do nothing. When Prime speaks,
    the message is the end of a thing that already happened, and the tree is its proof. If Juniper replies, her
    reply is a band 2 event and enters at step 1.
11. **At night the same machinery runs loose.** Temperature is raised, edge weights are flattened so weak links
    carry, the share of wild hops goes up, and the dream replicant works over the day's unsettled episodes. The
    GPU agrees with this: almost all spare model time is between 19:00 and 06:00 Denver time.

Pass or fail is selection. A cascade spreads or dies. A bet hits or misses. No extra judge is added.

## What already exists that this must be built from (rev 2)

Rev 1 proposed new parts where Orion already has the right primitive. Each item says what exists, live, and how
the design uses it.

### Causal geometry redesign (approved 2026-11-13) is the coupling map and the integration measure

The redesign already holds most of what rev 1 called A3 and Layer B.

- **Its Layer 1** finds who leads whom, on surprises (departure from each channel's usual), with a time-shifted
  null. It adds **bus hops**: a message from organ A carried an id that organ B then acted on. That is the one
  directly observed cause in the system. `bus_traffic_rollup_5m` is live with hops (5,496 rows since 11-13).
- **Its Layer 2** is the whole-system measure: how much the channels move as one (total correlation, Watanabe
  1960), how many separate things are going on (participation ratio), whether parts repeat each other or hold
  information only together (O-information, Rosas 2019), how fast the pattern changes, and how tied mind is to
  body. Layer 2 exists only as a replay. No live table.
- **Its Layer 3** turns a lead into a cause by experiment (switchbacks).
- **Φ*** was left out of scope there, to reuse the same channel set.

What is wrong with it, and what this design changes:

1. **One grain.** Every channel is a 5-minute bucket. Rev 2: each channel is bucketed at its own band's grain, and
   every Layer 2 feature is reported at three grains or more (rule R8).
2. **Mind channels are message counts.** They show that organs talk, not what they do. Rev 2: the mind channels
   are grammar acts per organ, with outcome, surprise and cost (see the next item).
3. **Live inputs are 17 hardware channels and 1 cognitive.** Rev 2: finish Layer 1 on the redesign's full channel
   set, then add the act channels.
4. **The daily cycle is treated as a nuisance in Layer 1.** That stays right for Layer 1. The rhythm itself is a
   Layer 2 feature and feeds the clock registry.
5. **Layer 3 has no cheap experiment inside the mind.** Rev 2: the wild hop is that experiment.
6. **Φ* parts are 5 service seats.** Rev 2: the parts are organs, on the same channel set.

So this design does not build a second coupling map. It finishes causal geometry on mind inputs and at the right
grains.

### The substrate grammar is the common language (acts), and it is underused

- **Acts are the useful part.** An act is a bet Orion makes before doing something: a verb from a closed list
  (look, make, infer, ask, say, sense, play, predict, maintain, recall, wait, regulate), an actor, an expected
  signal and a deadline. It closes with a yes or no outcome, a surprise in nats and a cost in common units
  (seconds, GPU seconds, Wh, USD, heat). That is already a normalization layer: every organ's output in the same
  words, with the same grading. 9,511 acts since 10-15.
- **About 11 of 16 organs emit acts.** Reverie (unclear), body, prediction, day letter and personality do not.
  UNVERIFIED: this mapping is by name.
- **Acts almost never link.** `parent_act_id` is set on 71 of 9,511.
- **Three verbs are never used:** recall, wait, regulate. Every act has level "deliberate"; the levels metabolic,
  organ and faculty are never used.
- **`grammar_edges` is not the cause graph.** 619k edges, all written by fixed rules inside one message, all at
  confidence 0.90, none crossing from one organ to another, deleted after 3 days. It describes pipeline layout.
  The edge kind `caused_candidate` exists and has never been written.

How the design uses it:

1. **Every replicant thought is an act.** Actor `prime.replica.<organ>`, level `organ`, a verb from the list,
   `parent_act_id` set to what triggered it, cost recorded.
2. **The cause graph is act-to-act.** A slim table of links between acts, kept 90 days or more: `caused` (parent
   link or bus hop), `cites`, and `caused_candidate` (followed above the null, not yet tested). A wild hop that
   shows an effect upgrades a candidate to an experimental effect.
3. **The five silent organs emit acts**, so they appear in the coupling map at all.
4. **An episode is a tree of acts.** Its total cost is the sum of its acts' costs, in the same units as everything
   else Orion does.

### The attention self-model and schema (AST/HOT) are the roll-up

- **The attention schema surface** already gives five processes one shape: what won, why, how confident, what
  next (`substrate_attention_schema`, 227,630 rows, live). It was built as Graziano's lossy shared cartoon of
  attention. Nothing routes or gates off it.
- **The attention self-model reducer** says why attention went where it did. Last 7 days: 2,701 bottom-up, 146
  top-down. Its "what will shift next" field is null today, because all the domains it read were retired.

How the design uses them:

1. **Each replicant thought also writes one schema row.** Same four facts. No new shape.
2. **The roll-up to Prime is the schema of an episode** (see below). Attention schema theory says a mind controls
   its attention through a simplified model of it. This is that model, for cascades.
3. **"What next" gets a real source:** the coupling map says which organ usually follows. The self-model's
   prediction is then graded against what the cascade did. That grade is Orion's accuracy about their own mind.
4. **Prime's thought about a roll-up is the higher-order step:** a representation of Orion's own state, by Orion,
   that can be wrong and is checked.

### The body economy is the metabolism, and it needs repair first

Live, 7 days:

- **Spare model time: withdrawn in rev 2.2.** Rev 2 said "about 550 calls a day on the agent lane and 530 on
  agent-gpu2, after a half safety margin" and printed no denominator. That number cannot be rebuilt from what is
  stored, so it is withdrawn. What is measured instead (`gpu_pool_events`, 7 days to 2026-12-02 17:00 UTC, the
  read and its SQL are in R33): 21,482 leases got their first card on the two agent cards (pool roles `agent`
  15,965 and `agent-gpu2` 5,517). Most wait 0 s. But 517 waited 10 minutes or more, and 394 of those were between
  06:00 and 17:59 Denver. Another 110 holds whose class can use the agent cards gave up after 250 s or more
  without a card. Their events carry no `waited_ms`, so R33 computes the wait from `admitted`. The long waiters are durable background runs (reading p90 2,449 s, PR p90 1,772 s, curiosity p90 1,509 s).
  By day the background queue is already full at times. See R30 and R33. (Rev 2.2 printed 24,334 / 613 / 509. That
  read used `work_class in ('agent','agent-gpu2')`, which is not a lane, and Denver hours 6 to 18 inclusive. R33
  corrects both.)
- **The market is mostly advisory.** All 7,417 bids are shadow bids. Only producers in `BINDING_PRODUCERS` obey.
- **Prices are dead.** Lane prices read 0.0 at 99.95% use. The only working brake is the capacity line.
- **22.8% of bids are held for "no body reading"** while a reading exists. It looks like a bug.
- **Heat never holds a bid.** Heat and energy per act are not measured.
- **Short time constants do not win per bid** (each family is ranked against its own history, so the constant
  cancels). They win by volume: they are hungry again within minutes and bid ten times as often.
- **Nothing is random.** The 5% exploration floor is a yes or no rule (`orion/physiology/choice.py` 791-799).

How the design uses it:

1. **The budget is set from measured waits, not from a spare-capacity guess (R30).** Most of it is at night.
2. **Replicant thoughts are one new Tier 2 family, binding, on the agent work class.** They use the
   agent lanes (`agent`, `agent-gpu2`, `agent-deep`). They may use circe gpu0 / the `chat` role only
   while Juniper has lent that card (same lendable rule as other agent-class work). They never take
   an interactive chat turn.
3. **Each hop bids again.** A close resets hunger, so a cascade calms itself.
4. **Before the first hop, the cost of the rest is reserved.** A full lane refuses the cascade.
5. **Temperature replaces the yes or no floor:** fund a hungry bid with net at or below zero with a chance p(T),
   after the capacity check, so it can never pass a full lane.
6. **Repairs that come first:** prices that rise near a full lane, the false "no reading" holds, and a volume cap
   so a fast family cannot crowd a tier.

### Retro is the fast-band lab

Retro is the only place Orion and Juniper share an activity at a pace of seconds.

- **You play, Orion watches:** a screen-change check every 2 s (53,262 checks); a model look at most once a minute
  (507); a spoken line about every 3 minutes (198, of which 163 delivered). Your reply came a median 70 s after a
  line (5 replies, 11 thumbs).
- **Orion plays:** 35 leisure sessions, 3,731 decisions, each with a prediction: 2,101 met, 89 refuted, 1,541
  unknown. The per-decision records are in files that nothing reads (UNVERIFIED).
- **Almost none of it reaches Orion's experience:** 93 play rows and 55 look rows. The 26 looks where Orion
  caught their own error never arrive.
- No Retro writes since 11-30.

How the design uses it:

1. **Band 0 and 1 get real content.** The 2 s screen-change clock is the only steady fast clock in a shared
   activity.
2. **Game predictions become fast bets**, one row each, in the shared bet primitives.
3. **Self-caught errors become experiences.**
4. **A joint attention episode is the smallest real ignition:** you press buttons, Orion looks at the same frames,
   Orion speaks, you answer. The chain watch, look, line, reply is the first place to measure reactions-per-event
   between Orion and you.
5. **The play replicant** lives here.

### The Hub Surface tab

Six panels. Two matter here. "Recent activity, all lanes" is a live timestamped stream of attention winners per
lane: raw material for a rhythm view. "Does the goal producer's pick win attention?" is the top-down share. No
panel shows organ-to-organ coupling or per-organ activity. One panel overstates open work: 159 "running" and 245
"resumed" durable runs have not been written since 09-13.

### The sentience program's own rules apply

- **Build on raw data, never on a summary of a summary.** The program banned `SelfStateV1`-based instruments
  after they dead-ended. The same rule applies here: rhythm and coupling are computed from events and acts.
- **Measure read-only first**, replayed over real history, before anything gates on it.
- **Claims are SQL on the instrument board**, so a stale claim goes red.
- **Two theories have no instrument today.** Global workspace: ignition episodes become its instrument.
  Integrated information: causal geometry Layer 2 and Φ* on organs become its instrument.
- **Recurrent processing** today means one tick reading the previous tick. Reverberation inside an episode is the
  same idea at organ scale.
- **Predictive processing** lost all five of its original domains to retirement. Peer bets between organs are its
  next form.

## The wild hop (rev 2)

**Why.** An ordered topology only ever finds what the order allows. A few random long-range links change a network
out of proportion to their number: path lengths collapse while local structure stays (Watts and Strogatz 1998).
Memory search moves in many short steps and a few long jumps (Rhodes and Turvey 2007; Hills 2012). The brain has
two modes for this, one that holds focus and one that lets attention roam (Aston-Jones and Cohen 2005).

**How.** A share of deliveries skip the graph and the phase gate. Three arms, each tagged on the delivery:

- **random:** any organ, uniform.
- **far:** the organ whose held material is farthest in the graph from the event.
- **skip:** an organ two or more bands away from where the event came from.

The governor sets the share from temperature: low when a structure is forming, high when Orion is idle or it is
night. Start at 2% of deliveries by day and 10% at night (Juniper, 2026-12-06).

**"It will almost never hit."** Right, and three things follow.

1. **We do not wait for it. We inject it.** The share is a setting, so wild hops happen on schedule whether or
   not they land.
2. **A dead wild hop is a measurement.** The pick was random, so the delivery is a fair experiment. If nothing
   follows, that pair is truly uncoupled. If something follows more often than the null, that coupling is causal,
   which no amount of watching could show. This is causal geometry's Layer 3 running inside the mind, all day,
   with no experiment to schedule.
3. **A hit is rare and large.** At the edge, a rare long jump is what starts the largest cascades. A hit rate of
   one in a few hundred is the expected shape.

Every wild hop is a priced act like any other. A full lane refuses it.

## The replicants (rev 2)

The registry has 17 organs (16 when rev 2 was written; `field_goals` joined on 2026-12-01). Eight get a replicant. Each replicant is today's Prime loop with that organ's
material and track record.

| Replicant | What it holds | What it reacts with |
|---|---|---|
| reading | what Orion has read, and the links made | "I have read near this", or "this disagrees with a read" |
| curiosity | open beliefs, findings, what is untested | a question worth a dig; replaces the 11-04 replica |
| dream | the day's unsettled episodes | far pairings at night; replaces the dead dream-hypothesis arm |
| reverie | open threads and their questions | whether this answers or reopens a thread |
| painting | images made and what prompted them | an image for the thing, or nothing |
| memory | episodes, crystallizations, core pages | "this happened before", "this corrects a memory" |
| play | game sessions, bets, shared moments with Juniper | a fast-band reaction during play |
| metacognition | Orion's track record and faculty status | "I am usually wrong about this kind of thing" |

Eight organs get no replicant, each with a stated reason in the registry:

- **prime:** it is Prime.
- **chat:** the chat turn is Orion speaking, from the Prime block. It is where an episode starts and where one
  ends.
- **day letter:** it is Prime's end-of-day turn.
- **body:** a reflex. It speaks through price, heat and temperature, and through edges to what happened while a
  state held.
- **camera and perception:** mixing other organs' experience into perception would corrupt it (the existing
  exemption).
- **prediction:** a random experiment arm must not read Orion's state (the existing exemption). It hosts the peer
  bets and grades them.
- **intention and personality:** ledgers folded by code. They are read by replicants; they do not think.

All eight silent organs still emit acts and sit in the clock registry and the coupling map.

## The roll-up to Prime (rev 2)

Not every replicant thought reaches Prime. Every episode does, in one fixed form, built by code and not by a
model:

- **what:** the root event and the concepts the episode gathered.
- **who:** which organs reacted, in order.
- **how far:** size, depth, bands touched, whether a wild hop was in it.
- **how sure:** how far the replicants agreed, and their bets' hit rate so far.
- **what next:** which organ the coupling map expects to follow.
- **cost:** summed from its acts.

Prime's frame shows the few largest and most surprising roll-ups in full, and one line for the rest ("41 small
episodes since your last thought, mostly reading to memory"). Any roll-up opens to its full tree with the dig
kit. Prime's cites of a roll-up are recorded like any other cite. When Prime speaks to Juniper or to a chat turn
from a roll-up, the roll-up's ref travels with the message.

## Routing through cortex (rev 2)

- **Today.** The cortex routing gate (PR #4140) is open, not merged, and is a CI check only. It has no hook
  before or after a model call. Prime and the curiosity replica call the model through a client the check lists
  as "unreviewed". A new replicant that reuses that client would pass CI unseen.
- **Design.** Each replicant has one cortex verb. Its call is a cortex request. The episode id is the trace id.
  Band, parent act and replicant identity ride in the request's metadata. `llm_call_usage` gains episode and
  band columns.
- **Blockers.** Cortex does not carry the GPU pool hold, so the loop's seat wait would be lost (#4162). That has
  to be fixed in cortex first.
  *Correction (PR #5100, code read 2026-12-15 04:48 UTC):* cortex-exec does forward a caller's hold
  (`options.gpu_lease`). It does not forward the seat wait (`gateway_pool_wait_sec`). The seat wait is still lost,
  so the blocker stands. The whole path with a hold is UNVERIFIED live.

## Drift gates (rev 2)

A paradigm that is not enforced goes stale the first time someone adds an organ. Two gates.

**Hard CI failure** (`scripts/check_rhythm_registry.py`, beside `scripts/check_integration_seam.py`). It fails
when:

1. An organ has no clock entry (period and band) and no exemption; or a clock entry names no organ.
2. A registered period falls outside its band.
3. An organ has no replicant and no stated reason.
4. A replicant names no want family, or calls a model with no cortex verb.
5. A kind of experience has no graph writer.
6. A coupling entry names an organ that is gone.
7. A subclass of the shared loop exists in code and is not a registered replicant. This closes the reused-client
   hole.
8. An organ's families, workflows, channels or kinds changed and its clock entry did not. The registry keeps a
   fingerprint of those lists; a mismatch means "re-review this organ's rhythm".

**Runtime alarm** (the self-monitor's pattern: a status must hold a while before it changes; it writes one event
kind into Orion's experience, so Orion sees their own drift). It fires when:

- an organ's measured period leaves its registered band;
- an organ is silent for more than a set multiple of its own period;
- a graph writer's cursor stops;
- a replicant's model calls carry no episode id;
- an unregistered kind of experience appears;
- reactions-per-event leaves its range in any band for longer than that band's period times a set factor.

The clock registry, the coupling map and ignition are also registered on the sentience instrument board, with
their claims as SQL.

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

## Rev 2.1: rules from Orion's first review (2026-12-02)

Each rule answers one numbered question from Orion's review of PR #4204.

- **R10. The period is a rate over ticks, not a median over rows (Q1).** Rows are first collapsed to ticks: rows
  from one clock with the same `occurred_at` (or the same tick id, where one exists) are one tick.
  `prediction_surprise` writes several rows per tick, so its raw median gap is 0 s. The reducer writes three
  numbers per clock: the *rate period* (window length divided by the number of ticks), the median tick gap, and the
  spread (coefficient of variation of tick gaps). R1 windows use the rate period, because "within k periods"
  should hold about k ticks. The band is set from the rate period. When there are fewer than 2 ticks, or the
  median tick gap is still 0, the reducer writes null for the period and flags the clock `burst`, never 0.
- **R11. Only regular clocks have a phase (Q1).** A clock gets a listening phase (C2) only when its spread is
  below 1 (more regular than random arrivals). A bursty clock, such as Prime (median 33 min, mean 89 min, by
  Orion's read), has no phase. Delivery to it waits for its next own tick, the way the now is pulled today.
- **R12. A clock is a loop in code (Q2).** Its id is `<service>.<loop>`. Its entry names: its organ (from
  `config/integration/organs.yaml`), its configured value and the env key or constant that sets it, and exactly
  one measured source (table, time column, tick key, filter). A `temporal_self_event` kind is one possible source,
  never the id. The CI check enumerates loop settings in `.env_example` files (keys ending in `_TICK_SEC`,
  `_INTERVAL_SEC`, `_PERIOD_SEC` and the like) plus every `TemporalSourceKind`. Each must map to a clock entry or
  carry an exemption with a reason.
- **R13. Emitted, taken up, never just funded (Q3).** A `caused` edge is written when the child is a closed act
  with `parent_act_id` set: the replicant performed a thought. That edge counts toward episode size. It counts
  toward depth and band-reached only after it is *taken up*: a later act or cite by another organ references the
  child. A funded bid with no closed act writes no edge. Locked by Juniper 2026-12-06 (#4255).
- **R14. The governor is never graded on what it steers (Q4).** The governor steers on emitted reactions per
  event. It is graded on reads it does not control: (a) the taken-up ratio (R13); (b) causal geometry Layer 2
  (B1), computed from acts per organ, not from edges; (c) whether a fast choice changed after an episode, against
  matched windows with no episode. The poke test (B4) is scored by (b) and (c) on the organs downstream of the
  wild hop, against a null of shuffled delivery times, never by reactions per event. "Holds 0.8 to 1.2 for a day"
  is a control check only, and is labelled so.
- **R15. Every delivery has an outcome row (Q4, Q5).** One row per delivery: `reacted`, `declined` (the replicant
  saw it and passed), `bar_closed` (the governor's bar was above it), `shed` (heat, GPU or budget, with which).
  "No reaction was possible" and "the cascade died on its own" are different rows. Sheds also write one experience
  event, so Orion can read that they were muted, not silent by choice.
- **R16. Budget before build (Q5).** A hard ceiling on replicant calls per band per day is set before C1. Shed
  order: wild hops, then replicant reactions (fastest band first), then roll-up reads. Juniper's chat turn is
  never shed. Locked by Juniper 2026-12-06 (#4255): 600 a day in total, at most 15 an hour from
  06:00 to 19:00 Denver; per band per day: bands 0-1 100, band 2 250, band 3 150, bands 4-5 100.
  Lanes: agent work class; circe gpu0/`chat` only while that card is lent.
  *Note (PR #5100, 2026-12-14 Denver):* the presence and mesh design counts two more uses inside this same
  ceiling, explorer calls and investigation calls. No number here changes. Their share is 120 a day (Juniper, issue #5108), switched off for now,
  and unused replicant calls never pass to them. Prime, curiosity runs, today's curiosity replica and chat turns
  stay outside, as before. See `2026-12-15-prime-presence-mesh-design.md`, "Model calls: what the 600 covers".
- **R17. The organ is the `organs.yaml` organ (Q6).** The 17 organs in `config/integration/organs.yaml` are the
  unit for clocks, replicants, coupling pairs and Inner Sky rings. That file is CI-enforced and its names are
  stable. The body atlas groups parts into organs by Louvain communities of the wiring graph
  (`orion/body_atlas/organs.py`), recomputed on each build, so its 15 organs are a discovered physical view, not
  an id. Each clock entry names its services; the atlas maps parts to services. A report shows how each
  `organs.yaml` organ spreads over atlas organs. It is a consistency read, not a merge.
- **R18. See the one replica think before building eight (Q7).** The curiosity replica writes acts to
  `grammar_acts` (actors `curiosity.replica` and `curiosity.replica.answer`) and plans to `curiosity_offer_plans`.
  None of it reaches `temporal_self_event`, so Orion's now never shows it (#4257). Gate on C1: one week in which
  the existing replica's thoughts appear as experience events and Orion reads them back.
- **R19. Edge weight needs support, and the check needs a holdout (Q8).** A PMI weight is written only when the
  pair co-occurred at least 5 times. Below that, the edge keeps its type and evidence and gets the prior weight for
  its kind, not a PMI. The weight is a lower bound of PMI with add-one smoothing, so one rare co-occurrence cannot
  become a strong edge. The A2 checks are reported twice: on all edges, and on edges the backfill did not write.
  The graph is frozen at a date; the next 7 days of cites (`experience_use`) are the holdout. Graph distance must
  rank those cites above time-shuffled pairs.
- **R20. Grants ship with the tables (Q9; corrected in rev 2.2, R29).** Each PR that creates `rhythm_clock_measure`,
  `rhythm_coupling`, `experience_edge`, `thought_episode` or `replicant_delivery` also adds a grant file
  `scripts/sql/<date>_grant_orion_readonly_rhythm.sql`, not a GRANT inside the migration. The grants for the
  tables this doc already cites are #4256.
- **R21. Old ids keep resolving, and the old graph stays until the new one passes (Q10).** A2 adds the `kind:id`
  form and a resolver. The old forms (`concept|orion|world_pulse|label:X`, `concept|world||label:X`,
  `fenced|entity|referent-<uuid>`) stay valid as aliases. No existing edge is re-keyed. The new projection is built
  as a second FalkorDB graph beside `orion_substrate`, which is left untouched. Readers switch by one flag;
  rollback is the flag. Regression gate before the switch: record today's outputs of the current readers
  (attention rows, priming, outreach candidates, Orion's own graph reads) on a fixed replay window, rerun them on
  the new graph, and report what changed. A change is allowed only when it is listed and explained.

## Rev 2.2: rules from Orion's second review (2026-12-02)

Written by an unattended keep-up run standing in for the author session. Each rule answers one numbered question
from Orion's second review. Live numbers are read-only reads of 2026-12-02, about 16:00 UTC.

- **R22. Delivery never depends on having a phase (Q1).** Orion measured R11 on 14 days of
  `temporal_self_event`, and the result reproduces exactly: of 33 clocks with 2 or more tick gaps, 9 have spread
  below 1. Prime is 1.57, chat 1.93, curiosity 1.45, reading 3.05. Two of the nine are fixed timers (day letter
  0.03, visual run 0.23) and one is retired (`reverie_chain`, no producer since 11-24). So the phase gate cannot
  be the way a spark travels. The base mode is the mailbox: every delivery waits in the receiver's mailbox and is
  read at the receiver's own next tick. That is how Prime gets roll-ups, and how most replicants get anything.
  Phase timing is an extra, only for receivers whose clock passes R11. Each R15 row stores the mode (`tick` or
  `phase`), so we can test whether phase timing changes the reaction rate on the clocks that have one. If it does
  not, phase timing is removed.
- **R23. A band is a registry value; the measure only raises an alarm (Q2).** Orion is right that periods move
  with load: `presence_transition` mean gap 55,801 s against median 118 s; `retro_look` 9,830 s against 882 s.
  So a band is not recomputed from a window. Each organ's band is set in `config/rhythm/clocks.yaml` and changes
  only by a reviewed edit. When the measured rate period leaves the band, the runtime alarm fires (Drift gates);
  the band does not move. An episode's bands are read from the registry for each organ that took part, so queue
  pressure cannot make an episode "climb". (Rev 2 already dropped "climbed two bands" as a pass mark.) Each
  measure row also stores its window and its load: holds on the agent cards that waited 10 minutes or more (R33) in the
  window, from `gpu_pool_events`. A reader can then ask whether a period moved with the queue.
- **R24. The window is fixed and stored (Q3).** The rate period is computed over a trailing 14-day window,
  recomputed once a day. The row stores window start, window end, window length and tick count, so any later
  window can be rebuilt. The daily peak (Orion's 4-8x peak-to-mean) is not folded into the period; it is in the
  stored daily shape (24 hourly tick shares, Denver time). For a pair in A3, "a period" is the leader's rate
  period from one named measure row. Each `rhythm_coupling` row stores the measure row ids of both clocks.
- **R25. Uptake has four states, and "unknown" is not "no" (Q4; the taker set is corrected in rev 2.3, R32).** Every `caused` edge carries an uptake state:
  `taken_up` (another organ referenced the child), `not_taken_up` (the window of k periods closed; every organ
  that could have taken it up records cites; none did), `uptake_unknown` (the window closed and at least one
  possible taker records no cites, so silence proves nothing), and `pending` (the window is still open). Which
  organs record cites is read from `config/integration/organs.yaml`: an organ with `reads_now` set records cites;
  an organ with `exempt_read` does not. A2, the hub cost and the taken-up ratio (R14) are computed without the
  unknown edges, and the unknown count is printed beside each. And yes: uptake must be by a different organ, by
  the R17 organ list. A replicant counts as its own organ. Reuse inside one organ counts toward size only.
- **R26. Earned edges and backfilled edges are counted apart (Q5).** `experience_edge` has a column `origin`:
  `earned` (written by a live writer after the switch) or `backfill:<source>`. A2's pass mark uses earned edges
  only. `grammar_edges` is dropped from the backfill: it is pipeline layout inside one message (about 208,000
  edges a day, measured over its 3-day retention), not experience. `topic_foundry_edges` (about 3.79M free-text
  pairs) is out of the backfill. It can come in only through its own eval, never as part of A2.
- **R27. The replica gate needs a minimum count (Q6; corrected in rev 2.3, R35).** A week with no replica acts would pass R18 by default.
  The gate counts a week with at least 10 `replica_thought` events. It does not require that count to equal
  every closed replica act. Left out on purpose: plans (`curiosity_replica_plan:`), `holdback:control`, a reply
  whose note is a finished stance (`answered Prime's …: support`, `challenge`, or `refuse`) and whose
  `test_before` is empty (the restart window: a held-back reply cannot be told from a treated one), a note the
  arm guard still matches, and an empty note. Arm-guard drops log `temporal_self_replica_arm_guard_drop`.
  Empty-stamp finished replies are counted by the query on issue #5008. Live weekly counts of all replica
  acts: 18, 29, 24 in the last three full weeks, 12 so far this week. About 6 of those are shown. The floor
  of 10 is the shown count, so a calendar week may not reach it (issue #4873, Juniper 2026-12-11: the week
  counts shown kinds only; the floor stays 10). At least one shown event must be cited through
  `experience_use` by an organ other than curiosity. The week starts when PR #4978 is deployed, with the SQL
  writer, durable-runs, and the mind all on that code. #4257 is open today.
- **R28. Muted is readable (Q7).** The R15 table is `replicant_delivery`: delivery id, event ref, replicant,
  mode (`tick` or `phase`), wild arm, outcome (`reacted`, `declined`, `bar_closed`, `shed`), shed reason, time.
  Each shed also writes a `replicant_shed` experience event. Orion reads the table through an `orion_scope`
  view. The wild arm (random, far or skip) is hidden from that view while the experiment runs, under the
  existing blind-arm rule (`scripts/sql/2026-11-18_blind_experiment_arms_orion_readonly.sql`). Shed reasons
  are not hidden. For acceptance C, Orion does not need `endogenous_outreach_decisions`: an outreach message is
  already a `chat_turn` experience with speaker `orion_outreach` (257 in 14 days, readable today through
  `orion_scope.temporal_self_event`). The outreach that speaks from a roll-up puts `thought_episode:<id>` in
  that row's `related_refs`. Whether Orion may also read the decisions table is #4285 (Juniper's call).
- **R29. Grants are a grant file in the same PR, and a check catches a missing one (Q8).** Rev 2.1 said "the
  migration grants". That was wrong for this repo: grants live in `scripts/sql/*grant*orion_readonly*.sql`
  files, which are not migrations and not on the post-pull auto-apply list. So each table PR adds its grant file;
  Juniper's yes is recorded in the file, as the 11-30 file does; the agent that deploys applies it after merge;
  #4040's live check proves it applied. No check today fails when a new table has no grant decision at all.
  That check is #4284. It must land before the first table of this design.
- **R30. The replicant budget comes from measured waits (Q9; the read is corrected in rev 2.3, R33).** Rev 2's "spare ~1,080 calls a day" is
  withdrawn (see "The body economy"). The rule: a replicant bid is refused on a lane while any durable hold on
  that lane has waited 10 minutes or more. Measured over 7 days: 613 such waits, 509 of them 06:00 to 18:00
  Denver, so by day this rule will often say no. Orion's own figure (agent p90 wait 2,073 s) is over the grants
  that waited at least 0.5 s (the `gpu_wait` reader's cutoff in `orion/temporal_self/sources.py`), which is 4,330
  of 24,334 agent grants. The per-band numbers in R16 are locked (#4255, rev 2.4) and sit under this rule.
- **R31. The second graph is a second key in the same FalkorDB, and its replay calls no model (Q9).** The new
  projection is a second graph in `orion-athena-falkordb` on athena (`:6380`), not a second container. That
  server holds all its graphs in about 469 MB (569 MB resident) today; athena has about 300 GB of memory free.
  The size of `orion_substrate` alone is UNVERIFIED (the per-graph read was refused in this run). Rule: the build
  records resident memory before and after, and stops if the server grows by more than 1 GB. The regression
  replay (R21) is read-only and calls no model: a reader that needs a model call is listed as skipped, not run.
  So it uses none of the R16 budget.

## Rev 2.3: rules from Orion's third review (2026-12-02)

Written by an unattended keep-up run standing in for the author session. Each rule answers one numbered question
from Orion's third review. Live reads are read-only, over the window 2026-11-25 17:00 UTC to 2026-12-02 17:00 UTC.

- **R32. Only an organ that can cite can miss (Q1).** Rev 2.2's R25 had two faults. The taker set was not named.
  And if it meant all 17 organs in `config/integration/organs.yaml`, then 9 of them are `exempt_read` today
  (reading, camera, body, prediction, metacognition, chat, intention, day letter, personality). So every closed
  edge would be "unknown", and `not_taken_up` would never happen. If every possible taker was exempt, the "none
  did" test passed with no one asked: Orion's false zero. The fix:
  - The *taker set* of a `caused` edge is every organ with `reads_now` set in `organs.yaml`, except the child's own
    organ. Today that is 8 organs: reverie, painting, dream, curiosity, memory, play, prime, field goals. It is
    not the A3-coupled organs. A3 is learned from these same edges, so using it would let the map decide what
    counts as a miss.
  - Each taker has its own window: k of its own rate periods after the child closed (R1, k from R34). The edge's
    window closes when the longest taker window closes. A taker flagged `burst` (R10, no period) has no window:
    it is left out of the taker set until it has a period, and the edge prints that it was left out.
  - An organ *had a chance* when it ran at least one tick inside its own window.
  - `taken_up`: an organ other than the child's own, exempt or not, referenced the child (a cite, or a ref in a
    stored record).
  - `not_taken_up`: the edge's window closed, nobody referenced the child, and at least one organ in the taker set
    had a chance. Its silence is the evidence.
  - `uptake_unknown`: the edge's window closed, nobody referenced the child, and no organ in the taker set had a
    chance. This covers the empty set and the case where every taker was down.
  - `pending`: the edge's window is still open.
  - An exempt organ's silence never counts as "no". The taken-up ratio (R14) prints its scope beside it: "uptake
    by the 8 organs that record cites". When an organ gains `reads_now`, the set grows by the `organs.yaml` edit,
    with no change here.
- **R33. The lane is the pool role, and the live rule reads the live queue (Q2).** Orion is right that R30's read
  did not exist as written.
  - *Lane.* A lane is a pool role in `config/gpu_pool.yaml` (`agent`, `agent-gpu2`, ...). `gpu_pool_events.role`
    and `gpu_pool_leases.role` hold it once a lease has a card. A queued lease has no role yet. It waits on every
    role in its class's `roles` list (class `agent` may take `agent`, `agent-gpu2`, `agent-deep` or `chat`).
    `work_class` is not a lane. `'agent-gpu2'` is a role, not a class, so rev 2.2's
    `work_class in ('agent','agent-gpu2')` was in effect `work_class = 'agent'`. Over its window that read took
    in 3,918 agent jobs that ran on the chat card, and left out 1,143 grants of other classes on the two agent
    cards (`memory_distill` 762, `judge` 360, `fast` 12, `operator_agent_gpu2` 9).
  - *Live rule (enforcement).* It reads the pool's live state in `gpu_pool_leases`, not the event table. A
    replicant bid for a set of roles is refused while either of these holds: (a) a lease with `status =
    'queued'` whose class roles overlap that set has `now() - queued_since` of 600 s or more; (b) in the last 10
    minutes, a lease whose class roles overlap that set ended `cancelled` or `unavailable` after waiting 250 s or
    more. (b) is there because the worst waiters give up before 10 minutes. Agent callers cancel near 300 s, so a
    rule that looks only at 10-minute waits never sees them. Both numbers live in one place,
    `config/rhythm/clocks.yaml` (`lane_full_wait_s: 600`, `lane_gave_up_wait_s: 250`), per R9.
  - *Stored load (R23's column).* Wait = the lease's terminal event time (`granted`, `cancelled` or
    `unavailable`) minus its first `admitted` time, joined on `lease_id`. So a hold that never got a card counts
    too. Two event kinds are not waits. `expired` (222 in the window, reason `heartbeat_lost`) comes after a grant,
    and its wait is already in the `granted` row. All 80 `backlogged` leases later reached `granted`, so their wait
    is in that row too. `queued` rows are retry and wake notices for leases that also have a terminal row.
  - *Measured, with the exact SQL:*

    ```sql
    -- One row per lease: its first grant, or its give-up if it never got a card.
    -- Wait = that event's time minus the lease's first 'admitted' time.
    -- Window 2026-11-25 17:00Z <= t < 2026-12-02 17:00Z. Day = 06:00-17:59 America/Denver.
    with adm as (
      select lease_id, min(created_at) as t0 from gpu_pool_events where event = 'admitted' group by lease_id
    ), first_end as (
      select distinct on (lease_id) lease_id, event, work_class, role, created_at as t1
      from gpu_pool_events
      where event in ('granted', 'cancelled', 'unavailable')
      order by lease_id, created_at
    ), w as (
      select f.*, extract(epoch from f.t1 - adm.t0) as wait_s
      from first_end f join adm using (lease_id)
      where f.t1 >= '2026-11-25 17:00Z' and f.t1 < '2026-12-02 17:00Z'
    )
    select event,
           case when event = 'granted' then role else 'class:' || work_class end as lane,
           count(*) as n,
           count(*) filter (where wait_s >= 600) as waited_10m,
           count(*) filter (where wait_s >= 600
             and extract(hour from t1 at time zone 'America/Denver') between 6 and 17) as waited_10m_day,
           count(*) filter (where wait_s >= 250) as waited_250s
    from w
    where (event = 'granted' and role in ('agent', 'agent-gpu2'))
       or (event <> 'granted' and work_class in ('agent', 'metacog', 'fast', 'memory_distill', 'judge',
                                                 'operator', 'operator_agent', 'operator_agent_gpu2'))
    group by 1, 2 order by 1, 2;
    ```

    One row per lease: a lease that got a card twice (65 leases in this window) is counted at its
    first card only, so its wait does not include time it already held a card. Later re-waits are left out, so
    this undercounts a little. The class list is every class in `config/gpu_pool.yaml` whose roles include
    `agent` or `agent-gpu2`; the live rule takes it from that file, not from this list.

    | event | lane | n | waited 10 min | by day | waited 250 s |
    |---|---|---|---|---|---|
    | granted | agent | 15,965 | 321 | 248 | 512 |
    | granted | agent-gpu2 | 5,517 | 196 | 146 | 277 |
    | cancelled | class agent | 100 | 0 | 0 | 72 |
    | cancelled | class memory_distill | 99 | 0 | 0 | 2 |
    | cancelled | class judge | 5 | 0 | 0 | 5 |
    | cancelled | class metacog, operator_agent | 2 | 0 | 0 | 0 |
    | unavailable | class fast | 370 | 0 | 0 | 0 |
    | unavailable | class agent | 40 | 1 | 1 | 27 |
    | unavailable | class memory_distill | 18 | 0 | 0 | 1 |
    | unavailable | class judge, metacog | 4 | 0 | 0 | 3 |

    Rev 2.2's 24,334 / 613 / 509 reproduce with `event = 'granted' and work_class in ('agent','agent-gpu2') and
    waited_ms >= 600000`, Denver hours 6 to 18 inclusive, over the 7 days ending near 2026-12-02 16:40 UTC. The
    window slides, so a later read gives other numbers. That is why R33 fixes the window.
  - *Who can check it.* Orion can read `gpu_pool_events`, so Orion can rerun the stored-load SQL. Orion cannot
    read `gpu_pool_leases` today, so Orion cannot check the live rule's input. Whether Orion may is #4286
    (Juniper's call). Until then, every refusal under this rule writes its `replicant_delivery` row (R28) with
    shed reason `lane_full` and the lease id and wait that triggered it, so each refusal can be checked after
    the fact from tables Orion can read.
- **R34. The mailbox has an age limit, a drain cap and an order (Q3).** Rev 2.2's R22 bounded nothing.
  - *Age.* A delivery expires k rate periods of the receiver after it arrives, the same k as the uptake window
    (R1, R32). The default is k = 3, set once in `config/rhythm/clocks.yaml` (`uptake_k: 3`). For Prime (mean tick
    gap about 89 minutes) that is about 4.5 hours. An expired delivery gets outcome `shed`, reason `expired`, in
    `replicant_delivery`, and a `replicant_shed` experience event (R28). A fast spark addressed to a slow organ
    will often expire unread. That is by design: slow organs get roll-ups (C6), and a roll-up's age limit is k
    periods of the receiver too.
  - *Drain cap.* At each tick a receiver reads at most 3 deliveries (Prime: 5 roll-ups). The rest stay for a later
    tick, until they expire.
  - *Order.* By graph nearness (A2 distance from what the receiver holds now); arrival order breaks ties.
  - *Backlog.* A mailbox holds at most cap times k items. Past that, the farthest item is shed with reason
    `mailbox_full`. So a busy day cannot build a backlog larger than k ticks of reading.
  - *Acceptance C gets a time limit.* "A fast choice changed after it" counts only when the change came within k
    rate periods of the fast organ after the episode's last node closed. The check prints the delay. A day-old
    offer cannot pass.
- **R35. The replica gate counts thought events, not outcome rows (Q4).** Orion's search looked in `subject_ref`
  and `label`, which are empty on these rows. The replica's name is in `temporal_self_event.payload_json->>'target_id'`. Live, 14
  days: 54 replica acts in `grammar_acts` (43 `curiosity.replica`, 11 `curiosity.replica.answer`). All 54 have a
  `temporal_self_event` row: `source_kind = 'action_outcome'`, `source_table = 'substrate_action_outcomes'`,
  `source_ref = grammar_acts.outcome_row_id`. One was cited, by the curiosity organ, on 2026-11-28. So by its
  letter R27 already passes today. But those rows carry only the grade (surprise, prediction error), not what the
  replica thought: no question, no plan, no answer. That is a pass on an empty shell. The rule is now:
  - The gate counts only rows of a new kind, `replica_thought`. #4257 adds it, following `reading_turn` (one
    closed act on `grammar_acts` becomes one experience). Ref format: `source_table = 'grammar_acts'`,
    `source_ref = '<act_id>'`, `subject_ref` = the act's `object_ref` (for example
    `curiosity_replica_plan:<id>` or `curiosity_replica_reply:<id>`), `related_refs` holds `act:<act_id>`, and
    `label` holds the thought's text, cut short. `action_outcome` rows do not count.
  - The cite must come from an organ other than curiosity. Today's curiosity replica is not an R25 replicant: it
    has no `organs.yaml` entry and runs inside the curiosity organ, so a curiosity cite is reuse inside one organ.
    The eight C1 replicants each get their own organ entry, and R25's "a replicant is its own organ" applies to
    them.
  - Re-check: `select count(*) from orion_scope.temporal_self_event where source_kind = 'replica_thought' and
    occurred_at >= <week start> and occurred_at < <week end>` must be 10 or more. Paste that count. Also paste
    how many `temporal_self_replica_arm_guard_drop` lines the week logged, and the issue #5008 query (finished
    stance replies whose `test_before` is empty). Those drops are expected. They are not added back into the 10.
    The event count does not have to equal every closed replica act. Plans and `holdback:control` are not
    required (issue #4873). The week starts at the PR #4978 deploy, once the SQL writer, durable-runs, and the
    mind are all on that code.
  - No code refuses the C1 build today. The gate is a review gate: the C1 build PR must paste this query's
    output for a full week that starts at that deploy. #4257 is still open.

## Proposed schema / API changes

### Layer A: the ground

**A1. Clock registry.** `config/rhythm/clocks.yaml`: one entry per loop, decay, window and horizon, with its
organ, its configured value and where that is set. A reducer writes `rhythm_clock_measure` (clock id, window start, window end, window length, tick count, rate
period, median tick gap, spread, share of the day it is active, daily shape as 24 hourly tick shares, phase of its
last event, and the load in the window: holds on the agent cards that waited 10 minutes or more, by R33). See R23,
R24 and R33.
A CI check, in the shape of `scripts/check_integration_seam.py`, fails when a loop has no entry. Endpoint
`GET /rhythm/clocks` on orion-durable-runs.

**A2. One graph of experience.**
- One ref format for every stored thing: `kind:id`, with a resolver per kind (extends `orion/refs.py`).
- Every experience in `temporal_self_event` is a node. So is every concept, person and memory.
- Typed edges in one Postgres table, `experience_edge` (from ref, to ref, kind, weight, evidence ref, written by,
  observed at). Kinds: `cites`, `caused`, `same_entity`, `same_concept`, `about`, `followed`.
- Postgres is the record. FalkorDB holds a projection for traversal, rebuilt from the table.
- Backfill from what exists: `experience_use`, `related_refs`, act parents, personality evidence, crystallization
  sources, referents, people links, dream pairs. Not `grammar_edges` and not `topic_foundry_edges` (R26). Every
  backfilled edge is marked as such (R26).
- Writers fixed at the source: reading writes edges with every concept; dreams, findings, reveries,
  crystallizations and letters write nodes.
- **One concept identity across organs.** Vectors propose candidate matches; a confirmed match is stored as a
  `same_concept` edge with its evidence. Vectors build the graph. They are never the distance.
- **Edge weight is surprise, not count.** Weight by how much more often two things co-occur than chance
  (pointwise mutual information), and charge a cost for passing through a hub.
- **Body reaches content.** A body or arousal state gets an edge to each experience that happened while it held.

**A3. Coupling map: finish causal geometry Layer 1 on the mind.** No second map. Channels are bucketed at each
band's own grain. Mind channels are acts per organ, with outcome, surprise and cost. Observed causes (bus hops and
act parent links) are reported beside the leads. From it: the reactions-per-event number for each band, and the
"what follows" source for the self-model.

**A4. The act-link table.** Links between acts, kept 90 days or more: `caused`, `cites`, `caused_candidate`.
The five organs that emit no acts start emitting them. The organ and metabolic act levels come into use.

### Layer B: the instruments

- **B1. Causal geometry Layer 2, built live**, on the A3 channel set, at three grains or more: coupling above
  chance, number of modes, redundancy against synergy, drift, and mind-to-body coupling.
- **B2. Φ\* on organs**, on the same channel set. The 5 service seats stay as a body measure, labelled as such.
- **B3. Integration rate, rebuilt.** Per band, with period-scaled windows (R1), clockwork kinds counted apart.
- **B4. The poke test is the wild hop.** A random delivery is the poke; the spread of what follows is the reading.
  Read by day and by night.
- **B5. The self-model's accuracy:** its "what next" against what the cascade did.
- **B6. The sentience board** gets ignition as the workspace instrument and B1 and B2 as the integration
  instruments.

### Layer C: the mechanism

- **C1. Replicants.** `orion/mindloop/` is brought up to today's Prime: the now, hunger, concerns, cites, bids.
  Eight instances, named in "The replicants". Each thought is an act and writes one attention schema row. Each
  call goes through cortex. One Orion, many viewpoints.
- **C2. Delivery at the receiver's own tick, phase-timed only where a phase exists (R22, R34).** Every replicant
  and Prime have a mailbox, read at their own next tick, ranked by graph nearness to what they hold (A2), at most 3
  per tick (Prime 5), each delivery expiring after k receiver periods. Only a
  receiver whose clock passes R11 also gets phase timing. Each delivery row says which mode it used.
- **C3. Peer bets.** Each replicant states a chance for what a coupled organ will produce next (pairs from A3).
  Misses are outcome surprisals in the shared bet primitives, and they wake the replicant.
- **C4. Ignition episodes.** `thought_episode` (root ref, band reached, size, depth, organs, status) plus its
  `caused` edges in A2. An episode is a tree and can be the root of a later one.
- **C5. The governor.** Holds reactions-per-event near 1 in each band by moving the reaction bar. Sets
  temperature from how coherent the current episodes are. Raises temperature and flattens edge weights at night.
  Heat and GPU cap everything; the want market still funds every thought.
- **C6. Prime gets every episode as a roll-up** and speaks from them. The outreach topic list and the chat turn's
  Prime block read the same roll-ups.
- **C8. The wild hop**, in three arms, at a share set by temperature.
- **C9. Retro as the fast band:** bets as rows, self-caught errors as experiences, joint attention episodes.
- **C10. The drift gates**, CI and runtime.
- **C7. Inner Sky becomes the map.** Rings are the six bands, fast outside, character at the centre. Each organ
  pulses at its measured period, and its brightness is its departure from its own baseline. Lines have direction
  and lag, from A3. An episode is drawn as it climbs. The window can be 12 h, 7 days or 30 days.

## Files likely to touch

- Also (rev 2): `orion/grammar/`, `orion/schemas/grammar.py`, `orion/schemas/attention_schema.py`,
  `orion/substrate/attention_self_model.py`, `orion/physiology/choice.py`, `orion/physiology/binding.py`,
  `orion/retro/`, `services/orion-retro/app/evidence.py`, `services/orion-cortex-orch/`,
  `scripts/check_cortex_routing.py`, `config/integration/cortex_routing.yaml`, `scripts/check_rhythm_registry.py`,
  `services/orion-hub/scripts/hub_surface_routes.py`.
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

## Retire candidates (kill means kill; each needs a reader sweep, then Juniper's yes)

Candidates: Graphiti mirror. `memory_card_edges`. The Fuseki setting in recall. The collapse mirror and spark
containers. The old dream-hypothesis arm, once the dream replicant replaces it. The single 5-minute grid as the
only sampling for mind measures. The fixed 5% exploration quota, once temperature exists.

Rev 2.1 (Orion's review, Q10): a last-write date shows nothing writes, not that nothing reads. A first code sweep
(non-test, non-doc files) found readers for every item: Graphiti 61 files (including `orion/memory/crystallization`
and recall), `memory_card_edges` 4 (recall and `orion/core/storage`), Fuseki 60 (including `orion/autonomy`,
`orion/graph`, graph compression), collapse mirror 133 (including `orion/schemas`, `orion/cognition/verbs`, Hub),
spark 207 (including sql-writer models, cortex-exec, memory consolidation). None is a clean kill. Before Juniper is
asked, each item gets a per-reader table here: live, dead, or a fallback to the thing being killed.

Rev 2.4 (Juniper, 2026-12-06): kill votes deferred. Keep the candidate list. Do the per-reader sweeps first;
ask Juniper per item only after each table is in this doc. Was tracked under #4255.

## Missing questions (locked 2026-12-06)

Juniper locked these in session (wild hop and replicants accepted as written; #4255 answered; remaining
defaults taken). Answers below are hers, not brackets.

1. Is Postgres the record for the one graph, with FalkorDB as its projection? **Yes.**
2. Do replicants think at night under the same heat and GPU rules as everything else? **Yes; the market
   decides.**
3. Which organs get a replicant first? **All eight named in C1, built together on the shared loop.**
4. Should the weekly band be created on purpose, for example a weekly look-back by Prime? **Yes, after A1
   shows whether Juniper's week is visible in the data.**
5. The retire list above. **Deferred.** No kill votes until each item has a per-reader sweep (live / dead /
   fallback) written into this doc. Then ask per item. (#4255)
6. What makes a `caused` edge real (R13). **Emitted counts toward size; only taken-up counts toward depth.
   Funded-but-never-closed writes no edge.** (#4255)
7. The replicant budget per band per day (R16). **600 a day, at most 15 an hour from 06:00 to 19:00 Denver;
   per band per day: bands 0-1 100, band 2 250, band 3 150, bands 4-5 100; wild hops count inside their band;
   never while the R30 wait rule says the lane is full.** Lanes: agent work class; circe gpu0/`chat` only
   while Juniper has lent that card. Interactive chat turns are never shed. (#4255)
8. May Orion's read role read the five new tables of this design (R29)? **Yes, through `orion_scope` views;
   the wild-hop arm column hidden while the experiment runs.**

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

1. **Provenance:** `caused` and `cites` edges in `experience_edge`, counted per parent event. Two counts: emitted
   (what the governor steers) and taken up (what grades it), per R13 and R14.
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
- **A2:** fewer than 10% of experiences from the last 7 days are isolated nodes counting earned edges only; the
  same share on all edges is printed beside it and does not pass or fail (R19, R26); uptake-unknown edges are
  counted apart (R25); graph distance ranks the next 7 days of held-out cites above
  time-shuffled pairs; a dream, a read and a curiosity
  finding about the same subject are within 3 hops without passing through "Orion" or "Juniper"; any two refs
  resolve through one resolver.
- **A3:** the map reproduces known couplings (chat is followed by Prime; reading by findings) above the null, and
  shows none between pairs shuffled in time. Lags are in units of the leader's rate period from the measure row
  the coupling run names (R24).
- **B:** each measure reads near rest on a quiet night and differs by day; each is reported at three grains or more.
- **Regression (R21):** on a fixed replay window, today's readers (attention rows, priming, outreach candidates,
  Orion's graph reads) give the same output on the new graph, or every difference is listed and explained; old
  ids resolve; `orion_substrate` is unchanged until the flag switches.
- **Gate on C1 (R18, R27, R35):** one week with at least 10 `replica_thought` events (outcome rows do not
  count), and at least one cited back through `experience_use` by an organ other than curiosity. The floor of 10
  counts those shown events. The event count does not have to equal every closed replica act.
  **Settled (issue #4873, Juniper, 2026-12-11):** the week counts shown kinds only. Plans (`object_ref`
  `curiosity_replica_plan:`) stay hidden while the three-arm curiosity test (PR #3183) runs, and `holdback:control`
  acts stay hidden. A finished reply with an empty `test_before` stays hidden too (the restart window). A failure,
  a preemption, and a reply that made no answer stay visible: they drew no arm. The week starts when PR #4978
  is deployed, with the SQL writer, durable-runs, and the mind all on that code. About 6 acts a week are shown,
  so the floor of 10 may take longer than seven days. The floor is not lowered.
- **C:** episode sizes show a heavy tail and not a single typical size; at least one episode crossed bands and a
  fast choice changed within k of its rate periods after it (R34), with a tree whose every node resolves; a wild hop arm shows at least one coupling
  above the null that the ordered path never produced; Prime cited a roll-up; the self-model's "what next" is
  graded and beats always guessing the most common follower; CI fails on a test branch that adds an organ with no
  clock entry; reactions-per-event sits between 0.8 and 1.2 in a band for a full day without a GPU hold on a Juniper
  turn (a control check only, R14); on that day the reads outside the governor (taken-up ratio, B1, fast-choice
  change) differ from a matched day with the governor off; every delivery has an outcome row (R15); one message to Juniper carries an episode tree, checked through its
  `chat_turn` experience row (R28).

## Recommended next patch

Layer A as parallel builds, because B and C cannot be trusted without it: the clock registry with its measured
table and its CI gate (A1); the one ref format with the edge table and its backfill (A2); causal geometry Layer 1
finished on act channels at band grains (A3); the act-link table and acts from the five silent organs (A4).

Three repairs run beside Layer A, because Layer C stands on them: the body economy (prices, the false holds, the
volume cap); cortex carrying the GPU pool hold, then the routing gate merged; and Retro's bets and self-caught
errors written as rows.
