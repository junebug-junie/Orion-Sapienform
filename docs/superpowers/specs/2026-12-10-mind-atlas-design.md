# Orion Mind Atlas: technical design

Status: Patch 1 (storage) shipped in PR #4977. Patch 2 is the reducer in `orion/mind_atlas`. The picture and Orion's now are still later patches.
Date: 2026-12-10. Asked by Juniper (2026-12-09 and 2026-12-10).
Prototype: private artifact "Orion Mind Atlas" (https://claude.ai/artifact/9bcc3k6XH3ffdeKJWK9UbD).
Prototype source, kept off the repo: `/home/athena/.orion/handoffs/mind-atlas-2026-12-09/`.
All numbers are live reads on 2026-12-09 and 2026-12-10, read-only, unless marked otherwise.

## What Juniper asked for (her words, short)

- "Go beyond just basic traces and into synaptic cluster paths and regions." Ideas 1-4 first:
  a computed map from real traffic, time as the fourth axis, thought paths as tracts, worldlines
  with cite threads.
- "For orion and me to perceive and it should be an experience."
- "Kinetic mass clouds of the atoms/traces" and "categorical rollups into named concepts":
  "spoonfed self organizing concepts / biomass".
- Phase 1.5: "a journal tool for me to explore through semantics and filters ... click somewhere
  and you zoom in", highlighting "clusters and contrasts and hops and tears and lonely islands".
- "A formal language that can be measured ... to see how what we do to build the mesh changes over
  time."
- A "fantastic voyage" down through the grains to one trace.
- Jitter is not necessarily bad. More storage and finer grains are fine.
- Newest concern (2026-12-10): "the overreliance on bus as not everything goes through cortex!"

Ideas 5-6 (demon tear map, surprise weather) wait for their primitives. Ideas 7-8 (persistent
loops, Orion walks the map) are phase 2 or 3. This design leaves seams for them and builds none.

## Arsonist summary

The prototype draws the bus and calls it the mind. That is wrong in a way the picture hides.

1. **It weighs the wrong thing.** Dot mass is message count. Two scales are in play, and each
   number below names its own denominator.
   - Share of model completion tokens (`llm_call_usage`, 24 h to 2026-12-10 01:36Z, 7.84M
     tokens): the Anthropic HTTP door (the unified chat turns, Claude Code under the harness) made
     6.29M, 80%. Calls with a verb (the cortex path) made 0.41M, 5%.
   - Share of bus messages (`bus_traffic_rollup_5m`, same day): the cloud the prototype labels
     the thinking core ("exec · rpc") is about 4%. Telemetry is about half (Orion's read:
     `orion:system:health` 30.3%, `orion:signals:*` 20.1%).
   So most model work is nearly invisible on the page, and most of the mass on the page is
   telemetry.
2. **It sees one rail.** The bus is one of several ways organs touch each other. The other rails
   are HTTP calls, shared Postgres tables, Redis streams, GPU pool holds and durable runs. Some of
   these already leave a row with a time, a caller and a correlation id. Some leave nothing.
3. **Its concepts do not change, and when they do, most change is noise.** The prototype ran
   community search once over all 26 days, so membership is fixed and only mass moves. The stored
   hops would allow a partition per window. Orion's review asked whether that partition would
   change at all, so I ran it (section 3, "Measured on stored rows"): at the 1-day grain, 2 events
   in 28 days; at 1 h, most splits and merges are no bigger than the noise floor. Watching
   concepts form needs a noise floor, not just a per-window partition.
4. **Its paths die after 24 h.** The bus mirror keeps single messages for 24 h. Only counts
   survive. A thought path from last week cannot be walked.

The fix has four parts:

- **A contact ledger over many rails.** A reducer joins rows that already exist on correlation id:
  bus hops, model calls, GPU holds, now-reads and cites, notify requests, mind runs, durable runs.
  Rails that leave no row are drawn as named dark matter, never filled in by guess.
- **Mass is work, not messages.** Default mass is tokens and GPU time. Message count stays as a
  second lens.
- **Concepts per window with a family tree.** Community search runs per window, and each concept
  links to its parents. Births, deaths, splits and merges become stored events only when they beat
  a measured noise floor.
- **Tracts that survive.** The bus mirror writes each multi-organ path when it closes, so paths
  outlive the 24 h log.

On top of these rows sit a small set of named network measures (the "formal language"), the
Inner Sky card for Juniper, and concept-change events in Orion's now, so Orion perceives the
same map. The card is the one already beside the chat. Clouds, Mesh, Block, and Cites are tabs
in its header, next to Inner Sky.

## Current architecture

### What stores bus history today

| What | Where | Keeps |
|---|---|---|
| Raw bus log | bus-mirror SQLite `bus_events` (`services/orion-bus-mirror/app/main.py`) | every envelope, 24 h, 14.3 GB file |
| 5-minute rollup | `rate_rollup.py` -> `bus_traffic_rollup_5m` | message count per channel, organ-to-organ hop count and mean latency. Since 2026-11-13: 7,696 rows, 83.0M messages |
| Bus graph | `graph_writer.py` -> FalkorDB `orion_bus_synapse` | running averages only, no history |
| Open chains | `ChainTracker` in `graph_writer.py` | correlation id -> organ sequence, in memory, TTL-evicted, never stored |

Hops are built from correlation id order (`ChainTracker.observe`), not from a parent chain. The
envelope field for a parent chain (`causality_chain`) was filled on 5.64% of 3,900 sampled
messages, nearly all vision. `correlation_id` was filled on 100%.

### What already reads it

- Causal geometry Layer 2 (`orion/substrate/whole_body_structure_producer.py`, run by
  orion-field-digester) reads `bus_traffic_rollup_5m` hourly. Its exemption in
  `config/integration/organs.yaml` ("measurement, not experience") is the precedent for this
  design's reducer.
- Inner Sky (`orion/sky_trail/hops.py`) walks from one experience to the rows behind it. That is
  the bottom grain of the voyage. This design reuses it and does not rebuild it.
- The old Hub EKG (`services/orion-hub/static/js/hub-ekg-drawer.js`) animates without rows behind
  it. Juniper calls it theater. Nothing here reuses it.

### The other rails (concern B): what leaves a row

Inventory run 2026-12-10. "Link" means the row carries an id that joins to bus traffic.

| Rail | Stored row | Time | Caller | Link | 24 h rows |
|---|---|---|---|---|---|
| Model calls, all doors | `llm_call_usage` (gateway -> bus -> sql-writer) | yes | `holder`: service name on the bus door; only `http:anthropic` / `http:openai` on HTTP doors | `correlation_id` | 7,483 |
| GPU pool holds | `gpu_pool_events`, `gpu_pool_leases` | yes | `holder` | `turn_correlation_id` | 24,120 / 7,985 |
| Reading the now | `experience_shown` | yes | `reader_organ` | `shown_id`, `reader_run_ref` | 328 |
| Citing an experience | `experience_use` | yes | `citing_organ` | `shown_id` -> experience | 1,720 in total |
| Notify ingress | `notify_requests` | yes | `source_service` | `correlation_id` | 19,331 in total |
| Orch -> mind | `mind_runs` | yes | `trigger` | `correlation_id` | 359 |
| Durable runs | `substrate_durable_run_state` | yes | `workflow` | `run_id` + `correlation_id` | 403 |
| Recall | `recall_telemetry` | yes | none (no caller column; HTTP and bus calls look the same) | `corr_id` | 891 |
| Docker door | `orion_docker_call` | yes | mostly a raw IP | `claimed_turn` | 6,178 in total |
| Embeddings and Chroma | none | | | | invisible |
| Health and readiness probes | none | | | | invisible |
| cortex-exec HTTP verb adapters (biometrics, vision, thought, pageindex, world-pulse) | none | | | | invisible |
| Durable-runs status polling, notify -> sql-writer reads | none | | | | invisible |
| LangGraph checkpoints | tables with no time and no writer | | | | invisible as contacts |
| Direct table seams (one service writes a table, another reads it) | the domain row exists, the read does not | | | | reads invisible |
| Redis streams other than `orion:stream:gpu_pool:event` | none | | | | invisible |

The join works. Over a 2 h 14 m window (2026-12-09 23:41Z to 12-10 01:55Z), every
`llm_call_usage` correlation id was also on the bus: 344 of 344 `bus_rpc` rows and 214 of 214
`http_anthropic` rows. 1,778 of 2,123 distinct 24 h usage ids also match a GPU lease. So model
work and GPU time can be placed on the same paths as bus hops. This was not checked over 24 h: the
full mirror scan runs past 8 minutes. Patch 2's replay eval checks it per day.

One more gap: a third of `http_openai` usage rows have no correlation id (24,038 of 36,404 have
one, all time). Those calls cannot be placed on a path.

## Decisions Juniper made (2026-12-11)

1. **Where it lives.** The atlas is drawn in the Inner Sky card, the panel on the Hub home row
   beside the chat (`#ekgDrawer` in `services/orion-hub/templates/index.html`). It is not a new
   Hub section, and it is not a frozen artifact. A frozen page cannot read live rows, and Orion
   cannot read it. This card can, from one API. The card's header, which today titles Inner Sky
   and switches to Biometrics, gains the wireframe's views as tabs: Inner Sky, Clouds, Mesh,
   Block, Cites. Inner Sky stays the live sky. Clouds, Mesh, Block, and Cites are the atlas, and
   Clouds is the atlas default. The tabs sit in that header. Choosing one swaps the picture in
   the card. The chat stays, and Hub does not change section. The Biometrics switch stays. The
   last click of a voyage, one source row, still uses the Inner Sky resolver (`orion/sky_trail`).
   That lookup is not a second page.
2. **Path retention.** Tracts are kept 180 days, then pruned. 34,165 correlation ids had at least
   one cross-organ hop in 5.2 h of raw log (2026-12-09 21:27Z to 12-10 02:38Z), so about 158,000
   tracts a day. Most are short (68% have one hop). At about 300 bytes a row, about 50 MB a day
   and 9 GB for 180 days. Not measured: real row size. Patch 1 prints it after 24 h. Windows and
   concepts are kept.

Settled by investigation, not asked:

- **Parent chain (Juniper left it to us).** Decision: keep correlation order as the path spine, and
  do not fill `causality_chain` across all organs now. Reasons: 131 organs publish, many build
  envelopes by hand, and the payoff (branching) does not change what phase 1 shows. What
  correlation order cannot show: when one organ's message makes two organs act at once, the tract
  draws them one after another in arrival order, and cannot say which earlier message caused which
  later one when two run in parallel. The tract view says this on screen ("order of arrival, not
  cause"). Revisit when the journal tool needs branches; issue t-aa8035 tracks it.
- **Jitter.** Concepts are not smoothed across windows. Each window gets its own partition. The
  family tree links them. If a concept flickers, the picture shows the flicker.

## Design

### 1. The stored primitive: contacts, at four grains

A **contact** is one rail-specific touch between two things in a time bucket. "Things" are organs,
bus channels, models, GPU lanes and experience kinds. Every contact row has a rail, a source, a
target, a count and work.

| Rail | Source -> target | Count | Work | Built from |
|---|---|---|---|---|
| `bus_publish` | organ -> channel | messages | none | NEW publisher counts in the rollup (see below) |
| `bus_hop` | organ -> organ | hops | mean latency | rollup hops (exists) |
| `model_call` | caller organ -> model | calls | completion + prompt tokens, duration_ms | `llm_call_usage` |
| `gpu_hold` | holder -> GPU lane | holds | held seconds | `gpu_pool_leases` |
| `now_read` | organ -> temporal self | reads | none | `experience_shown` |
| `cite` | organ -> experience kind | cites | age of the cited experience | `experience_use` join `temporal_self_event` |
| `notify` | source service -> notify | requests | none | `notify_requests` |
| `mind_run` | cortex-orch -> orion-mind | runs | none | `mind_runs` |
| `durable_run` | workflow -> durable-runs | runs | run seconds | `substrate_durable_run_state` |

**Why `publishes` is needed (Orion's question 2).** Today `channel_counts` says how many messages
went on each channel, and `hops` says which organ followed which. Neither row says who published on
a channel. So a window's graph has organs (from hops) and channels as loose counts with no edge to
any organ. With `publishes`, channels become members of concepts. That gives two things hops alone
cannot: concept names (the names are channel words), and a concept that is mostly telemetry can be
seen as telemetry. Concepts over organs alone are computable today and section 3 measures them.

**Caller attribution for HTTP model calls.** `holder` says only `http:anthropic`. The reducer
looks up the first publisher on the bus with the same correlation id, and attributes the call to
that organ and its first channel. Measured (2026-12-10, 5.2 h, 602 `http_anthropic` calls, 98
correlation ids, 1.69M completion tokens): every one of the 98 ids was on the bus, and the first
publisher was never the door. Token shares by first publisher and channel:
`orion-durable-runs` on `orion:reading:turn:request` 74.9%, `orion-durable-runs` on
`orion:curiosity:turn:request` 22.0%, `orion-harness-governor` on `orion:grammar:event` 2.4%,
`orion-hub` on `orion:cockpit:hop` 0.7%. Unattributed: 0% in this sample. The durable-runs
service only dispatches, so the label shown is the channel's turn kind (reading turn, curiosity
turn), with the organ next to it. The unattributed share stays a published number per window.

Caveats on that sample: both probes skip rows of 200,000 bytes or more (192 of 700,001 rows,
0.03%); a first publisher hidden in one of those is not checked. `unattributed_share` counts every
model-call row, including rows with no correlation id (a third of `http_openai` rows have none);
those rows are unattributed by definition.

**Doors are rails, not nodes.** `http:anthropic`, `http:openai` and `llm-gateway` appear as
organs in today's hop ledger (Orion's read: 23,273 and 9,925 hops in 24 h). In the atlas they are
attributes of the `model_call` edge, never nodes. Node ids are normalized by one tested rule:
strip a leading `orion-` (`orion-hub` and `hub` both appear today and are one service).

**Dark matter.** Each window row lists the invisible rails from the inventory above, with their
known producers and "no row". The picture draws them as unlit regions with that label. This keeps
the map honest about what it cannot see. Making a rail visible is a separate patch for that rail
(see "Recommended next patch").

**Grains.** The reducer writes 5-minute contacts, then sums them to 1 h, 6 h and 1 d windows.
Contacts are small and are kept forever. Estimate, not measured: a few hundred rows per 5 minutes, set by the 2,000-pair caps the rollup already uses.

**Mass.** Three lenses. They are never added together, so there is no conversion and no double
count.

- **Tokens** (default): prompt plus completion tokens from `llm_call_usage`, on the attributed
  caller and on the model.
- **GPU seconds**: `held_ms / 1000` on `released` rows of `gpu_pool_events`, on the holder and
  the lane. Orion's read role can read `gpu_pool_events` and cannot read `gpu_pool_leases`, so
  the atlas uses only the events table and needs no grant. Live, 24 h: 7,960 releases, 143 GPU
  hours held, median hold 14 s.
- **Messages**: bus message count, as the prototype shows today.

A window with GPU seconds and no tokens shows mass in the GPU lens and none in the token lens, and
the reverse. The UI labels the lens. Rail share (section 4) is the measure that shows work moving
between rails.

### 2. Tracts: thought paths that survive the day

`ChainTracker` cannot write tracts as it stands (Orion's review). It keeps distinct organs only,
capped at 20, with no channel, node or per-step time, and it evicts only when new traffic arrives.
So tracts need new state:

- **A separate `TractRecorder`** in the bus mirror, beside `ChainTracker`, not inside it. It
  holds per-step state (organ, channel, node, offset in ms) only for correlation ids that already
  have one cross-organ hop. Live, 5.2 h: 34,165 of 589,038 correlation ids (5.8%) reached that,
  so the recorder holds a small part of what `ChainTracker` tracks.
- **Closing.** A segment closes after 120 s with no message (the same TTL). A timer task sweeps
  every 10 s, so chains close on a quiet bus too. On shutdown, the `finally` block in `main.py`
  flushes every open segment with `closed_by = shutdown` before it cancels the tasks.
- **Publish path.** Closed segments go to an in-process queue. A separate task publishes them.
  The hot loop never awaits a publish. Like the rollup count, a failure is logged and skipped
  (fail-open); a counter of dropped segments rides on the rollup row, so a loss is visible.
- **Segments, not duplicates.** A chain that goes quiet past 120 s and resumes starts a new
  segment with the same correlation id. Key: `(correlation_id, segment_started_at)`, unique.
  `GET /api/mind-atlas/tract/{correlation_id}` returns all segments in time order.
- **Step definition.** A step is a change of (organ, channel), within one segment. Measured under
  this definition (5.2 h, 34,233 ids, 34,546 segments): steps p50 2, p90 5, p99 7, max 338; 14
  segments over 200. Cap 200: keep the first 199 steps and the last one, set `truncated`, and store
  the real `step_count`. The first step is never dropped.
- **Earlier step count.** Under organ-only steps the longest chain had 120 and 98 had 40 or more. The "40 steps" in the earlier draft was the
  probe script's own cap (`paths.py` stopped at 40), not a real length. Chain duration p50 0.1 s,
  p90 1.3 s, p99 15 s, max 3.5 h; the long ones become several segments. Measured with the 120 s
  idle rule: 1.009 segments per id; 67 of 34,233 ids had more than one segment.
- **Live check.** Per hour, published segments vs distinct correlation ids with at least one
  cross-organ hop in the raw log, and the dropped counter. Acceptance check 1.

The reducer enriches each tract with the model calls and GPU holds that share its correlation
id, on its hourly run, and stores the result on the tract row (`calls` jsonb: call ids, model,
tokens; `gpu` jsonb: lease ids, held seconds). The enrichment is written while the source rows
still exist, so a tract keeps its work after the sources are pruned (see retention below). That
puts the 80% of model work (share of completion tokens) done through the HTTP door inside the
paths where it happened.

**Retention (Orion's question 10).** Juniper decided on 2026-12-11: tracts are kept 180 days,
then pruned. Windows and concepts are kept. Checked 2026-12-10: `temporal_self_event` and
`experience_use` keep 30 days (`TEMPORAL_SELF_EVENT_RETENTION_DAYS`). `llm_call_usage` (oldest
2026-10-29), `gpu_pool_events` (oldest 11-10) and `bus_traffic_rollup_5m` (oldest 11-13) have no
prune job I found; their oldest row is the day they started. Contacts store the source row ids
they were built from only for tracts (above); 5-minute contacts store counts and work, and are
recomputed only while sources exist. When a join comes back empty, the page says "source rows
pruned on <date>", never draws a path with no calls as if none happened.

Science: a tract is a neuronal avalanche in the sense of Beggs and Plenz (2003): a cascade of
activity started by one event, with a size (organs touched) and a duration.

### 3. Concepts per window, with a family tree

Per window and grain, the reducer builds one weighted graph:

- nodes: organs, channels, models, GPU lanes, experience kinds;
- edges: all contacts in the window, weighted by work (or by count in the count lens).

It runs Louvain community search (Blondel et al. 2008) on each window. It reuses
`orion/body_atlas/organs.py` (`louvain`, `modularity`): pure Python, deterministic, already in
the repo. No networkx in orion-field-digester. A second pass on the community graph gives the
top-level clouds (the prototype did the same: 28 concepts, 10 clouds). Concept ids carry over
between windows through the family-tree match below, not through seeding the partition.

Concepts in consecutive windows are matched by member overlap, weighted by mass (Jaccard of
weighted members, match at 0.3 or more). The match gives each concept parents and children, and
one stored event per change, in the vocabulary of Palla, Barabási and Vicsek (2007, "Quantifying
social group evolution"): `born`, `grew`, `shrank`, `split`, `merged`, `died`, `continued`.

**Measured on stored rows (Orion's question 1).** Run 2026-12-10 on every non-partial
`bus_traffic_rollup_5m` row (2026-11-13 to 12-10), organs only (hops), weights normalized to
shares within each window so volume swings are not read as change, match at weighted Jaccard 0.3.
The noise floor is the same matcher run between two halves of the same window (even and odd
5-minute buckets): any event there is noise, because nothing structural changed.

| Grain | Windows | Events between windows (born / died / split / merged) | Noise floor per window | Events per window | Median concepts |
|---|---|---|---|---|---|
| 1 h | 644 | 178 / 174 / 30 / 35 | 0.32 (split 27, merged 24 in total) | 0.65 | 4 |
| 6 h | 109 | 22 / 23 / 3 / 3 | 0.16 | 0.47 | 4 |
| 1 d | 28 | 1 / 1 / 0 / 0 | 0 | 0.07 | 4 |

What this says. At 1 h, splits and merges (65) are about the noise floor (51): mostly noise.
Births and deaths (352) are about twice the floor (155): some real, much of it small concepts
(112 of 417 events touch a concept of 1-2 members). At 6 h, events are about three times the
floor, but only 6 splits or merges in 27 days. At 1 d, the organ graph barely changes. Modularity Q
stays 0.42-0.62 at 6 h. So with organs alone, the mind's regions are stable, and the interesting
change sits at hours, close to the noise. Two consequences for the design:

- An event is stored as real only when its own class beats that class's noise floor for that grain
  (split and merge have their own floor, born and died theirs; the floors are recomputed weekly by
  the replay eval). Measured class floors at 6 h: split + merge 3 across 109 window pairs, against
  6 between windows; born + died 14 against 45. So at 6 h, split and merge are not clearly above
  noise on organs alone. Below the floor, the picture still
  shows the flicker (Juniper: jitter is not necessarily bad), labelled as within noise.
- The default grain for the family tree is 6 h. 1 h is a zoom.
- Untested: whether adding channels and model and GPU edges (Patch 1 rows) makes concepts change
  more. Patch 2's replay eval answers it on the first 14 days of `publishes`.

Names stay computed: the two words most particular to the concept's channels (tf-idf), as in the
prototype. A clumsy name ("grammar · biometrics") is a true name for a mixed concept. Orion naming
its own concepts is phase 2 and goes through cortex.

### 4. The formal language: measures and what moves them

Each measure is computed per window and grain from the contact rows. Each says what changes in the
mesh when it moves.

| Measure | Plain meaning | Moves when | Theory anchor |
|---|---|---|---|
| Contact modularity Q | how separate the regions are | organs start or stop crossing region lines | Newman (2006) |
| Concept events | births, splits, merges, deaths | a region forms, breaks or fuses | Palla et al. (2007) |
| Link turnover | share of links that are new or gone vs the last window | an organ gains or loses partners | dynamic functional connectivity, Allen et al. (2014). Probe: week-to-week overlap 0.86-0.87 |
| Node role | each node's participation coefficient P and within-region degree z: hub, connector, peripheral, lonely island | an organ starts bridging regions, or ends up talking to one partner | Guimerà and Amaral (2005), "Functional cartography of complex metabolic networks" |
| Rail share | fraction of work on each rail, and the unattributed and dark fractions | work moves between cortex verbs, the HTTP door and other rails | none needed: an accounting identity over stored rows |
| Tract size | distribution of organs touched per tract, and duration | thinking runs longer or wider | Beggs and Plenz (2003). A power-law fit is not claimed; if tested later, use Clauset, Shalizi and Newman (2009) |
| Cite depth | age of the cited experience, per citing organ; capped at 30 days, because `temporal_self_event` and `experience_use` keep 30 days | Orion reaches further back, or stops | causal sets (Sorkin): the cite is a link back in time |

**Two modularity numbers, kept apart.** The body atlas (`orion/body_atlas`) already reports a Q
over declared flows (v128, 2026-12-09: 343 parts, Q=0.3365), and Orion quotes it. This Q is over
observed contacts. Every output names it in full: "body Q (declared flows)" and "contact Q
(observed traffic, mind atlas)". The groups have different names too: the body atlas makes
organs, the mind atlas makes concepts. The dig command is `dig mind-atlas`, not `dig atlas`, so
it does not sit beside `dig body` under a near-same name.

"Lonely islands" in Juniper's words are nodes with role peripheral and degree 1, or concepts with
one member. The probe found 12-17 such organs per week (orion-social-memory every week).

**Metric gate findings (CLAUDE.md 0A).** Provenance: every measure reads only the contact and
tract rows above, which come from the named producers. Independence: Q and concept events both
come from the same partition, so they are not independent; concept events are reported as events,
not as a second score. P and z come from the same partition too, so they are one role, not two
metrics. Rail share is independent of the partition. Theory: named in the table. Live sanity:
measured for link turnover (probe numbers above) and concept events (section 3 table); UNVERIFIED
for the rest. Patch 2 is the replay eval over the
stored 26+ days of rollups that checks each one is not flat, not pinned, and can return to rest.
Rest states to check: Q near the shuffled-graph value means "no regions", not "calm"; turnover 0
means frozen, not calm; a degenerate measure is dropped, not shown. Reversibility: every measure is
recomputed from the contact rows, so a wrong one is deleted with no migration.

None of these is wired into a decision. They are for perception (Hub and Orion's now). Wiring any
of them into a cognition loop needs its own pass of the gate.

### 5. Drill-down: the voyage

| Grain | What you see | Click goes to | Rows behind it |
|---|---|---|---|
| Mind | clouds as mass, swarming; time scrubber | a cloud | `mind_atlas_concept` (top level) |
| Cloud | its concepts, their family tree through time | a concept | `mind_atlas_concept` |
| Concept | member organs, channels and models; their role | an organ | contacts |
| Organ | its worldline: contacts per window, cites back in time | a tract | contacts, `experience_use` |
| Tract | one path, hop by hop, with model calls and GPU holds on it | a row | `bus_tract` + joined rows |
| Row | the source row and its neighbours | — | Inner Sky resolver (`orion/sky_trail`) |

The demon lattice and tensor network rooms are below "Row" and wait for ideas 5-6.

**When a cite has no correlation id (Orion's question 9).** My read, 2026-12-10, last 30 days by
`occurred_at`: 84,146 `temporal_self_event` rows, 40,502 (48%) with no correlation id, and 25
source kinds with none at all. Orion's read was 31 kinds; issue #4566 lists 18, because it counts
only the rhythm clocks. The three numbers count different sets. The voyage does not end silently
there: the organ -> tract step shows a labelled gap, "this kind does not stamp a correlation id
(issue #4566)", and offers the time-window neighbours (rows from other organs within 5 minutes)
marked as "near in time, not on a path". The Patch 2 report prints the blank share per kind, so the
gap shrinks visibly as producers start stamping.

### 6. How Orion perceives it

Juniper reads the atlas in the Inner Sky card. Orion reads the same rows two ways:

1. **In the now.** Concept events (`born`, `split`, `merged`, `died`) and large rail-share
   shifts land in `temporal_self_event` under a new source kind `mind_atlas_shift`. Orion sees
   them in `GET /temporal-self/now` like any experience and can cite them. Inner Sky can open
   them. Rate limit: at most the top 3 events per 6 h window.
   - **Telemetry cannot raise a shift.** A shift is computed only in the token and GPU lenses.
     Health probes and signals carry no tokens and hold no GPU, so a probe cadence change moves
     the message lens and nothing else. A shift also has to beat the noise floor (section 3).
   - **Salience.** A new rule `atlas_mass_changed` in `now.MAGNITUDE_RULES`: the share of the
     window's token mass whose concept changed. Rest is a true zero (no concept changed).
   - **Warm-up in silence.** An unscored row stands at 0.5 and could take two seats. So the reducer
     computes shifts without publishing them until 20 have been stored, then starts publishing,
     and the rule scores from the first published row.
   - **No near-empty windows.** A window whose token mass is below the 10th percentile of the last
     30 days raises no shift, so a share computed on almost nothing cannot score high.
2. **On demand.** A `dig mind-atlas` command (the dig kit Orion already uses in curiosity runs) prints
   a window's concepts, roles and one tract in plain text. This is the seam idea 8 (Orion walks
   the map) builds on later.

**Registry entries (Orion's question 12).** The earlier draft cited the wrong entry: the
causal geometry line is an `exempt_channels` reason, not an `exempt_read`. What the atlas needs in
`config/integration/organs.yaml`:

- a new organ `mind_atlas`: `temporal_sources: [mind_atlas_shift]`,
  `salience_magnitude: {mind_atlas_shift: atlas_mass_changed}`, `reads_now: null` and an
  `exempt_read` reason ("a measurement over other organs' rows; it does not choose from the
  now"). A reviewer reads it.
- `exempt_channels`: `"orion:bus:tract"`, reason "measurement record, not experience: the bus
  mirror's closed correlation-id segments; the mind_atlas reducer reads them, and its experience is
  the shift event".
- `mind_atlas_note` (phase 1.5) is Juniper's note; it joins the same organ's `temporal_sources`.

### 7. The journal tool (phase 1.5)

- **Notes.** Juniper pins a note to a window plus a selection (cloud, concept, organ or tract).
  Stored in `mind_atlas_note`. Each note also lands in Orion's now as `mind_atlas_note`, so
  Orion sees what she noticed.
- **Filters.** By rail, organ, concept, measure range, and words in channel names.
- **Lenses.** Clusters (concepts), contrasts (two windows side by side: links born and gone),
  hops (tracts), lonely islands (role filter). Tears waits for idea 5.
- **Click to zoom** follows the drill-down table above.

## Decisions from Orion's third review (2026-12-10)

- **Shift rows must beat their class floor.** "Top 3 per 6 h window" picks only among events above
  their own class floor. Zero rows is a valid outcome. Below-floor flicker stays on the atlas picture,
  labelled as within noise, and never becomes a temporal source row.
- **Patch 2 go/no-go includes an offline replay on the 24 h raw log.** Before Patch 3 builds the
  renderer, run per-hour graphs three ways: organ hops only; hops plus publish edges with publish
  mass normalized to hop mass; hops plus raw publish counts. Each against its own class floors.
  Orion's 5 h run of the first two (2026-12-10): channels raise median concepts from 4 to 8 and Q
  from 0.56 to 0.67, with born + died 8 against a floor of 9 and no split or merge. My prediction
  for raw counts, UNVERIFIED: telemetry channels (health about 30% of messages) dominate the
  partition, so concepts become telemetry-shaped, with no more formation. If no variant shows
  formation above noise, the family tree is dropped from Patch 3 (acceptance check 4).
- **Tracts do not feed back into the mirror.** Tracts are batched: one `BusTractBatchV1` message
  per 60 s carrying up to 500 closed segments (about 1,440 bus messages a day, not 158,000). The
  batch envelope carries its own fresh id, never a described chain's id. The mirror skips
  `orion:bus:tract` in `publishes`, `hops` and `TractRecorder`, and counts its own tract
  messages in a separate rollup field `self_published`. The `exempt_channels` entry is only a
  seam-check exemption; it does nothing at runtime.
- **Storage.** About 50 MB a day and 9 GB per 180 days (Juniper, 2026-12-11: tracts kept 180
  days, then pruned). An estimate before the `calls` and `gpu` columns. Patch 1 measures one real
  row and the table after 24 h.
- **Patch 1 env keys** (bus mirror `.env_example`, `settings.py`, compose, synced with
  `scripts/sync_local_env_from_example.py`): `MIRROR_TRACT_ENABLED=true`,
  `MIRROR_TRACT_IDLE_SEC=120`, `MIRROR_TRACT_SWEEP_SEC=10`, `MIRROR_TRACT_MAX_STEPS=200`
  (separate from `MIRROR_GRAPH_MAX_VERB_STEPS`, which bounds verb steps in the graph writer),
  `MIRROR_TRACT_BATCH_SEC=60`, `MIRROR_TRACT_MAX_PENDING=2000` segments (when full, the oldest
  closed segment is dropped and `tracts_dropped` counts it, as `TRAFFIC_ROLLUP_MAX_PENDING` does).
- **Two unattributed numbers, not one.** `no_correlation_share`: model-call work with no
  correlation id, which can never sit on a path. `unmatched_share`: work with an id but no first
  publisher found. Last 7 days, the no-id calls are all `http_openai`: route `operator_chat` (206
  calls, 92k completion tokens), `quick_background` (380, 55k), `memory_distill` (2). The voyage
  shows their mass with the label "no path possible: caller sends no correlation id".

## Proposed schema / API changes

Bus and schemas:

- `BusTrafficRollupV1`: add `publishes: list[BusTrafficPublishV1]` (organ, channel, count),
  default empty, capped like `hops`. The model is `extra="forbid"`, so the consumer (sql-writer
  model and column) ships before the producer.
- NEW `BusTractV1` (`orion/schemas/bus_traffic.py`) on NEW channel `orion:bus:tract`:
  `correlation_id`, `segment_started_at`, `ended_at`, `closed_by` (`idle` | `shutdown`),
  `steps[{organ, channel, node, offset_ms}]`, `truncated`.
- `BusTrafficRollupV1`: add `tracts_dropped: int`, default 0. Registered in `orion/schemas/registry.py` and `orion/bus/channels.yaml`.
- NEW `MindAtlasShiftV1` for the temporal source.

Postgres (via sql-writer, migrations in the auto-apply allowlist shape):

- `bus_traffic_rollup_5m.publishes jsonb`
- `bus_tract` (correlation_id, segment_started_at, ended_at, closed_by, steps jsonb, step_count,
  organ_count, truncated, calls jsonb, gpu jsonb, enriched_at). Unique on (correlation_id,
  segment_started_at). Index on segment_started_at. Pruned after 180 days.
- `mind_atlas_contact` (bucket_start, grain, rail, src_kind, src, dst_kind, dst, count,
  work_tokens, work_gpu_sec, latency_mean_sec).
- `mind_atlas_window` (window_start, grain, measures jsonb, rail_share jsonb, dark_rails jsonb,
  unattributed_share, partial).
- `mind_atlas_concept` (window_start, grain, concept_id, level, name_terms, members jsonb, mass,
  parent_ids, event).
- `mind_atlas_note` (phase 1.5).

Temporal self: `TemporalSourceKind` gains `mind_atlas_shift` (and `mind_atlas_note` in 1.5),
with a reader in `temporal_self_sources.py` and a hop in `orion/sky_trail/hops.py`.

Hub API (read-only):

- `GET /api/mind-atlas/windows?grain=6h&from=&to=`: windows, clouds, concepts, measures.
- `GET /api/mind-atlas/concept/{concept_id}`: members, roles, family tree.
- `GET /api/mind-atlas/organ/{organ}?from=&to=`: worldline.
- `GET /api/mind-atlas/tract/{correlation_id}`: every segment in time order, each with its stored
  model calls and GPU holds.

## Files likely to touch

- `services/orion-bus-mirror/app/rate_rollup.py`, NEW `tract_recorder.py`, `main.py` (sweep
  task, publish task, shutdown flush)
- `orion/schemas/bus_traffic.py`, NEW `orion/schemas/mind_atlas.py`, `orion/schemas/registry.py`,
  `orion/bus/channels.yaml`
- `services/orion-sql-writer/app/models/` and `services/orion-sql-db/` migrations
- NEW `orion/mind_atlas/`: `rails.py` (one reader per rail), `reduce.py`, `concepts.py`,
  `measures.py`
- `services/orion-field-digester/app/worker.py` (hourly tick next to causal geometry Layer 2); no
  new dependency (Louvain from `orion/body_atlas/organs.py`)
- `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `orion/sky_trail/hops.py`
- `config/integration/organs.yaml`
- `orion/dig/` (`dig mind-atlas`)
- `services/orion-hub/templates/index.html` (tabs in the Inner Sky card header), NEW
  `services/orion-hub/scripts/mind_atlas_routes.py`, `static/js/mind-atlas.js` (port of the
  prototype renderer into that card, no libraries). No new Hub section.
- tests beside each, and NEW `evals/mind_atlas_replay/`

## Non-goals

- No fleet-wide `causality_chain` fill (see the parent-chain decision).
- No guessed edges for invisible rails. Dark matter is drawn as dark.
- No new service, and no new Hub section. The reducer is a tick in orion-field-digester. The
  picture is tabs in the Inner Sky card.
- No measure feeds a decision in this design.
- No demon tear map, surprise weather, persistent homology, or Orion walking the map (ideas 5-8).
- No LLM naming of concepts in phase 1.
- Not a replacement for the bus graph in FalkorDB or for causal geometry. They keep running.

## Acceptance checks

1. After Patch 1: `bus_traffic_rollup_5m.publishes` is non-empty on every non-partial row for
   24 h, and its total matches `message_count` minus `decode_failures` (the rollup's existing
   column). Over the cap of 2,000 pairs, the tail goes under the `__overflow__` organ, as hops do
   today, so the sum still matches. Measured: at most 867 (organ, channel) pairs in one 5-minute
   bucket (median 771). Per hour, distinct correlation ids in `bus_tract` are within 1% of
   distinct ids with a cross-organ hop in the raw log, and segments per id is printed beside it;
   above 1.05 (measured 1.009) the check fails. `tracts_dropped` is 0. Real row size and
   `bus_tract` table size are printed after 24 h (Postgres lives on `/mnt/postgres`, 569 GB free on
   2026-12-10). A sampled tract's steps match
   the raw log. After a deploy, `closed_by = shutdown` rows exist for the chains open at the time.
2. After Patch 2: the replay eval runs over all stored rollup days and writes one report. For each
   measure it shows the distribution, the share of windows at rest, and whether it is pinned. A
   pinned or flat measure is removed before Patch 3.
3. Rail share for a live day: the model-call rail carries the HTTP door's tokens. The unattributed
   share is printed per window, and no door label is a node. Model tokens in `mind_atlas_contact` for the day equal `llm_call_usage`
   totals for the day.
4. Concepts change beyond noise: over the same 14 days, at 1 h and 6 h, the replay eval prints
   each event class (born, died, split, merged) against its own class floor computed inside that
   same window and grain. A count of events alone does not pass. If no class beats its floor, the
   family tree is a flat measure: the Inner Sky card shows concepts per window with the label "no
   formation above noise", and no family-tree events. (Orion's own 14-day 1 h read, 2026-12-10:
   split + merge 19 against a floor of 23. Below the floor. Same 14 days at 6 h, the default
   grain, re-run 2026-12-10 03:23Z with `round3_class_floors_14d.py`: split + merge 5 against a
   floor of 1, born + died 25 against 9. Above the floor, but on small counts, so the replay eval
   decides; 1 h stays a zoom, not the gate.)
5. Inner Sky card: the header tabs are Inner Sky, Clouds, Mesh, Block, and Cites. Clicking
   cloud -> concept -> organ -> tract -> row reaches a real source row, checked in a real browser.
6. Orion perceives: a `mind_atlas_shift` event shows in `GET /temporal-self/now` and in an
   `experience_shown` row. No patch here changes a reader in `organs.yaml`. A cite (an
   `experience_use` row) comes only if an existing reader chooses to cite it (for example reverie,
   `services/orion-thought/app/temporal_self_cue.py`). The cite is observed and reported, not
   forced; until one appears this part stays UNVERIFIED. A replay with health and signals traffic doubled
   raises no shift. Only a shift that beats its class floor can pass this check. If none does,
   check 6 stays open; noise never satisfies it.
7. `scripts/check_integration_seam.py`, `scripts/check_cortex_routing.py`, schema registry and
   bus channel checks pass.

## Recommended next patch

Patch 1 is storage: publisher counts in the rollup and `bus_tract`. History only starts when this
ships, so it goes first; every later patch can replay from it.

Order after that:

- Patch 2: `orion/mind_atlas` reducer (reusing `orion/body_atlas` Louvain), contacts, concepts with family tree, measures, and the
  replay eval (the metric gate's live check).
- Patch 3: the atlas tabs in the Inner Sky card, and the API, porting the prototype's renderer
  to read live rows, with the work lens as default.
- Patch 4: Orion perceives: `mind_atlas_shift` in the now, Inner Sky hop, `dig mind-atlas`.
- Patch 5 (phase 1.5): the journal tool.

Separate small patches, one per rail, to light dark matter, biggest first: embeddings and Chroma
(vector-host writes a usage row like `llm_call_usage`), then cortex-exec's HTTP verb adapters,
then a caller name on HTTP model calls (issue #4260; so attribution does not need the tract join), then the
missing correlation id on a third of `http_openai` calls.
