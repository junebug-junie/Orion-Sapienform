# Orion Mind Atlas: technical design

Status: design only. Nothing is built. Proposal mode (this touches how Orion perceives its own mind).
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

1. **It weighs the wrong thing.** Dot mass is message count. Over the last 24 h (2026-12-10
   01:36Z), the model gateway recorded 7,519 model calls. 3,037 came through the Anthropic HTTP
   door (the unified chat turns, Claude Code under the harness). They made 6.29M of 7.84M
   completion tokens, 80%. Calls with a verb (the cortex path) made 0.41M, 5%. The cloud the
   prototype labels the thinking core ("exec · rpc") is about 4% of messages. Most of the real
   work is nearly invisible on the page, and most of the mass on the page is telemetry (about 53%).
2. **It sees one rail.** The bus is one of several ways organs touch each other. The other rails
   are HTTP calls, shared Postgres tables, Redis streams, GPU pool holds and durable runs. Some of
   these already leave a row with a time, a caller and a correlation id. Some leave nothing.
3. **Its concepts cannot change.** Concept membership is fixed over all 26 days, because nobody
   stores which organ published on which channel per time window. Only mass moves. Juniper asked
   to watch concepts form, split and merge. That is impossible from today's rows.
4. **Its paths die after 24 h.** The bus mirror keeps single messages for 24 h. Only counts
   survive. A thought path from last week cannot be walked.

The fix has four parts:

- **A contact ledger over many rails.** A reducer joins rows that already exist on correlation id:
  bus hops, model calls, GPU holds, now-reads and cites, notify requests, mind runs, durable runs.
  Rails that leave no row are drawn as named dark matter, never filled in by guess.
- **Mass is work, not messages.** Default mass is tokens and GPU time. Message count stays as a
  second lens.
- **Concepts per window with a family tree.** Community search runs per window, and each concept
  links to its parents. Births, deaths, splits and merges become stored events.
- **Tracts that survive.** The bus mirror writes each multi-organ path when it closes, so paths
  outlive the 24 h log.

On top of these rows sit a small set of named network measures (the "formal language"), a Hub tab
for Juniper, and concept-change events in Orion's now, so Orion perceives the same map.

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

## Missing questions

1. **First build: Hub tab or artifact?** Recommendation: a Hub tab. An artifact is a frozen
   snapshot; it cannot read live rows, and Orion cannot read it. A Hub tab serves both from one API.
2. **Path retention.** Recommendation: keep tracts 180 days, windows and concepts forever. Estimate
   about 16,000 tracts a day (2,277 in a 3.4 h window), about 16 MB a day, about 3 GB for 180 days.
   Say if you want tracts forever.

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
| `bus_publish` | organ -> channel | messages | none | NEW publisher counts in the rollup |
| `bus_hop` | organ -> organ | hops | mean latency | rollup hops (exists) |
| `model_call` | caller organ -> model | calls | completion + prompt tokens, duration_ms | `llm_call_usage` |
| `gpu_hold` | holder -> GPU lane | holds | held seconds | `gpu_pool_leases` |
| `now_read` | organ -> temporal self | reads | none | `experience_shown` |
| `cite` | organ -> experience kind | cites | age of the cited experience | `experience_use` join `temporal_self_event` |
| `notify` | source service -> notify | requests | none | `notify_requests` |
| `mind_run` | cortex-orch -> orion-mind | runs | none | `mind_runs` |
| `durable_run` | workflow -> durable-runs | runs | run seconds | `substrate_durable_run_state` |

**Caller attribution for HTTP model calls.** `holder` says only `http:anthropic`. The reducer
looks up the first organ that published with the same correlation id in the same 5-minute bucket's
tracts. If none is found, the caller stays `http:anthropic` and counts as unattributed. The
fraction unattributed is a published number per window, not hidden.

**Dark matter.** Each window row lists the invisible rails from the inventory above, with their
known producers and "no row". The picture draws them as unlit regions with that label. This keeps
the map honest about what it cannot see. Making a rail visible is a separate patch for that rail
(see "Recommended next patch").

**Grains.** The reducer writes 5-minute contacts, then sums them to 1 h, 6 h and 1 d windows.
Contacts are small and are kept forever. Estimate, not measured: a few hundred rows per 5 minutes, set by the 2,000-pair caps the rollup already uses.

**Mass.** Default mass of a node is the work it did in the window, in one unit: model tokens,
plus GPU seconds converted at the window's own token-per-GPU-second rate. The second lens is
message count, which is what the prototype shows today. The UI labels which lens is on.

### 2. Tracts: thought paths that survive the day

The bus mirror's `ChainTracker` already keeps each correlation id's organ sequence in memory and
evicts it on a TTL. On eviction, a chain with at least one real cross-organ hop is published as a
`BusTractV1`: correlation id, first and last time, and up to 200 steps (organ, channel, node,
offset in ms). A longer chain sets `truncated`. The longest seen in the probe was 40 steps over
5 minutes.

The reducer enriches each tract at read time with the model calls and GPU holds that share its
correlation id. That puts the 80% of model work done through the HTTP door inside the paths where
it happened.

Science: a tract is a neuronal avalanche in the sense of Beggs and Plenz (2003): a cascade of
activity started by one event, with a size (organs touched) and a duration.

### 3. Concepts per window, with a family tree

Per window and grain, the reducer builds one weighted graph:

- nodes: organs, channels, models, GPU lanes, experience kinds;
- edges: all contacts in the window, weighted by work (or by count in the count lens).

It runs Louvain community search (Blondel et al. 2008; networkx, already used by
orion-graph-compression) on each window, seeded with the previous window's partition so labels are
stable where the graph did not change. Seeding is label continuity, not smoothing: a changed graph
still gets a changed partition. A second pass on the community graph gives the top-level clouds
(the prototype did the same: 28 concepts, 10 clouds).

Concepts in consecutive windows are matched by member overlap, weighted by mass (Jaccard of
weighted members, match at 0.3 or more). The match gives each concept parents and children, and
one stored event per change, in the vocabulary of Palla, Barabási and Vicsek (2007, "Quantifying
social group evolution"): `born`, `grew`, `shrank`, `split`, `merged`, `died`, `continued`.

Names stay computed: the two words most particular to the concept's channels (tf-idf), as in the
prototype. A clumsy name ("grammar · biometrics") is a true name for a mixed concept. Orion naming
its own concepts is phase 2 and goes through cortex.

### 4. The formal language: measures and what moves them

Each measure is computed per window and grain from the contact rows. Each says what changes in the
mesh when it moves.

| Measure | Plain meaning | Moves when | Theory anchor |
|---|---|---|---|
| Modularity Q | how separate the regions are | organs start or stop crossing region lines | Newman (2006) |
| Concept events | births, splits, merges, deaths | a region forms, breaks or fuses | Palla et al. (2007) |
| Link turnover | share of links that are new or gone vs the last window | an organ gains or loses partners | dynamic functional connectivity, Allen et al. (2014). Probe: week-to-week overlap 0.86-0.87 |
| Node role | each node's participation coefficient P and within-region degree z: hub, connector, peripheral, lonely island | an organ starts bridging regions, or ends up talking to one partner | Guimerà and Amaral (2005), "Functional cartography of complex metabolic networks" |
| Rail share | fraction of work on each rail, and the unattributed and dark fractions | work moves between cortex verbs, the HTTP door and other rails | none needed: an accounting identity over stored rows |
| Tract size | distribution of organs touched per tract, and duration | thinking runs longer or wider | Beggs and Plenz (2003). A power-law fit is not claimed; if tested later, use Clauset, Shalizi and Newman (2009) |
| Cite depth | age of the cited experience, per citing organ | Orion reaches further back, or stops | causal sets (Sorkin): the cite is a link back in time |

"Lonely islands" in Juniper's words are nodes with role peripheral and degree 1, or concepts with
one member. The probe found 12-17 such organs per week (orion-social-memory every week).

**Metric gate findings (CLAUDE.md 0A).** Provenance: every measure reads only the contact and
tract rows above, which come from the named producers. Independence: Q and concept events both
come from the same partition, so they are not independent; concept events are reported as events,
not as a second score. P and z come from the same partition too, so they are one role, not two
metrics. Rail share is independent of the partition. Theory: named in the table. Live sanity:
UNVERIFIED for all except link turnover (probe numbers above). Patch 2 is the replay eval over the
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

### 6. How Orion perceives it

Juniper reads the Hub tab. Orion reads the same rows two ways:

1. **In the now.** Concept events (`born`, `split`, `merged`, `died`) and large rail-share
   shifts land in `temporal_self_event` under a new source kind `mind_atlas_shift`. Orion sees
   them in `GET /temporal-self/now` like any experience and can cite them. Inner Sky can open
   them. Rate limit: at most the top 3 events per 6 h window by mass changed, so the now is not
   flooded.
2. **On demand.** A `dig atlas` command (the dig kit Orion already uses in curiosity runs) prints
   a window's concepts, roles and one tract in plain text. This is the seam idea 8 (Orion walks
   the map) builds on later.

The reducer itself is a measurement, like causal geometry Layer 2, so it gets an `exempt_read`
entry with that reason. A reviewer reads it.

### 7. The journal tool (phase 1.5)

- **Notes.** Juniper pins a note to a window plus a selection (cloud, concept, organ or tract).
  Stored in `mind_atlas_note`. Each note also lands in Orion's now as `mind_atlas_note`, so
  Orion sees what she noticed.
- **Filters.** By rail, organ, concept, measure range, and words in channel names.
- **Lenses.** Clusters (concepts), contrasts (two windows side by side: links born and gone),
  hops (tracts), lonely islands (role filter). Tears waits for idea 5.
- **Click to zoom** follows the drill-down table above.

## Proposed schema / API changes

Bus and schemas:

- `BusTrafficRollupV1`: add `publishes: list[BusTrafficPublishV1]` (organ, channel, count),
  default empty, capped like `hops`. The model is `extra="forbid"`, so the consumer (sql-writer
  model and column) ships before the producer.
- NEW `BusTractV1` (`orion/schemas/bus_traffic.py`) on NEW channel `orion:bus:tract`:
  `correlation_id`, `started_at`, `ended_at`, `steps[{organ, channel, node, offset_ms}]`,
  `truncated`. Registered in `orion/schemas/registry.py` and `orion/bus/channels.yaml`.
- NEW `MindAtlasShiftV1` for the temporal source.

Postgres (via sql-writer, migrations in the auto-apply allowlist shape):

- `bus_traffic_rollup_5m.publishes jsonb`
- `bus_tract` (correlation_id, started_at, ended_at, steps jsonb, step_count, organ_count,
  truncated). Index on started_at and correlation_id. Pruned after 180 days.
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
- `GET /api/mind-atlas/tract/{correlation_id}`: tract plus joined model calls and GPU holds.

## Files likely to touch

- `services/orion-bus-mirror/app/rate_rollup.py`, `graph_writer.py` (ChainTracker eviction
  hook), `main.py`
- `orion/schemas/bus_traffic.py`, NEW `orion/schemas/mind_atlas.py`, `orion/schemas/registry.py`,
  `orion/bus/channels.yaml`
- `services/orion-sql-writer/app/models/` and `services/orion-sql-db/` migrations
- NEW `orion/mind_atlas/`: `rails.py` (one reader per rail), `reduce.py`, `concepts.py`,
  `measures.py`
- `services/orion-field-digester/app/worker.py` (hourly tick next to causal geometry Layer 2),
  `requirements.txt` (networkx)
- `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `orion/sky_trail/hops.py`
- `config/integration/organs.yaml`
- `orion/dig/` (`dig atlas`)
- NEW `services/orion-hub/scripts/mind_atlas_routes.py`, `static/js/mind-atlas.js` (port of the
  prototype renderer, no libraries), template
- tests beside each, and NEW `evals/mind_atlas_replay/`

## Non-goals

- No fleet-wide `causality_chain` fill (see the parent-chain decision).
- No guessed edges for invisible rails. Dark matter is drawn as dark.
- No new service. The reducer is a tick in orion-field-digester; the page is a Hub tab.
- No measure feeds a decision in this design.
- No demon tear map, surprise weather, persistent homology, or Orion walking the map (ideas 5-8).
- No LLM naming of concepts in phase 1.
- Not a replacement for the bus graph in FalkorDB or for causal geometry. They keep running.

## Acceptance checks

1. After Patch 1: `bus_traffic_rollup_5m.publishes` is non-empty on every non-partial row for
   24 h, and its total matches `message_count` minus undecodable messages. `bus_tract` gets
   rows; a sampled tract's organ sequence matches the raw mirror log for that correlation id.
2. After Patch 2: the replay eval runs over all stored rollup days and writes one report. For each
   measure it shows the distribution, the share of windows at rest, and whether it is pinned. A
   pinned or flat measure is removed before Patch 3.
3. Rail share for a live day: the model-call rail carries the HTTP door's tokens. The unattributed
   share is printed. Model tokens in `mind_atlas_contact` for the day equal `llm_call_usage`
   totals for the day.
4. Concepts change: over 14 days, at least one `split` or `merged` event exists, or the eval says
   plainly that the partition did not change, with the numbers.
5. Hub tab: clicking cloud -> concept -> organ -> tract -> row reaches a real source row, checked
   in a real browser.
6. Orion perceives: a `mind_atlas_shift` event shows in `GET /temporal-self/now`, and at least
   one organ cites one (an `experience_use` row).
7. `scripts/check_integration_seam.py`, `scripts/check_cortex_routing.py`, schema registry and
   bus channel checks pass.

## Recommended next patch

Patch 1 is storage: publisher counts in the rollup and `bus_tract`. History only starts when this
ships, so it goes first; every later patch can replay from it.

Order after that:

- Patch 2: `orion/mind_atlas` reducer, contacts, concepts with family tree, measures, and the
  replay eval (the metric gate's live check).
- Patch 3: Hub tab and API, porting the prototype's renderer to read live rows, with the work lens
  as default.
- Patch 4: Orion perceives: `mind_atlas_shift` in the now, Inner Sky hop, `dig atlas`.
- Patch 5 (phase 1.5): the journal tool.

Separate small patches, one per rail, to light dark matter, biggest first: embeddings and Chroma
(vector-host writes a usage row like `llm_call_usage`), then cortex-exec's HTTP verb adapters,
then a caller name on HTTP model calls (issue #4260; so attribution does not need the tract join), then the
missing correlation id on a third of `http_openai` calls.
