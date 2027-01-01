# orion-bus-mirror

A “wiretap + relay” for the Orion Titanium bus. Use it to copy a slice of the bus into a debug stream/namespace and/or record it for replay.

Also publishes a bus-native `SystemHealthV1` heartbeat to `orion:system:health` every
`HEARTBEAT_INTERVAL_SEC` (default 10s), on its own independent bus connection, separate from
the connection it uses to subscribe/mirror traffic. See
docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md.

---

## Status: re-enabled for the bus-synaptic-graph arc; the SQLite failure mode recurred once, now fixed

Live incident, 2026-07-24 (first occurrence): this service was left running with
`MIRROR_PATTERN=orion:*`, which matches all 265 channels registered in
`orion/bus/channels.yaml` -- the entire bus, not the narrow debug slice this
README recommends below. With no retention/rotation cap, the recording grew
to **98GB** before anyone noticed, on the `/mnt/scripts` disk (shared with
the codebase and all worktrees). The 98GB recording was archived (not
deleted) to `/mnt/postgres/dumps/bus-mirror/bus_mirror.sqlite`, and
`MIRROR_DATA_DIR` moved to `/mnt/postgres/bus-mirror/data`.

This service was subsequently re-enabled the same day for the bus-synaptic-graph
arc below (Phase 1/2 need the full `orion:*` firehose, not a narrow lens --
that's what the bounded graph state is for). **The SQLite raw-log path recurred
the exact same failure mode a second time**, found live: 4.4GB and climbing
(~3.49M rows) while this service ran continuously for the arc, because the raw
log always writes unconditionally alongside the graph state and *still* had no
retention cap -- moving the data directory fixed *where* the failure could
happen, not *whether* it could.

**Fixed**: `MIRROR_SQLITE_RETENTION_HOURS` (default 24) + `MIRROR_SQLITE_PRUNE_INTERVAL_SEC`
(default 3600) -- rows older than the retention window are deleted by a loop that waits
that interval *after* each prune. A prune took about 45 minutes on 2026-12-25 and 2 h 46 min on 2026-12-30 (537,900 rows). A row lives 24 h plus
at most one pause and one prune, so up to about 28 h at that speed. That prune deleted 54 rows a second while up to 48 new
ones a second came in. If deletes ever fall behind, prunes get longer each time and rows live longer than this says. Nothing is pruned while the
service is stopped. That is how long a query finds a row. Its bytes can stay longer, see "How long a message really stays" below
(`app/main.py::_prune_old_bus_events`/`_run_sqlite_retention_loop`). This bounds
row *growth* going forward. It does **not** shrink the already-bloated file on
disk (SQLite `DELETE` marks pages free for reuse, it doesn't return them to the
OS) -- if you want to reclaim disk space from a file that grew before this fix
was deployed, run a one-off, operator-initiated (needs ~2x the file's current
size in free disk space during the operation, can take a while on a multi-GB file):
```bash
docker compose -f services/orion-bus-mirror/docker-compose.yml exec orion-bus-mirror \
  sqlite3 /data/bus_mirror.sqlite "VACUUM;"
```
Not run automatically by this service, and not required for the retention fix
itself to work -- only needed if you specifically want the on-disk file size to
shrink.

### How long a message really stays

`MIRROR_PATTERN=orion:*` records every channel, so every model request and reply on the bus is in here with its full text.

**Two exceptions.** A message of a turn that is not kept ("Don't keep" on Hub's Talk panel): its sender marks it
(`orion/core/bus/not_kept.py`), and the row says only that it was sent. And what the body car saw, and which place it was. Orion can forget or refuse a place, so those messages
are recorded without it (`app/private_payloads.py` names the channels and the fields that stay).

- **As a row:** 24 h to about 28 h, as above.
- **In the free pages of the main file:** the pages are zeroed when a row is deleted. Of 3,000 free pages drawn at random on
  2026-12-25, 12 were not zeros, and all 12 had been taken for new rows by the time the list was read again. That comes
  from how this image's SQLite is built (`PRAGMA secure_delete` is 1 there, from the compile option `SECURE_DELETE`).
  No code here asks for it, and a different base image could end it.
- **In `bus_mirror.sqlite-wal`: no time limit.** The file (617 MB) is overwritten from its start and never shrunk, so
  its tail keeps old pages until a long write reaches them. On 2026-12-25 it held the first page of 62 rows that the
  table no longer had. The oldest was 31.8 h old, and the oldest row in the table was 25.7 h old. A restart does not
  always clear it: the file was older than the last start of the container.

To show that a text is gone, search the bytes of both files as well as the table. A row is JSON over 4 KB pages, so a
phrase can be escaped or cut by a page end: search for several short ones.

**Other copies.** `/mnt/postgres/dumps/bus-mirror/bus_mirror.sqlite` (104.5 GB, the "98GB" recording above) is the archived first recording. Its rows run
from 2026-01-09 to 2026-04-07, and nothing deletes it. No job in this repo copies the live recording: the nightly backups
take `/mnt/scripts` and named databases, not `/mnt/postgres`. If `MIRROR_DATA_DIR` is unset, compose falls back to `./data`
in the checkout, and then the nightly `/mnt/scripts` backup would keep up to 14 copies. `MIRROR_PARQUET_DIR`
(`/data/parquet`) is created at every start and nothing writes to it.

---

## Bus synaptic graph (Phase 1)

An additive, independently-gated capability alongside the SQLite raw-log path above:
`MIRROR_GRAPH_ENABLED=true` writes bounded, aggregated edges into FalkorDB instead of
an ever-growing log. This is the architecture that makes running against the full
`MIRROR_PATTERN=orion:*` firehose actually sustainable — state size is bounded by mesh
topology (organs × channels), not by message count, so it does not repeat the 98GB
failure described above. `MIRROR_GRAPH_ENABLED` defaults to `true` in `.env_example`;
the two paths (SQLite, graph) are controlled by separate settings and can run
independently or together. Changing the setting does not restart the container.

Design doc: `docs/superpowers/specs/2026-07-24-bus-vitality-field-signal-brainstorm.md`,
"Big-swing direction: a live bus synaptic graph (FalkorDB)". This is Phase 1 of that
direction only — the foundation, not the full scope described there.

**Graph shape** (graph name `FALKORDB_BUS_GRAPH`, default `orion_bus_synapse`, on the
shared FalkorDB instance at `FALKORDB_URI`):
- `(:Organ {organ_id})-[:PUBLISHES {count, last_seen_epoch, gap_ewma_sec, gap_var, gap_zscore}]->(:Channel {channel})`
  — every publish this wiretap observes. `gap_ewma_sec`/`gap_var` are a rolling EWMA
  baseline of the inter-arrival gap; `gap_zscore` is how surprising the *most recent*
  gap was against that baseline.
- `(:Organ)-[:CAUSALLY_FOLLOWED_BY {count, last_seen_epoch, latency_ewma_sec, latency_var, latency_zscore}]->(:Organ)`
  — derived when a second envelope carrying a `correlation_id` already seen from a
  *different* organ arrives within `MIRROR_GRAPH_CHAIN_TTL_SEC` (default 120s). Same
  EWMA/z-score shape, over hop latency instead of publish gap.

**Channel node collapsing (fixed 2026-07-24, found via the Hub hot-path view):** `Channel`
node identity is normalized against `orion/bus/channels.yaml`'s wildcard catalog entries
(`orion.bus.census.normalize_channel_name`, the same wildcard-prefix matching
`compute_census()` already used for Phase 2's census diff) before being written. Without
this, every dynamic per-request reply channel (e.g.
`orion:exec:result:LLMGatewayService:<uuid>`) got its own permanent node — live-found:
~9K `Channel` nodes against a 264-entry declared catalog. Now they collapse to the
matching catalog wildcard entry (narrowest/most-specific match wins when more than one
wildcard matches the same channel; an exact literal catalog entry always short-circuits
wildcard matching, even if a wildcard sibling would also prefix-match it -- otherwise
already-declared, already-bounded channels like `orion:exec:result:LLMGatewayService`
would themselves get incorrectly merged into the broader `orion:exec:result:*` bucket,
exactly backwards -- caught in review). Catalog is loaded once at process startup (static
for the process lifetime), not re-read per message -- a channel added to `channels.yaml`
while this service is running won't be normalized (or a channel removed will keep being
normalized against the stale entry) until the next restart. Since 2026-12-24 a pull that
changes `channels.yaml` rebuilds this service (`scripts/service_rebuild_paths.yaml`,
`orion_data_readers`). This only affects
*new* writes. `scripts/stale_channel_node_cleanup.py` deletes the per-request nodes left from
before a channel was in the catalog (dry run by default). It refuses while an edge on one of
those nodes has no properties: deleting such an edge crashed FalkorDB on 2026-12-24, and the same
delete still crashes 4.24.1.

**What this deliberately does NOT build** (honesty over completeness):
- **No `CONSUMES` edge.** A passive wiretap only ever observes publishes — it cannot
  see who actually received a pub/sub message. A live `CONSUMES` edge would need each
  consumer to self-report, the same pattern the RPC-health arc already built for 2
  services (PR #1313) — not something this service can infer by eavesdropping. Do not
  fake this edge from `channels.yaml`'s static `consumer_services` metadata; that is
  config truth, not runtime truth.
- **No anomaly propagation across edges, no node centrality, no chain-shape
  clustering.** Named as Phase 3+ in the design doc, not built here. (In-flight chain
  tracking and per-verb latency slicing *are* now built — see "Phase 2" below.)

**A real cold-start caveat**: an edge's first `gap_zscore`/`latency_zscore` is always
`null` (no baseline exists yet to be anomalous against — see `compute_ewma_update`'s
docstring in `app/graph_writer.py`), and the *second* observation on a fresh edge can
read as an extreme z-score (the variance floor is tiny until a few real observations
have accumulated). Don't trust a z-score on an edge with `count < ~5` yet.

**Known gaps** (found in review, acceptable for a Phase 1 foundation, not fixed here):
- **Single-instance only.** `BusSynapticGraphWriter`'s read-then-write pattern (read
  prior EWMA state, compute the update, write it) has no CAS/version check. Running
  more than one `orion-bus-mirror` container against the same graph concurrently would
  race and corrupt edge state. Nothing in `docker-compose.yml` enforces this today.
- **No write-health visibility.** Graph-write failures (e.g. FalkorDB unreachable) are
  caught and logged at `warning`, never surfaced anywhere else — an operator flipping
  `MIRROR_GRAPH_ENABLED=true` against a broken config has no signal short of grepping
  logs or querying the graph directly. A consecutive-failure counter feeding `/stats`
  (itself still a stub) is the natural follow-up, not built here.

**Query it directly** (once `MIRROR_GRAPH_ENABLED=true` has been running a while):
```cypher
MATCH (o:Organ)-[e:PUBLISHES]->(c:Channel)
WHERE abs(e.gap_zscore) > 3 AND e.count > 5
RETURN o.organ_id, c.channel, e.gap_zscore, e.count
ORDER BY abs(e.gap_zscore) DESC
```

**Or via Hub's read-only debug API** instead of raw Cypher: `services/orion-hub/scripts/bus_synaptic_graph_routes.py`
(`GET /api/bus-synaptic-graph/summary|hot-organs|hot-edges|anomalies`) — see that service's README
"Bus synaptic graph debug routes" section.

**Consumer, built 2026-07-25: transport-domain redesign.** Live-verified this graph already covers
`orion-harness-governor` traffic (`hub -> orion-harness-governor`, `latency_zscore=-2.10, count=5`)
— a blind spot the RPC-health-only transport redesign
(`docs/superpowers/specs/2026-07-23-transport-domain-rpc-health-redesign.md`) explicitly can't
see, since that service's RPC mechanism isn't `OrionBusAsync.rpc_request()`. `orion-substrate-
runtime`'s `_bus_synaptic_tick` (`SUBSTRATE_BUS_SYNAPTIC_TICK_ENABLED=true`, live since 2026-07-25,
PR #1380 -- correcting a stale "shadow-only" claim this paragraph carried before) reads this
graph's `PUBLISHES.gap_zscore`/`CAUSALLY_FOLLOWED_BY.latency_zscore` edges directly via
`RedisGraphQueryClient` and writes `node:substrate.bus_synaptic`
(`orion/substrate/prediction_error.py::bus_synaptic_prediction_error`). Distinct from the
already-built recall reasoning consumer (Idea 4,
`docs/superpowers/specs/2026-07-24-bus-synaptic-graph-reasoning-consumer-design.md`) — this feeds
the Sentience Striving Program's transport prediction-error gap specifically, not chat context.
The metacog-trigger dispatch half is now also built and live
(`EQUILIBRIUM_METACOG_TRANSPORT_BUS_SYNAPTIC_POLL_ENABLE=true`, 2026-07-26, PR #1385/#1387 --
`build_transport_metacog_trigger_from_bus_synaptic()`, `services/orion-equilibrium-service`) --
no real fire observed yet (current signal sits below the fire threshold), so watch `orion_metacog`
for the first real `trigger_kind=transport` row from this evidence source before fully trusting
the path.

---

## Bus synaptic graph (Phase 2)

Two additions on top of Phase 1's foundation, both gated by the same
`MIRROR_GRAPH_ENABLED`, no new settings required to enable them.

**In-flight / long-running chain tracking.** `ChainTracker` now remembers when each
`correlation_id` was *first* seen, not just its most recent hop. Every
`MIRROR_GRAPH_INFLIGHT_LOG_INTERVAL_SEC` (default 30s), a background task logs a
summary of every chain still being tracked:
```text
bus synaptic graph in-flight chains: open=3 long_running=1 max_duration_sec=47.2
```
A chain counts as "long-running" once its duration exceeds
`MIRROR_GRAPH_LONG_RUNNING_THRESHOLD_SEC` (default 30s). **This is log-only** — not
wired into `NODE_CHANNELS`, the field-digester, or any other consumer yet; the
smallest real step that makes the signal observable before deciding how it should be
consumed further (Phase 3+, not decided).

Real limitation, not solved here: **there is no terminal marker in the envelope
schema.** "In-flight" means "has had activity within `MIRROR_GRAPH_CHAIN_TTL_SEC`,"
not "known to still be genuinely running" — a chain that finishes and one that's
abandoned both just stop appearing once they go quiet past the TTL. Don't read
`open_count` as "N operations currently executing"; read it as "N flows have had
recent activity."

**Fixed post-deploy, found in real traffic (2026-07-24):** `summarize_open_chains`
only counts chains with `real_hop_count >= 1` (a `min_real_hop_count` parameter,
configurable, default `1`). Most bus envelopes carry a fresh, never-repeated
`correlation_id` (`BaseEnvelope`'s `default_factory=uuid4` — only *propagated*
correlation_ids ever produce a second hop), so an unfiltered count was dominated by
one-shot messages sitting in the tracker until TTL eviction. Live before the fix:
~6800 tracked entries, only 51 ever became a real `CAUSALLY_FOLLOWED_BY` edge, yet
~5000 were being logged as `long_running` — schema-valid, completely misleading.
Caught in review: the first cut of this fix filtered on `hop_count` (total
observations), which still credits same-organ repeats that never touch a different
organ — `real_hop_count` counts only genuine cross-organ hops, the kind that produce
a real `CAUSALLY_FOLLOWED_BY` edge. `hop_count` is still reported on `OpenChainInfo`
for visibility, just no longer used as the filter.
Also fixed in the same pass: `ChainTracker`'s internal store is now an `OrderedDict`
with `move_to_end()` on every touch, so eviction pops only the genuinely-stale prefix
instead of scanning the full (thousands-of-entries) table on every single message —
a real, measured contributor to CPU usage at full mesh traffic volume.

**Per-verb latency** (`EXECUTES_VERB` edges, `(:Organ)-[:EXECUTES_VERB {node,
count, last_seen_epoch, latency_ewma_sec, latency_var, latency_zscore}]->(:Verb
{verb_name})`): mined from any envelope whose payload has a `steps[]` array with real
measured `latency_ms` per step (the `cognition.trace` shape) — same EWMA/z-score
mechanism as Phase 1's edges, applied per (organ, verb, node) triple.

**Fixed 2026-07-25** (was: "`last_node` captured but does not partition the
baseline"): `node` is now part of the relationship's identity (in both the read
and write Cypher), not just a mutable `SET` property -- an organ running the same
verb on two hosts now gets two independent EWMA baselines, cleanly separating
"this verb is slow" from "this specific machine is loaded." A missing node is its
own real `"unknown"` partition, not silently dropped or blended into whichever
host happened to report most recently. See
`docs/superpowers/specs/2026-07-25-bus-synaptic-graph-verb-latency-and-causal-gaps.md`.

Still not built: slicing by preceding verb in a chain, by `model_used`, or by
concurrent in-flight-chain count at the same moment — named as real ideas in the
design doc, scoped but not implemented (same doc as above, Idea 2.2).

**Fixed in review, worth knowing about**: unlike Phase 1's facts (derived only from
trusted envelope metadata and wall-clock timestamps), `extract_verb_step_facts` reads
arbitrary nested payload content, so it guards against two things Phase 1 never had
to: `steps[]` is capped at `MIRROR_GRAPH_MAX_VERB_STEPS` (default 200, truncated not
errored) so a buggy/adversarial producer sending a huge array can't hold up the mirror's
graph queue, and non-finite `latency_ms` (`NaN`/`Infinity`) is rejected rather than
silently accepted — a single NaN observation would otherwise permanently poison that
edge's EWMA baseline with no self-healing (verified live in review).

```cypher
MATCH (o:Organ)-[e:EXECUTES_VERB]->(v:Verb)
WHERE abs(e.latency_zscore) > 3 AND e.count > 5
RETURN o.organ_id, v.verb_name, e.node, e.latency_ewma_sec, e.latency_zscore
ORDER BY abs(e.latency_zscore) DESC
```


## Traffic rollup (5-minute history, 2026-11-13)

The raw SQLite log keeps about a day and the FalkorDB graph keeps only running averages, so
no bus history survived past a day. The traffic rollup keeps a durable 5-minute
history. It is Patch 1 of `docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md`.
Its reader is the Patch 2 replay eval (Layer 2 whole-body structure features); nothing
in cognition reads it yet.

What happens:

1. Every message the mirror receives is counted as soon as it is read, before any
   store is written, except messages on `orion:bus:tract`. Those stay in the raw log and stay out of
   `message_count`. The mirror counts them in `self_published` instead.
   Undecodable messages count too, and also count as `decode_failures`.
2. The channel name is normalized against `orion/bus/channels.yaml` (dynamic reply
   channels collapse onto their wildcard entry). Uncataloged channels keep their literal
   name; past 2000 distinct names in one bucket the rest count under `__overflow__`.
3. Every cross-organ hop the ChainTracker reports (same `correlation_id`, different
   `source.name`) adds one to `hops[from_organ -> to_organ]`, with the mean gap in
   seconds between the two messages. The ChainTracker now runs whenever the graph OR
   the rollup is on.
4. Buckets are wall-clock aligned: `bucket_start = floor(epoch / 300) * 300`. Every
   10 s a background loop publishes each closed bucket as one `BusTrafficRollupV1` on
   `orion:bus:traffic:rollup` (kind `bus.traffic.rollup.v1`). `orion-sql-writer` stores
   it as one row in `bus_traffic_rollup_5m` (insert-only; `rollup_id =
   "<node>:<bucket_start iso>"`, so a re-publish is a no-op).

Honest edges:

- `partial = true` marks a bucket the mirror did not hear in full: the bucket the process
  started in, and the buckets on both sides of a gap. A gap is any failed subscription,
  however short, or any silence longer than `MIRROR_SILENCE_GAP_SEC` (5 s; the longest healthy silence measured on
  2026-12-30 was 2.1 s). Its counts are an undercount, not a traffic dip. Rows from before
  this rule used 30 s and counted messages late whenever a store was slow (issue #5940), so
  an old row with `partial = false` can still be wrong. Readers exclude partial rows. Buckets wholly inside a
  gap get no row. The open bucket at shutdown is lost.
- `writes_dropped` counts the raw-log rows and graph writes the mirror gave up in these five
  minutes because that store's queue was full, both stores together: one message can count
  twice. The message itself is still in `message_count`, so a drop does not make a bucket
  partial. It is a floor. Not in it: what was still waiting when the mirror stopped or
  crashed, the drops of the five minutes a stop falls in (that bucket is never sent), and
  everything before PR #6075, where the column reads 0. So after a restart, a partial or
  missing row next to a 0 means "not known".
- Every silence over the limit is one log line, `heard nothing for N s; the message that ended it was M s old`.
  M close to N or larger: messages were waiting and the mirror was deaf. The line ends in
  `the subscription had dropped, messages are lost`: also deaf, whatever M is. Otherwise, M close
  to 0: the bus was quiet. The wait between a start and its first message gets no line.
- A bucket is published 5 s after it ends (or `MIRROR_SILENCE_GAP_SEC`, if that is longer), so a message stamped just before the
  boundary still lands in it. A message observed after its bucket was published is
  counted in the next open bucket, never re-publishing the old one.
- Publishing is fail-open: a failed publish logs `bus traffic rollup publish failed`
  and is retried on the next tick. Up to 12 closed buckets (1 h) wait; past that the
  oldest is dropped with a warning. The mirror loop never stops for the rollup.
- The mirror subscribes to `orion:*`, so it also counts its own rollup message: one
  message per bucket on `orion:bus:traffic:rollup`. Expected, not a loop.
- A healthy mirror always counts its own heartbeat on `orion:system:health` and its
  previous rollup message, so it never has an empty bucket. A missing row always means
  no data (mirror down, or the bucket dropped after an hour of failed publishes), never
  zero traffic.

- The listener never waits for a store. SQLite rows and graph writes each wait in their own
  queue of 10,000 (about 3.5 minutes at 48 messages a second). A full queue drops the new write, never a
  count, and logs `bus_mirror <store> queue full: dropped N writes`. On stop, open thought
  paths are published first, then waiting writes get 5 s, and what is left is logged. A failed
  SQLite commit is tried again with the same rows, up to 50 times in a row, then the mirror
  exits for a restart at the next message: about 10 s if commits fail at once, about 4 minutes
  if each one waits for a lock. Load test: `evals/run_stalled_store_eval.py`.
- **Holes in the raw log are written into the raw log.** A row on channel `__mirror_hole__` says
  `reason`, `since`, `until`, and for a full queue how many were `dropped`. The reasons are
  `sqlite queue full`, `graph queue full` (graph writes lost, not rows), `subscription dropped`,
  and `mirror restarted`, which every start writes at its first message and which covers rows unsaved at the stop:
  `SELECT envelope_json FROM bus_events WHERE channel = '__mirror_hole__'`. These rows go with
  the log after a day. Dropped graph writes are never made up for.
- If deletes fall behind arrivals, nothing gives way by itself: the raw log grows until the disk
  is full, then commits fail and the mirror restarts again and again, which costs counts too.
  There is no switch that turns off the raw log alone.

**Is the prune keeping up?** Each prune ends with one log line, and a long one writes
`still pruning, ...` every 10 minutes:

```text
bus_mirror sqlite retention: pruned 558858 rows in 6021 s, 1118 DELETEs, longest 4.10 s, oldest row 25.7 h, file 19.65 GB of which 0.40 GB free
```

(The numbers are made up to show the shape.) A DELETE here is one batch of 500 with its commit.

- **Behind: `oldest row` over 30 h in a `pruned` line, or a `still pruning` line past 21600 s (6 h).** A prune
  leaves a row that old only if it ran for 6 h, and with the one-hour pause that means deletes run less than
  1.17 times as fast as rows arrive. The first prunes after a long stop have a backlog and do not count. Prunes of
  1.7 to 2.8 h, as on 2026-12-30, leave 25.7 to 26.8 h.
- **Too slow for the queue: `longest` over 100 s.** That fills half of the row queue. At about 200 s rows are
  dropped, and `writes_dropped` says so.

```bash
docker logs --since 24h orion-athena-bus-mirror 2>&1 | grep -E "retention: (pruned|still)|prune failed|heard nothing|queue full"
```

No `pruned` line in 24 h is a fault too: every hour some rows get too old.

Config: `MIRROR_TRAFFIC_ROLLUP_ENABLED` (default `true`), `MIRROR_SILENCE_GAP_SEC` (default 5). Deploy order for a new
field: the column, then `orion-sql-writer`, then the mirror. `start_before` in `scripts/service_rebuild_paths.yaml` keeps it. An older
writer refuses the row and puts it in `bus_fallback_log`, which nothing replays. Table:
`services/orion-sql-db/manual_migration_bus_traffic_rollup_5m_v1.sql` (also created by
the sql-writer's boot `create_all`).

Check it live:

```bash
docker exec orion-athena-sql-db psql -U postgres -d conjourney -c "SELECT bucket_start, message_count, decode_failures, partial, jsonb_array_length(hops) FROM bus_traffic_rollup_5m ORDER BY bucket_start DESC LIMIT 5"
```

### Thought paths

Beside the rollup, the mirror keeps a thought path for each correlation id that
hops from one organ to another. A step is a change of organ or channel. The same
pair again only refreshes the idle clock. `organ_count` counts every organ that
took a step, including an organ the 200-step cap then left out of the stored
list. Channel changes on the first organ, before the hop, do not add an organ. A path closes after 120 quiet seconds,
or when the process stops. Docker stop cancels the process, and it publishes
the paths that were still open (`closed_by=shutdown`) before it exits. Compose
gives that stop 30 seconds. Closed paths are published once a minute, up to 500
per message, on `orion:bus:tract` (kind `bus.tract.batch.v1`). `orion-sql-writer`
stores one row per path in `bus_tract` and deletes rows older than 180 days.

The mirror's own `orion:bus:tract` messages stay in the 24-hour raw log. They
stay out of traffic counts, hops, and paths, and they count in `self_published`.
The day-after check compares distinct correlation ids that hopped, not the raw
message total. A full publish queue drops the oldest path and adds that to the
rollup's `tracts_dropped`. A failed publish puts the batch back and tries again.

Config: `MIRROR_TRACT_ENABLED` (default `true`), `MIRROR_TRACT_IDLE_SEC` (120),
`MIRROR_TRACT_SWEEP_SEC` (10), `MIRROR_TRACT_MAX_STEPS` (200),
`MIRROR_TRACT_BATCH_SEC` (60), `MIRROR_TRACT_MAX_PENDING` (2000). Table:
`services/orion-sql-db/manual_migration_mind_atlas_tract_v1.sql`.

---

## Quick start (copy/paste)

### Set your bus URL once
```bash
BUS=redis://100.92.216.81:6379/0
```

### Run the service
```bash
docker compose up -d orion-bus-mirror
docker logs -f orion-athena-bus-mirror   # the container; orion-bus-mirror is the compose service
```

### Prove it’s mirroring
Depending on configuration, look for one of these:

```bash
redis-cli -u "$BUS" PSUBSCRIBE "orion:mirror:*"
# or (single aggregated debug stream)
redis-cli -u "$BUS" SUBSCRIBE "orion:debug:mirror"
```

---

## What it does
- Subscribes to configured patterns (e.g., `orion:pad:*`, `orion:spark:*`)
- Forwards messages to a mirror destination
  - same bus (debug channels)
  - another bus
  - files (recording)

This is how you capture “what actually happened” without changing upstream services.

---

## How to use it (practically)

### Use case A — Debug stream for humans
1) Configure a narrow pattern set (avoid `orion:*`)
2) Mirror into `orion:debug:mirror`
3) Watch that one channel

### Use case B — Capture a session for replay
1) Mirror into file recording
2) Re-run a downstream service against recorded envelopes (future stub)

---

## Recommended patterns (do NOT mirror the entire bus)
Use a lens tied to what you’re debugging:

- Health lens: `orion:equilibrium:*`, `orion:event:equilibrium:*`
- Perception lens: `orion:pad:*`, `orion:vision:*`
- Cognition lens: `orion:cortex:*`, `orion:spark:*`

---

## Preferred workflow (no channel memorization)
Use container logs as the first-line tool:

```bash
docker compose up -d orion-bus-mirror
docker logs -f orion-athena-bus-mirror   # the container; orion-bus-mirror is the compose service
```

The mirror should log:
- subscribed patterns
- mirror target
- message counts/rates

---

## Future stubs we should add
- `GET /healthz`, `/readyz`, `/stats` — `/stats` is now partially answerable by querying
  the bus synaptic graph directly (see above) once `MIRROR_GRAPH_ENABLED=true`; an HTTP
  surface over that query is still a stub.
- `MIRROR_SAMPLE_RATE` for high-volume streams (still relevant to the SQLite path)
- A “replay mode” that reads recorded envelopes and republishes them at controlled speed
- Standard bus summary logging flags (`ORION_LOG_BUS_IN/OUT`)

---

## Common failure modes
- Pattern too broad → overload
- Mirror publishes to channels not in the Titanium channel catalog → enforcement error
- Destination bus unreachable → retry/backoff needed
