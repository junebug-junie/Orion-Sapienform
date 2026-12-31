# orion-substrate-runtime

Event-native substrate worker for the biometrics closed loop:

```text
grammar_events (orion-biometrics) → node biometrics projection
  → biometrics_pressure organ → pressure reducer → active pressure projection

grammar_events (orion-cortex-exec, cortex.exec:*) → execution trajectory projection
  → execution_trajectory_reducer → StateDeltaV1(target_kind=execution_run)
  → substrate_reduction_receipts → orion-field-digester

grammar_events (orion-bus, bus.transport:*) → transport bus projection
  → transport_bus_reducer → StateDeltaV1(target_kind=transport_bus)
  → substrate_reduction_receipts → orion-field-digester (when ENABLE_TRANSPORT_FIELD_DIGESTION=true)

grammar_events (orion-cortex-orch, orch.route:*) → route arbitration projection
  → route_grammar_reducer → StateDeltaV1(target_kind=route_arbitration_run)
  → substrate_reduction_receipts
  (default on: PUBLISH_CORTEX_ORCH_GRAMMAR=true on orion-cortex-orch AND
  ENABLE_ROUTE_GRAMMAR_REDUCER=true here, both true by default now.
  manual_migration_route_substrate_loop.sql must be applied first.)

grammar_events (orion-llm-gateway, llm_gateway.inference:*) → llm inference projection
  → llm_inference_reducer → StateDeltaV1(target_kind=llm_inference_node), one per serving node
  → substrate_reduction_receipts → orion-field-digester (when ENABLE_LLM_INFERENCE_FIELD_DIGESTION=true)
  (default off: LLM_GATEWAY_GRAMMAR_ENABLED on the gateway, ENABLE_LLM_INFERENCE_REDUCER
  here. manual_migration_llm_inference_substrate_loop.sql must be applied first.)

orion:rpc_health:snapshot (every service's shared bus client, every 30 s)
  → RPC delivery bridge (orion/substrate/rpc_delivery.py): rolling 10 min per-hop
    success/timeout counts, worst bus hop's timeouts / max(calls, 10), hops with
    2+ timeouts only
  → StateDeltaV1(target_kind=rpc_delivery) on node:substrate.rpc_delivery, every 30 s
  → substrate_reduction_receipts → orion-field-digester (when ENABLE_RPC_DELIVERY_FIELD_DIGESTION=true)
  → capability:transport reliability_pressure
  (SUBSTRATE_RPC_DELIVERY_BRIDGE_ENABLED, default off in code, on in .env_example.
  No migration: pub/sub listener + receipts only. Nothing is written when no bus
  RPC call happened in the window. Evidence: evals/run_rpc_delivery_eval.py.)

grammar_events (orion-sql-writer, sql_writer.storage:*) → storage write projection
  → storage_write_reducer: rolling 600 s (event time) of the writer's per-family
    write outcomes, worst family's failed / max(attempted, 10), 2+ failures only
  → StateDeltaV1(target_kind=storage_write) on node:substrate.storage_write, one per writer window
  → substrate_reduction_receipts → orion-field-digester (when ENABLE_STORAGE_WRITE_FIELD_DIGESTION=true)
  → capability:storage reliability_pressure
  (SQL_WRITER_WRITE_HEALTH_ENABLED on the writer, ENABLE_STORAGE_WRITE_REDUCER here;
  both off in code, on in .env_example. manual_migration_storage_write_substrate_loop.sql
  must be applied first. No hint is written when nothing was attempted in the span.
  Evidence: services/orion-sql-writer/evals/storage_write_replay.py.)
```

## Setup

```bash
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_biometrics_substrate_loop.sql
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_execution_substrate_loop.sql
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_transport_substrate_loop.sql
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_route_substrate_loop.sql
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_substrate_reducer_quarantine_v1.sql
# Self-observability v2 (coalition dwell log + endogenous curiosity candidates):
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_coalition_dwell_v1.sql
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_endogenous_curiosity_candidates_v1.sql
# System One / Kev shadow appraisal (behavior-inert):
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_system_one_appraisal_v1.sql
cp services/orion-substrate-runtime/.env_example services/orion-substrate-runtime/.env
python scripts/sync_local_env_from_example.py orion-substrate-runtime
```

`POSTGRES_URI` must reach the **conjourney** database (`orion-athena-sql-db:5432`). A stale `orion:orion@postgres:5432/orion` DSN breaks `/grammar/truth` and all reducers.

Set `ENABLE_EXECUTION_TRAJECTORY_REDUCER=true` after cortex-exec grammar publish is enabled (`PUBLISH_CORTEX_EXEC_GRAMMAR=true` on orion-cortex-exec). Checked-in `.env_example` default is `true`.

Set `ENABLE_TRANSPORT_BUS_REDUCER=true` after orion-bus transport traces are publishing (`PUBLISH_ORION_BUS_GRAMMAR=true`). Checked-in `.env_example` default is `true`.

`ENABLE_ROUTE_GRAMMAR_REDUCER` and orch's `PUBLISH_CORTEX_ORCH_GRAMMAR` both default `true` now (graduated out of shadow mode, matching the `chat_grammar`/`execution_trajectory` precedent in commit `044d5318`). **`manual_migration_route_substrate_loop.sql` must be applied before this reducer can write** -- it will error on every tick against a fresh DB until `substrate_route_arbitration_projection` exists. Projection (`active_route_arbitration`) is capped the same way `active_execution_trajectory` is (`ROUTE_ARBITRATION_MAX_RUNS=2000`, `ROUTE_ARBITRATION_MAX_AGE_SEC=86400`, LRU by `last_updated_at`) -- not settings-configurable yet, unlike execution's cap; revisit if this lane needs a different cap once it's run at real volume.

## Answers to Orion's asks -> substrate entity

Walkway camera idea 3 (`docs/superpowers/specs/2026-09-22-walkway-camera-busy-world-design.md`). `app/ask_answered_listener.py` subscribes to `orion:ask:answered` (`CHANNEL_ASK_ANSWERED`, toggle `ENABLE_ASK_ANSWERED_LISTENER`, default on). When Juniper answers an ask with `source_kind='vision_individual'`, it writes one `EntityNodeV1` into the worker's substrate graph store through `SubstrateGraphMaterializer` (same path topic-foundry ingestion uses):

- `label` = her answer; `entity_type` from `vision_individual.kind` (person / animal / vehicle, else the detector class, else `unknown` if the row cannot be read); `provenance.source_kind='vision_individual'`, `authority='user_asserted'`, individual id in `evidence_refs` and `metadata.individual_id`.
- One node per individual (`node_id` derived from `individual_id`, `subject_ref=vision_individual:<id>`), so two individuals named "Bob" stay two nodes, and a later rename updates the label and keeps the old name in `aliases`.
- Dismissals and other `source_kind`s are ignored. `vision_individual.label` itself is set by `orion-sql-writer` from the `orion_ask` row, not here.

Known gap: this is plain pub/sub. If the Hub's publish fails or this service is down when Juniper answers, the `orion_ask` row is still answered (and sql-writer still labels the individual) but no entity node is written, and nothing replays it yet.

Log line to look for: `ask_answered entity_created ask_id=... individual_id=... node_id=entity:vision_individual:...`.

### A sighting refreshes the named cluster (2026-11-03)

Design: `docs/superpowers/specs/2026-11-03-person-graph-sighting-refresh-design.md`. Before this, every named cluster node held the value of its first tick (0.625) forever, because it had no decay half-life, and its `observed_at` was the naming time, not the time the person was last seen.

- Every 10 minutes the person-graph pass (`app/person_graph_loop.py`, `_refresh_sightings`) reads each linked, non-copied cluster's `vision_individual.last_seen_at` (orion-sql-writer updates it on every matched crop). It moves the cluster node's `observed_at` forward to that time and gives the node a 6 h half-life (`SIGHTING_HALF_LIFE_SECONDS` in `orion/substrate/adapters/vision_individual.py`). New walkway day nodes get the same half-life.
- Every other typed named cluster (linked as a belonging, linked to a `not_a_person` row, or not linked) gets the half-life only (`half_lives_set=N` in the trace), so its frozen birth value can rest. Its `observed_at` does not move.
- The pass never writes activation. The substrate tick seeds the node from the fresh `observed_at`: a sighting reads about 0.55, about 0.27 six hours later, and goes dormant (< 0.08) about 18 h later.
- A rename is not a sighting: renaming keeps `observed_at` and moves only `label_set_at`, and rename writes skip the tick-owned activation fields.
- Walkway day nodes stop reading a flat 0.3, but they do not light up with a sighting either. The tick decays propagated input by the day node's own age, and its `observed_at` is the start of the day, so its echo is small (about 0.04). The cluster carries the "seen recently" signal; the day node is not separate evidence.
- The rename guard now compares Postgres `labeled_at` with the node's `label_set_at` (when its name was set), not with `observed_at`. The first refresh copies the old `observed_at` into `label_set_at`. It is a native Falkor property on entity nodes.
- Person nodes, attention and `node:substrate.perception_walkway` do not change.
- Trace: `person_graph synced ... sightings_refreshed=N`. A pass with no new sighting writes nothing (`sightings_refreshed=0`).
- Kill switch: `PERSON_SIGHTING_REFRESH_ENABLED=false` (default true). Nodes then fade to rest within a day.
- Eval: `python services/orion-substrate-runtime/evals/run_person_sighting_replay_eval.py` replays 14 days of walkway hour rollups (read-only) through the real dynamics engine and fails if one person holds more than 25% of the active person-hours.

## Bus listener liveness on `/health`

Every bus listener runs through `orion.core.bus.resilience.run_subscription`, which resubscribes after a Redis drop and records its state. `GET /health` reports it:

- `listeners_ok`: false if any listener is not subscribed right now (backing off after a failure, or stopped).
- `listeners_down`: names of those listeners.
- `listeners[]`: per listener `channel`, `subscribed`, `messages_total`, `failures_total`, `last_failure`, and `last_subscribed_age_sec` / `last_message_age_sec` / `last_failure_age_sec`. A quiet channel is not down; `last_message_age_sec` only says when traffic last came.

`ok`/`status` are degraded when either the grammar truth or the listeners are. `HealthMonitor` also raises a critical `substrate_listeners_down` attention card when a listener is still down after its recheck delay, so a listener that cannot reconnect pages instead of only showing on a curl. Before 2026-10-20 a listener that died left `/health` unchanged while chat lost finalize appraisal.

`subscribed` means the subscription is open, not that messages are being processed: a hung handler still reads subscribed. A listener stopped on purpose at runtime stays listed as down.

## Graph loop liveness on `/health`

The attention contest and the dynamics tick once stopped for 41 hours while `/health` said ok (issue #5004). `GET /health` now reports both:

- `graph_loops_ok`: false if either loop is stalled. It counts toward `ok`/`status`.
- `graph_loops.attention_contest` / `graph_loops.dynamics` (only loops that are switched on): `stalled`, `last_progress_age_sec`, `stalled_after_sec`, `last_tick_sec` (how long the last tick took) and `stuck_threads`.

Progress means real output: a stored contest row, or a dynamics tick that completed. A tick that returned but failed, whose row was refused, or that ran on an old graph copy because the FalkorDB read failed, is not progress. Stalled means no progress for twice the tick limit plus the loop interval: about 30 min for the contest, 60 min for dynamics. `HealthMonitor` then raises a critical `substrate_graph_loop_stalled:<loop>` attention card at its next check (every 15 min) and a recovery note later. The card's stored `context` (`notify_requests`) carries `loop`, `last_progress_age_sec`, `stalled_after_sec`, `last_tick_sec` and `stuck_threads`. A contest round whose graph read failed writes no row to `substrate_attention_broadcast_log` (it logs `substrate_attention_broadcast_history_skipped`), so a FalkorDB outage shows there as a gap. The single current row is still updated.

## Health monitoring -> hub pending-attention box

`GET /grammar/truth`'s `degraded`/`degraded_reasons` used to be manual-curl-only. `app/health_monitor.py::HealthMonitor` (mirrors `orion-self-state-runtime`'s pattern) polls it every `SUBSTRATE_RUNTIME_HEALTH_CHECK_INTERVAL_SEC` (default `900.0`) and fires an `orion-notify` attention request -- which surfaces as a card in orion-hub's pending-attention UI -- on a healthy->unhealthy transition only (not every tick), plus a recovery note on the way back. Requires `NOTIFY_BASE_URL` (default `http://orion-athena-notify:7140`) to actually reach `orion-notify`; fails open (logs and retries next tick) if unreachable.

On a *fresh* unhealthy transition (no orion-notify alert already open for it), the monitor waits `SUBSTRATE_RUNTIME_HEALTH_RECHECK_DELAY_SEC` (default `15.0`) and rechecks once before paging. This exists because a single degraded `/grammar/truth` observation can be a self-healing blip. The recheck confirms the condition is still true before escalating; a genuinely sustained incident is still unhealthy 15s later and pages exactly as before.

**Corrected 2026-07-31.** This paragraph used to explain the motivating incident as `reducer_cursor_commit_failing:biometrics_grammar_consumer` being "set by one cursor-advance write losing a race with transient Postgres load". That story was wrong, and it survived two investigations because it sounded plausible. Nothing lost a race: `classify()` returned `cursor_commit_failing` for **any** `last_success_at > last_cursor_advance_at`, which is true on every healthy batch for as long as the tick's post-success writes take. Measured live on a fully healthy runtime (`last_error_at=None` on every sample): execution_trajectory and transport_bus ~22%, biometrics ~17%, route ~9% of observations. The alert fired three times (2026-07-13 twice, 2026-07-31 once) and "self-resolved with no reproducing evidence" each time because there was nothing to reproduce. The predicate now additionally requires a recorded error inside `CURSOR_COMMIT_ERROR_GRACE_SEC`; see `app/reducer_health.py::classify`. The recheck debounce is still worth having, but it was mitigating a broken detector, not a flaky database.

## Run

```bash
cd services/orion-substrate-runtime
docker compose up --build
```

Health: `GET http://localhost:8115/health`

Also publishes a separate, bus-native `SystemHealthV1` heartbeat to `orion:system:health` every
`HEARTBEAT_INTERVAL_SEC` (default 10s) -- independent of the HTTP `/health` route above and of
`worker.bus` (the worker's own reducer/listener bus connection).

## Idempotent committed deltas

`ReductionReceiptV1.receipt_id` and `StateDeltaV1.delta_id` are derived from reducer inputs via `orion.substrate.ids` so replay/retry does not mint duplicate committed identities. Postgres inserts use `ON CONFLICT (receipt_id) DO NOTHING`.

Pressure receipts also include `emission_id` in the receipt preimage (organ still mints a fresh `emission_id` per invocation). Field digester dedupe should key on **`delta_id`** (event-scoped), not `receipt_id`, when comparing across emissions.

Hub debug (node-scoped lineage):

- `GET /api/substrate/biometrics-node/{node_id}/latest`
- `GET /api/substrate/receipts/{receipt_id}`

### Projection debug reads (this service, internal)

Same response contract on all four: `{"ok": false, "reason": "no_projection"}` if the reducer hasn't written yet, `{"ok": true, "projection": {...}}` otherwise.

- `GET /projections/execution_trajectory` — `active_execution_trajectory`
- `GET /projections/chat_session` — `active_chat_session`
- `GET /projections/route_arbitration` — `active_route_arbitration`
- `GET /projections/system_one_appraisal` — latest `SystemOneAppraisalFrameV1` shadow frame

## Grammar production observe

Truth: `GET http://localhost:8115/grammar/truth`

Includes per-reducer health (`reducer_health_by_name`), pending backlog, and stream lag
(cursor vs latest grammar event). Execution and transport reducers run on independent poll
loops with configurable batch limits so transport catch-up is not starved by biometrics.

Post-deploy smoke (from repo root):

```bash
./scripts/grammar_production_truth.sh
```

### Cursor recovery (internal operator endpoint)

**Not exposed via hub/Caddy.** Requires `SUBSTRATE_CURSOR_RESET_OPERATOR_TOKEN` and header `X-Orion-Operator-Token`.

See also: [docs/grammar_production_observe_deploy.md](../../docs/grammar_production_observe_deploy.md)

```bash
# Replay from earliest matching grammar event
curl -X POST -H "X-Orion-Operator-Token: $SUBSTRATE_CURSOR_RESET_OPERATOR_TOKEN" \
  'http://127.0.0.1:8115/grammar/cursor/reset?cursor_name=biometrics_grammar_consumer&mode=earliest'

# Jump to newest row (operator acknowledges skip; marks /grammar/truth degraded)
curl -X POST -H "X-Orion-Operator-Token: $SUBSTRATE_CURSOR_RESET_OPERATOR_TOKEN" \
  'http://127.0.0.1:8115/grammar/cursor/reset?cursor_name=biometrics_grammar_consumer&mode=tail'

# Set cursor to last event at/before a timestamp (timezone-aware ISO required)
curl -X POST -H "X-Orion-Operator-Token: $SUBSTRATE_CURSOR_RESET_OPERATOR_TOKEN" \
  'http://127.0.0.1:8115/grammar/cursor/reset?cursor_name=biometrics_grammar_consumer&mode=timestamp&at=2026-06-01T00:00:00Z'
```

Known cursors: `biometrics_grammar_consumer`, `execution_grammar_reducer`, `transport_grammar_reducer`, `route_grammar_consumer`, `llm_inference_grammar_reducer`.

### Poison quarantine acknowledgement (internal operator endpoint)

When a reducer quarantines a poison event, `/grammar/truth` stays **degraded** with
`reducer_quarantine_present:<cursor_name>` until an operator acknowledges the quarantine.
Quarantine state is durable in Postgres (`substrate_reducer_quarantine`); acknowledgement
sets `acknowledged_at` but preserves the audit row.

```bash
# Acknowledge a single quarantined event
curl -X POST -H "X-Orion-Operator-Token: $SUBSTRATE_CURSOR_RESET_OPERATOR_TOKEN" \
  'http://127.0.0.1:8115/grammar/quarantine/ack?cursor_name=transport_grammar_reducer&event_id=gev_x'

# Acknowledge all unacked quarantine for a cursor
curl -X POST -H "X-Orion-Operator-Token: $SUBSTRATE_CURSOR_RESET_OPERATOR_TOKEN" \
  'http://127.0.0.1:8115/grammar/quarantine/ack?cursor_name=transport_grammar_reducer&ack_all=true'
```

Accepted-pressure reducer output publishes to `orion:grammar:accepted-pressure` (not canonical `orion:grammar:event`).

## Dynamics tick (rung-1 pacemaker)

`SUBSTRATE_WRITE_PREDICTION_ERROR_NODES=true` writes execution/transport/biometrics
prediction-error values onto durable substrate graph nodes (`metadata['prediction_error']`),
but by itself
nothing ever reads them back — the seeded surprise just sits inert on the node. Set
`SUBSTRATE_DYNAMICS_TICK_ENABLED=true` to run a periodic, bounded, fail-open
`SubstrateDynamicsEngine.tick()` against the same shared substrate graph store, which
seeds and propagates activation pressure from those `prediction_error` values.

- `SUBSTRATE_DYNAMICS_TICK_ENABLED` (default `true` since 2026-10-06; it is the sole activation-decay writer): enable the tick loop.
- `SUBSTRATE_DYNAMICS_TICK_INTERVAL_SEC` (default `30.0`): tick cadence. Deliberately slower
  than `GRAMMAR_POLL_INTERVAL_SEC` because each tick issues a bounded but real query
  (`snapshot()`, `limit_nodes=500`) against the configured store backend, not an in-memory read.
- **When a call hangs** (issue #5004: one hung graph read stopped this tick and the attention
  contest for 41 hours). Three limits, outermost last. One FalkorDB read gives up after
  `SUBSTRATE_FALKOR_SOCKET_TIMEOUT_SEC` (30 s), one connect after
  `SUBSTRATE_FALKOR_CONNECT_TIMEOUT_SEC` (5 s); the tick then runs on the last good graph copy and
  `falkor_substrate_hydrate_failed` is logged. A whole tick is abandoned after
  `SUBSTRATE_DYNAMICS_TICK_TIMEOUT_SEC` (1800 s) or, for the contest,
  `ORION_ATTENTION_BROADCAST_TICK_TIMEOUT_SEC` (900 s): the log says `*_tick_timed_out` and the next
  tick runs. An abandoned tick that wakes up later starts no new write
  (`substrate_dynamics_tick_stopped_early` for dynamics); a write already under way can still finish.
  The stored contest row never goes back to an older one (`substrate_projection_older_write_skipped`;
  many of these in a row mean the stored row is dated in the future, after a clock jump). After
  three abandoned ticks of one loop are still hung, new ones wait (`*_tick_skipped`); a restart of
  the loop does not reset that count. A loop that exits while the service is up is started again
  after 5 s (`*_loop_exited`). The `*_tick_timed_out` line carries the stack of the hung thread and
  of every other busy thread, because the hung one may only be waiting for a lock. A loop that
  stops producing output pages: see "Graph loop liveness" below. Code: `app/loop_guard.py`.
- `SUBSTRATE_DYNAMICS_DECAY_MODE` (default `since_last`): how the tick decays a node's stored
  activation. `since_last` decays it only by the time since its last decay, recorded on the
  node as `activation_decayed_at` (durable Falkor property, decoded into `metadata`), falling
  back to `observed_at` when absent; a node re-observed later than the stamp decays from the
  newer `observed_at`. Fresh input (seed + propagation) is still decayed by full age, which is a
  closed form, not a compound. `legacy` is the pre-2026-10-06 behavior: the already-decayed
  stored value is decayed again by full age every tick, so loss compounds (~2.2% per 30 s tick
  for a concept 23 h past `observed_at` on the default 30-day half-life). Rollback only. This tick
  is the only decay writer: the Hub's decay scheduler was removed 2026-10-06, because two processes
  decaying the same nodes from their own caches landed writes out of order (stamp stepping back,
  activation ticking up). A write that doesn't carry the stamp (e.g.
  concept_induction's re-save, the seed loader) is stamped with its own `observed_at` by
  `FalkorSubstrateStore.upsert_node`, so its value decays by real age once instead of being
  held fresh. Expect one visible drop per node on the first tick after deploy (no stamp yet,
  so it decays by full age once), then a smooth curve. Known gap: `reconcile.merge_node` keeps
  the existing stamp when an incoming record with an older `observed_at` wins the activation
  max, so a replayed record's value is treated as fresh as of that stamp (under-decay, not
  compounding).
- `SUBSTRATE_DYNAMICS_PROPAGATION_DECAY_MODE` (default `source`, 2026-11-03): how activation
  that arrives through an edge is decayed. `source`: a neighbour's activation is propagated as
  it stands this tick (its seed decayed by its own age, its stored value decayed since its last
  decay) and is not decayed again by the receiving node's age, so an old node reached by a fresh
  neighbour hears it (a walkway day node, observed at the day's start, now reads about cluster
  x 0.6 x 0.8 after a sighting instead of ~0.04, and fades with the cluster). A neighbour with no half-life carries no decay,
  so the first decaying node it reaches still decays it by that node's age -- otherwise the
  never-decaying topic-foundry evidence would pin ~700 old concepts at ~0.3 forever (measured
  on the live graph, `scripts/replay_substrate_propagation_decay.py`). The same old rule applies
  when the receiver decays more slowly than the signal (a 6 h hub feeding a 30-day concept): the
  tick persists the echo into the receiver's stored value, which then fades on the receiver's
  clock, so taking it as is would hold it for weeks after the hub went quiet. `receiver_age` is the old
  double decay; rollback only. Ignored when `SUBSTRATE_DYNAMICS_DECAY_MODE=legacy`.

Only meaningful once `SUBSTRATE_WRITE_PREDICTION_ERROR_NODES=true` and
`SUBSTRATE_STORE_BACKEND=sparql` (Fuseki) are set — with the in-memory default store the
prediction-error nodes are process-local and this tick has nothing durable to consume.

**Write guard:** `SubstrateDynamicsEngine.tick()` (`orion/substrate/dynamics.py`) only calls
`store.upsert_node()` for a node when its activation crossed the existing `1e-6` change
threshold, its dormancy state flipped, or its pressure actually moved — not unconditionally
for every node on every tick. On the SPARQL backend each `upsert_node()` is a full
DELETE+INSERT transaction; with the tick's default 30s cadence, writing every node
regardless of change was found (2026-07-16) driving ~2.5 SPARQL updates/sec against Fuseki
sustained (78 substrate nodes / 30s), which is indistinguishable from real data growth on
disk until the next `tdbcompact` and was a material contributor to `orion-rdf-store` running
out of compaction headroom. If you add new per-node fields to the tick, route their writes
through this same changed-gate rather than bypassing it.

Gotcha the guard exposed: `recency_score` decays every tick regardless of whether activation
changed, so a node whose activation has ratcheted to a peak (common — `decay_half_life_seconds`
defaults to `None`, i.e. no time-based decay) can go indefinitely without a real write once the
guard skips it. The dormancy check in the same loop must read *this tick's* freshly computed
recency (`activations[f"{node_id}:recency"]`), not `node.signals.activation.recency_score` off
the top-of-tick store snapshot — otherwise a node can never cross into dormant via pure recency
decay once persistence stops, since the stale stored value never moves. Fixed in the same patch
that added the guard; if you touch this loop again, keep the dormancy decision reading fresh
recency even though the stored copy may lag.

## System One / Kev appraisal

`orion/substrate/system_one_appraisal.py` is a provider-neutral System One reducer that currently
speaks Kev's TypeSafe-compatible `POST /v1/systemone` API. It rides the existing attention-broadcast
tick; there is no new timer or graph. The typed frame is published on
`orion:system_one:appraisal`; the grammar projection on `orion:grammar:event` remains the causal
shadow. The Kev process is `services/orion-kev`, deployed on circe (GPU 3) and reached at
`http://100.112.254.99:8009`.

Inputs are deliberately bounded existing artifacts:

- `AttentionBroadcastProjectionV1` from this service's current workspace competition;
- the latest `FieldAttentionFrameV1`, only when it is fresher than
  `SUBSTRATE_SYSTEM_ONE_FIELD_FRAME_MAX_AGE_SEC`.

The question set (`orion.system_one.shadow.v1`) asks four three-level score questions:
`reverie_fit`, `curiosity_pull`, `deliberation_need`, and `attention_interrupt`. The full
probability surface from Kev is persisted; the expected 0..2 score is **not** silently normalized
into a 0..1 behavioral propensity. Questions are promoted independently:

| Question | Status |
|----------|--------|
| `curiosity_pull` | **Live** endogenous curiosity admission gate (unique level-0 = skip evaluator **only if** `gate_json` lineage persists; levels 1 and 2, and exact max-ties involving them, admit). Levels 1 and 2 have the same admission effect. Level-0 still persists seeds for Hub readers. |
| `reverie_fit` | Observational (initial live window was argmax-0 dominated; no honest discretionary reverie seam) |
| `attention_interrupt` | Observational (post-broadcast feedback loop risk) |
| `deliberation_need` | Observational (not task-scoped) |

```text
attention broadcast + fresh field attention
        -> Kev / System One reducer
        -> SystemOneAppraisalFrameV1
        -> substrate_system_one_appraisal
        -> GrammarProjectionV1(projection_type=system_one_shadow_appraisal)
        -> bus orion:system_one:appraisal
        -> (curiosity only) endogenous_curiosity admission gate
        -> FrontierCuriosityEvaluator when admitted / fallback
```

No `StateDeltaV1` is emitted. Hard curiosity/governance/budget gates still win. Missing or stale
System One frames fail open to legacy evaluator-on-seeds behavior. Immediate rollback:

```bash
SUBSTRATE_SYSTEM_ONE_CURIOSITY_GATE_KILL_SWITCH=true
```

Default is live (`false`). Endogenous curiosity kill switch remains superior authority.

### Curiosity seeds carry accepted reading links (2026-10-10)

Two additions to the endogenous curiosity tick, both after the frontier decision or
outside its ranking (design: `docs/plans/substrate/2026-10-10-curiosity-seed-neighborhood-design.md`):

- **Neighborhood attach** (`ORION_ENDOGENOUS_CURIOSITY_SEED_NEIGHBORHOOD_ENABLED=true`):
  every stored seed gets the accepted-claim links touching its focal nodes
  (`focal_edge_refs` internal, `boundary_edge_refs`, `neighbor_node_refs`,
  `projection_endpoint_node_refs`; budgets 12/16/16; legacy unreviewed edges dropped).
  Keys are omitted when empty. Receipt per tick in `gate_json->'neighborhood'`.
- **Link-accepted seeds** (`ORION_ENDOGENOUS_CURIOSITY_LINK_SEEDS_ENABLED=true`,
  `..._LINK_SEED_CAP=2`, `..._LINK_SEED_LOOKBACK_HOURS=168`): an accepted, applied
  reading claim (`substrate_graph_journal`, proposal actor `world_pulse_read_stage2`)
  mints one unscored seed (strength 0.0, note `source:reading_link_accepted`) on its
  two endpoints, once per assertion revision, stored in addition to the scored seeds.
  Receipt in `gate_json->'link_seeds'`.

**Deploy order:** cortex-exec (and Hub, for the new self-question) before
substrate-runtime. cortex-exec's chat stance validates stored seeds with an
`extra="forbid"` model; an older build drops seeds that carry the new keys.

Proving SQL (empty until a reading claim is accepted):

```sql
select c.generated_at, s->'focal_node_refs', s->'focal_edge_refs', s->'projection_endpoint_node_refs'
from substrate_endogenous_curiosity_candidates c, jsonb_array_elements(c.candidates_json) s
where s->'notes' ? 'source:reading_link_accepted'
  and jsonb_array_length(coalesce(s->'focal_edge_refs','[]')) > 0
order by c.generated_at desc limit 10;
```

```bash
# bring up Kev ON CIRCE (GPU Docker; survives reboot via restart: unless-stopped)
scripts/safe_docker_build.sh orion-kev up -d --build

SUBSTRATE_SYSTEM_ONE_APPRAISAL_ENABLED=true
SUBSTRATE_SYSTEM_ONE_BASE_URL=http://100.112.254.99:8009
SUBSTRATE_SYSTEM_ONE_MODEL=kev-latest
```

The endpoint may be local Kev (`services/orion-kev`) or another TypeSafe-System-One-compatible
provider. The bounded state excludes raw chat bodies and raw graph snapshots, but it does include
derived attention summaries that may originate from private conversation; pointing the URL at a
hosted provider is therefore an explicit privacy-boundary change.

Apply the additive gate lineage column once:

```bash
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_endogenous_curiosity_gate_json_v1.sql
```

Post-deploy checks:

```bash
python scripts/smoke_system_one_appraisal.py
python scripts/analysis/eval_system_one_appraisal.py --hours 24
```

The evaluator reports variance/saturation/confidence/level distributions only; it does not invent
behavior thresholds. See
`docs/superpowers/specs/2026-09-23-system-one-substrate-appraisal-shadow-design.md` for the
promotion gate and failure model.

## Forecast surprise nodes (2026-11-11, default on)

`node:prediction.room` (office temperature) and `node:prediction.body` (cabinet temperature): how
much the world is surprising Orion's own forecasts. Spec
`docs/superpowers/specs/2026-11-08-prediction-error-suite-rebuild-design.md` (build item 3).

- Listens on `orion:prediction:surprise` (`prediction.surprise.v1` from orion-prediction: one per
  scored 5/15-min forecast that passed the producer's issue-time gate).
- Folds each node's last 30 min of independent outcomes (`orion/substrate/prediction_surprise.py`):
  one outcome per target bucket (shortest horizon), summed excess surprise over its calm spread
  (a z-score, the spread set by theory), stored as `clip(z / 3, 0, 1)` through
  `_write_prediction_error_node`. Rest point 0 (exact 0 56-58 % of writes in a 72 h live replay).
- Not read (on purpose, for now) by equilibrium's self-signal episode gate / outcome rollup or
  Hub's attention-organ history route: those still list `node:substrate.*` only. Widen them once
  a week of live rows shows the nodes behave.
- Written only on an accepted outcome. No outcomes = no writes: the node ages and every reader
  (attention, self-readings, curiosity staleness decay) treats it as stale, never calm. FalkorDB
  node only (no field receipt), so the field digester's decay never touches it.
- Recorded in `substrate_node_prediction_error_history` (the history recorder covers
  `node:prediction.*` as well as `node:substrate.*`); glossary `value_kind: surprise_excess`, a
  measurement kind for attention, curiosity and self-readings.
- `/health` `prediction_surprise`: per-node window (mean excess, value, n) and verdict counters.
- Kill switch `SUBSTRATE_PREDICTION_SURPRISE_NODES_ENABLED` (producer: `PREDICTION_SURPRISE_EVENTS_ENABLED`).

## Chat-turn surprise node (2026-11-13, default on)

`node:prediction.chat_turn`: how much Orion's recent chat turns surprised Orion's own stance bets
about them. It replaces `node:substrate.chat` (retired the same day, PE suite rebuild step 6: an
EWMA z of the change in two chat pressure hints, not a forecast).

- Listens on `orion:prediction:turn_surprise` (`prediction.turn_surprise.v1` from orion-prediction:
  one per settled chat turn; `services/orion-prediction/app/turn_surprise.py`).
- Folds the turns settled in the last 30 min (`orion/substrate/prediction_turn_surprise.py`):
  summed excess surprise over its calm variance (a z-score), stored as `clip(z / 3, 0, 1)` through
  `_write_prediction_error_node`. A turn that went the way the bets leaned reads z < 0, so the node
  rests at exactly 0 (85 % of 294 replayed turns, 79 % of node writes).
- No chat turn = no write: the node ages to stale (absent), never calm. FalkorDB node only.
- Not an Active-Inference domain (absent between chats by design), so the self-model confidence
  averages execution and biometrics only (execution only since 2026-11-18).
- `/health` `prediction_turn_surprise`; kill switch `SUBSTRATE_PREDICTION_TURN_SURPRISE_NODE_ENABLED`
  (producer: `PREDICTION_TURN_SURPRISE_EVENTS_ENABLED`).
- `_chat_tick` still reduces chat grammar into the chat projection (repair appraisal and
  `/projections/chat_session` read it); it no longer writes a prediction error.

## Family A joint surprise nodes (2026-11-18, default on)

`node:prediction.body_joint` and `node:prediction.room_joint`: how much Orion's body and the office
are surprising Orion's own forecast of every raw reading at once. They replace
`node:substrate.biometrics` (retired the same PR, #3575: the mean change of the machines' pressure
hints over a fixed 0.30 scale, not a forecast).

- Listens on `orion:prediction:joint_surprise` (`prediction.joint_surprise.v1` from orion-prediction,
  one per scored family A joint-group bucket with the adaptive p;
  `services/orion-prediction/app/family_a_live.py`). Groups (#3580): body = machines, cabinet,
  closet, AC, office temp; room = office eCO2, PM2.5, lux, humidity (sound after #3581).
- Folds the last 30 min of independent outcomes per group
  (`orion/substrate/prediction_joint_surprise.py`): summed excess over its calm variance
  (Var of -ln p for a uniform conformal p, about 1.0), stored as `clip(z / 3, 0, 1)`. Coupled
  readings already count once upstream (whitened by the group's residual covariance).
- `node:prediction.room_joint` is a WORLD source (`_WORLD_NODE_IDS`): it can author a goal through
  the attended-world rule, reads absent in world-first after 600 s without a write, and the
  body-only gates and self-readings skip it. `node:prediction.body_joint` is a body signal.
- No events = no writes: both nodes age to stale (absent), never calm. FalkorDB node only.
- `/health` `prediction_joint_surprise` (counters, window, top reading); kill switch
  `SUBSTRATE_PREDICTION_JOINT_SURPRISE_NODES_ENABLED` (producer:
  `PREDICTION_JOINT_SURPRISE_EVENTS_ENABLED`).
- **Street rhythm surprise** (2026-11-25, `orion/substrate/prediction_street_rhythm.py`): subscribes to
  `orion:prediction:street_rhythm_surprise` and folds the walkway rhythm forecasts scored in the last
  30 min into `node:prediction.street_rhythm`, as `clip(z / 3, 0, 1)` of their summed excess over its calm
  spread. It writes once per accepted outcome (about 30 a day); a republished outcome is a duplicate and writes nothing; no outcome means the node ages to absent, never
  calm. It is a WORLD node (absent in world-first after 600 s). It ships in SHADOW
  (`orion/schemas/attention_candidate.py` `STREET_RHYTHM_SHADOW = True`): it is written, recorded in the
  history table and shown in `/health` `prediction_street_rhythm` (with `shadow: true`), but the
  attention contests and curiosity skip it. Going live is that one line, after
  `services/orion-prediction/evals/run_street_rhythm_calm_eval.py --days 7 --check` passes and #3917's
  calm-band table has an entry for it (about 200-250 rows a week sits right at the old 200-reading floor).
  Kill switch `SUBSTRATE_PREDICTION_STREET_RHYTHM_NODE_ENABLED` (producer:
  `PREDICTION_STREET_RHYTHM_EVENTS_ENABLED`).
- The biometrics tick still reduces biometrics grammar into the node projection, pressure organ
  and active pressure; it no longer writes a prediction error (`BIOMETRICS_SILENT_NODE_*` removed
  with it).

## Prediction-error magnitude history (2026-10-02, default on)

Spec: `docs/superpowers/specs/2026-10-02-reverie-prediction-error-magnitude-proposal.md` (step 1).

When `SUBSTRATE_PE_HISTORY_ENABLED=true`, every attention-broadcast tick:

1. Reads `prediction_error` and `temporal.observed_at` from every `node:substrate.*`
   node in the graph snapshot it already took.
2. Writes a row to `substrate_node_prediction_error_history` only when that node's
   `observed_at` moved since the last recorded sample. A stale node adds nothing.
   The in-memory 7-day window is seeded once from Postgres at the first tick.
3. Prunes rows older than `SUBSTRATE_PE_HISTORY_RETENTION_HOURS` (default 168), at most
   once an hour.
4. Computes `PredictionErrorMagnitudeV1` per node
   (`orion/substrate/prediction_error_magnitude.py`): the current value and its age,
   7-day and 24-hour p50/p90, `percentile_now` (the share of 7-day readings strictly
   below now), `median_1h` vs `median_prior_24h`, `trend`, and `band`. With fewer than
   200 readings, `band`/`trend` read `insufficient_history`.
   `ORION_REVERIE_PE_TREND_MIN_DELTA` (default 0.01) sets the floor on the
   rising/settling threshold.
5. Attaches the result to each substrate broadcast loop as `OpenLoopV1.magnitude`.
   This is descriptive only: it is never a ranking input. The broadcast log
   (`substrate_attention_broadcast_log.projection_json`) is the trace.

Fail-open throughout. A missing table or a write error logs
`substrate_pe_history_tick_failed` / `substrate_pe_history_write_failed`, and the
broadcast still runs with `magnitude=None`.

**Rollout order.** `OpenLoopV1` is `extra="forbid"`:

1. Apply `services/orion-sql-db/manual_migration_node_prediction_error_history_v1.sql`.
2. Rebuild `orion-thought` and `orion-hub`, which validate the broadcast
   (`orion-thought/app/broadcast_reader.py`, `bus_listener.py` via
   `StanceReactRequestV1`; `orion/hub/association.py`). The spec also names
   orion-attention-runtime, which was checked on 2026-10-02. It reads the
   projection with SQL jsonb paths and never validates it, and neither do
   proposal-runtime or feedback-runtime, so none of them need a rebuild.
3. Rebuild this service.
4. Only then set the flag.

## Signal history for alarms and camera scene change (2026-11-24, Patch 1, default on)

Design: `docs/superpowers/specs/2026-11-24-pe-retire-perception-and-alarms-design.md` (PR #3781).

Five nodes write into the prediction-error slot but are not forecast misses: the three alarms
(`node:substrate.cabinet`, `strain`, `street`) and the two camera scene-change scores
(`node:substrate.perception`, `perception_walkway`). Patch 1 gives them their own table,
`substrate_node_signal_history` (`kind` = `alarm` or `scene_change`;
`services/orion-sql-db/manual_migration_node_signal_history_v1.sql`).

When `SUBSTRATE_SIGNAL_HISTORY_ENABLED=true` (Patch 1; the flag was removed in Patch 3):

1. Every reading of those five nodes that the PE-history sampler records is also written to the
   new table (same node_id, observed_at, value). Strain's direct event row is copied too.
2. The new table is pruned with the PE table, at `SUBSTRATE_PE_HISTORY_RETENTION_HOURS`.
3. The PE-table writes do not change. Nothing reads the new table yet, so Orion's behavior does
   not change. (Patch 1 also added read-both helpers; #3831 removed them.)

The write fails open: without the migration it logs `substrate_signal_history_write_failed`.
`scripts/backfill_signal_history_from_pe.py` copies the last 7 days of the five nodes from the
PE table (dry run by default).

### Patch 2: the alarms leave the prediction-error slot (2026-11-24)

The cabinet, strain and street alarms are no longer prediction errors anywhere:

1. **Writer.** `_write_signal_node` writes the node's value to metadata `signal_value` with
   `signal_kind: alarm`, and no `prediction_error` key, so the first write after deploy clears the
   old key on the graph. `_write_prediction_error_node` refuses an alarm id (logs
   `substrate_prediction_error_write_refused_moved_node`), and the store drops any alarm row
   handed to the PE table (`substrate_pe_history_moved_node_refused`). The alarms' history rows
   (sampler and strain's event row) go to `substrate_node_signal_history` only, whatever
   `SUBSTRATE_SIGNAL_HISTORY_ENABLED` says; the flag now gates only the cameras' dual-write.
2. **Readers.** Every history reader (this service's seed, attention-runtime, equilibrium,
   thought's self-readings, the Hub node-history dig tool) reads
   `orion.prediction.signal_history_sql.HISTORY_WITH_MOVED_SOURCE_SQL`: PE rows for every other
   node, and a per-node read rule for the moved ones (`HISTORY_READ_MODE_BY_NODE_ID`). The alarms
   first read the signal table plus their old PE rows; once those aged out (0 rows, 2026-12-02),
   #3831 made them `signal_only`: every alarm row, no scale filter (alarm rows are scale `v1`).
   The strain restart seed reads `fetch_alarm_event_times` / `count_alarm_signal_history`.
3. **Meaning.** The glossary files the three under `channel: alarm`; world-first attention and
   self-readings look each node up under its own channel, so all three still compete as triggers.
4. **Fence.** `scripts/check_pe_alarm_readers.py` fails CI on any producer that writes
   `prediction_error` for an alarm id.

### Patch 3: the cameras become "camera scene change" (2026-11-24)

The two camera nodes (`node:substrate.perception`, `node:substrate.perception_walkway`) leave the
prediction-error slot too. Nothing about them forecasts anything; their value now says how
unusual the change in the camera's picture over the last 5 minutes is, relative to the last two
hours of the same camera, ranked against its own last 24 hours.

1. **Score** (`orion/substrate/scene_change.py`). Stage 1 ranks each frame's raw `1 - cos`
   against the same stream's frames in the last 2 h. Stage 2, every 30 s tick, takes the
   smallest stage-1 p over the trailing 5 min and ranks it against the node's own 5-min
   minima over the last 24 h (288 values, one every 5 min). Value = `max(0, -ln p2 - 1)`
   nats: exactly 0 on 63% of calm intervals, above 2.0 on 5%, at most `ln(289) - 1 = 4.67`.
   Until stage 1 holds 200 frames over 30 min and stage 2 holds 48 values (4 h) the node
   writes the `warming` placeholder. Stage 2 is saved in
   `substrate_perception_embedding_baseline` under `stream_id = 'scene_change_stage2|<node_id>'`
   (one row per node), so a restart waits only for stage 1. The legacy clipped-z path and
   `SUBSTRATE_PERCEPTION_SCENE_CHANGE_SCORER` were deleted in step 5b (issue #3851); rollback
   is a git revert.
2. **Writer.** `_write_signal_node` writes `signal_value` (nats, unclamped), `signal_kind:
   scene_change` and `signal_scale` (`v2_partial` until stage 2 holds 24 h, then `v2`). No
   `prediction_error` key (the first write clears it), no PE-table row, and no field receipt:
   the cameras left the field's `prediction_error` channel, and orion-field-digester's decay map
   lost their entries in the same patch. `SUBSTRATE_SIGNAL_HISTORY_ENABLED` is gone: all five
   signal nodes live only in `substrate_node_signal_history`.
3. **Readers.** Both cameras are `signal_only` in `HISTORY_READ_MODE_BY_NODE_ID`: signal table,
   `scale IN ('v2','v2_partial')`. Old clipped-z rows (`scale = 'v1'`, set by the ALTER) are never
   ranked with new ones, so each camera reads `insufficient_history` in the contests until 200
   new rows exist: about 13 h at one row per ~4 min sampler pass, after the 4 h first-deploy
   warm-up (about 17 h in all). Calm checks and win share count `scale = 'v2'` only.
4. **Migration first.** `services/orion-sql-db/manual_migration_node_signal_history_scale_v1.sql`
   (additive; the post-pull rebuild applies it before the rebuilds). Every service in its
   REQUIRED-BY header is refused `up` until it is applied.
5. **Old-scale data.** `substrate_node_pe_history_snapshot_20261124` (frozen 2026-11-24, 14,472
   rows of the five nodes, readable by `orion_readonly`) keeps the old clipped-z scale for
   re-tests. Live cameras write `v2` / `v2_partial` only.

## Self-tuned prediction expectation (rung 6) -- retired 2026-11-03

From 2026-10-16 to 2026-11-03 this service recorded each execution, chat and
street-handoff raw reading to `substrate_prediction_raw_reading` and read
Orion's self-tuned smoothing rate and variance floor from the control surface.
That tuner proposed 16 times and adopted once; its input reading was mostly
zeros. It is retired: this service no longer writes the table (drop staged
in `manual_migration_retire_prediction_raw_reading_drop.sql`, issue #3505) and scores all three domains with their calibrated constants
(`prediction_error.py`, `street_attention.py`). Successor: the self-monitor
organ (design PR #2827, not yet merged).

## AST/HOT self-model tick (rung 4)

`orion/substrate/attention_self_model.py::reduce_attention_self_model()` unifies the field lane
(`FieldAttentionFrameV1`, live 2s cadence, `orion-attention-runtime`) and the GWT-dispatch/broadcast
lane (`AttentionBroadcastProjectionV1`, this service's own 30s tick above) into one AST/HOT
self-model. It was pure and correct, but until this tick shipped its only real caller was
`_brain_frame_tick()` above (`SUBSTRATE_BRAIN_FRAME_ENABLED` default `true`) — a narrower
computation (`field_frame=None`, no trend) whose result is embedded inline into one brain-frame UI
dimension, never persisted as its own durable artifact — plus `test_attention_self_model.py` and the
offline `scripts/analysis/measure_ast_hot_reducer.py` replay script. This tick
(`docs/superpowers/specs/2026-07-29-ast-hot-reducer-live-ticking-design.md`) is the first to compute
the *complete* self-model (real field lane + real trend) and the first to persist it durably. The two
live computations are intentionally left un-unified — see `_attention_self_model_tick()`'s own
docstring for the full reasoning.

Set `SUBSTRATE_ATTENTION_SELF_MODEL_TICK_ENABLED=true` to append a live call to the tail of
`_attention_broadcast_tick()` (no separate timer — rides that tick's own 30s cadence, the slower of
the two real inputs). Read-only against every existing live input: reuses the same FalkorDB graph
snapshot the broadcast tick already fetched for `prediction_error_by_domain` (zero extra store
round-trip), does one cross-service Postgres read of the field lane's latest row, and maintains its
own in-process rolling buffer for `prediction_error_trend_by_domain`
(`orion/substrate/prediction_error_trend.py`, the same reversion-based formula the offline replay
already validated). Its only write is `save_attention_self_model()`, into
`substrate_attention_self_model` (apply `manual_migration_attention_self_model_v1.sql` first) — a
brand-new table with exactly one writer.

- `SUBSTRATE_ATTENTION_SELF_MODEL_TICK_ENABLED` (default `true`): enable the tick. Promoted to
  default-on 2026-07-29 after a live-data sanity check against the new table (this repo's
  `bus_synaptic` precedent: PR #1385 → #1387) confirmed real, non-degenerate output. Keep
  `.env_example`'s active default in sync with whatever this deployment actually intends to run —
  a same-day incident found a different worktree's `docker compose up` for this same service
  (its own `.env` never having this key) silently reverted an already-flipped-on container back to
  the stale `false` fallback, killing the tick for over an hour with no error.
- `SUBSTRATE_ATTENTION_SELF_MODEL_TREND_WINDOW_TICKS` (default `2`): in-process rolling-window size,
  counted in attention-broadcast ticks (~30s cadence). 2026-08-19: calibrated via real TRAIN/TEST
  validation against 7 days of live biometrics `prediction_error` history — window=2 beat both the
  old default (10) and the offline replay script's own `PREDICTION_ERROR_TREND_WINDOW_TICKS=30`
  default on held-out TEST (61.9% vs 56.4% vs 54.2% reversion accuracy). See `app/settings.py`'s
  `attention_self_model_trend_window_ticks` docstring for the full numbers and methodology.
- `SUBSTRATE_ATTENTION_SELF_MODEL_OMIT_STALE_PE` (default `true`): a domain whose prediction_error node
  (`temporal.observed_at`) is older than 1800 s is left out of `prediction_error_confidence` and the trend
  buffer ("no reading", not "calm"; not faded). The basis string records `from N of M domains` and which were
  omitted with ages; missing `observed_at` is omitted as `age unknown`. All omitted -> confidence `None`
  (equilibrium readers skip None rows). `false` restores read-every-node. Stored node values are untouched.
- `SUBSTRATE_ATTENTION_SELF_MODEL_LOG_RETENTION_HOURS` (default `168.0`): append-only retention,
  matching `ORION_ATTENTION_BROADCAST_LOG_RETENTION_HOURS`'s own 7-day default.

**2026-07-29: orion-heartbeat's H1 verdict, additive.** The tick also does one short-timeout GET to
`orion-heartbeat`'s own `/h1` endpoint (`_fetch_heartbeat_h1()`) and threads the result into
`reduce_attention_self_model()`'s `heartbeat_h1` param, populating
`AttentionSelfModelV1.heartbeat_mean_ratio`/`heartbeat_verdict`/`heartbeat_basis`. This is a real,
independently-computed signal (orion-heartbeat's tensor-network boundary/bulk entanglement ratio
across five organs — see `services/orion-heartbeat/README.md`), not a restatement of this reducer's
own prediction-error domains. Fails open: a disabled (`SUBSTRATE_HEARTBEAT_H1_URL` empty),
unreachable, or not-yet-computed (`{"ok": false}`) heartbeat leaves these three fields at their
honest `None`/`""` defaults and never blocks this tick's own persist. Not yet consumed by anything
downstream — additive-only, same status as this tick's own siblings before their consumer existed.

**2026-08-20: L6 item 5 (HOT) measured — `prediction_error_confidence` does NOT track
`predicted_shift`'s own reliability; do not wire it in as one.** Item 5
(`docs/superpowers/specs/2026-07-23-predicted-shift-reversion-finding.md`'s "Implication for item
5" section) is the second-order question of whether the self-model's own confidence tracks whether
its prediction actually came true. Measured directly against 7 days of live, already-persisted
`substrate_attention_self_model` history (`scripts/analysis/measure_self_model_calibration.py`,
chronological 70/30 TRAIN/TEST split, TRAIN-only confidence-quantile bins applied to TEST, same
leakage-avoidance convention as item 4's own TEST validation): **inverted, not calibrated.**
Top-confidence-quartile TEST predictions were correct 66.4% of the time; bottom-quartile were
correct 73.2% of the time (z=-3.22, p<0.001). Full numbers and per-bin table:
`docs/superpowers/specs/2026-08-20-l6-item5-self-model-calibration-finding.md`. Plausible mechanism
(not independently confirmed further): `prediction_error_confidence` is `1 - mean(error)` across
domains, so it is HIGH exactly when the system is calm overall — but the reversion formula
(`orion/substrate/prediction_error_trend.py`) is accurate because of spike-and-settle dynamics, which
have the least real signal to revert *from* during calm periods. The two scalars answer genuinely
different questions (overall systemic calm vs. one domain's imminent direction) and happen to be
anti-correlated on this data, not merely uncorrelated. **No code changed as a result** — nothing
live today treats `prediction_error_confidence` as a `predicted_shift` trust signal (its two real
consumers, `orion-equilibrium-service`'s insight/flow metacog gates and this service's own
`honesty_metrics` brain-frame region, both use it for its own documented meaning, not as a proxy for
a different field's accuracy) — this finding is a guardrail against a future patch building that
connection on the assumption it would obviously work.

- `SUBSTRATE_HEARTBEAT_H1_URL` (default `http://orion-athena-heartbeat:7251/h1`, the real
  container-name URL on the same `app-net` docker network both services already share): orion-
  heartbeat's `/h1` URL. Set to empty to disable the fetch entirely on a deployment that doesn't run
  orion-heartbeat.
- `SUBSTRATE_HEARTBEAT_H1_FETCH_TIMEOUT_SEC` (default `2.0`): request timeout; this tick's own 30s
  cadence has ample margin.

**Why a brand-new table, not a field added to an existing row:** this repo has a documented,
repeated failure class of a periodic tick clobbering a field/row it doesn't exclusively own —
`execution_load`'s cross-lane stomp (PR #1338), `orion-field-digester`'s generic decay silently
zeroing `prediction_error`, and `SubstrateDynamicsEngine.tick()`'s `bus_synaptic` clobber (PR #1449,
same day this tick shipped). A table nothing else has ever written to makes that failure class
structurally impossible here, not just avoided by convention — see the design doc above for the full
reasoning behind hosting this tick in this service instead of a separate one.

**Codebase delta listener (was the seventh prediction-error domain; node RETIRED 2026-11-13).**
`orion-cocreation-signals` publishes `CodebaseDeltaV1` events (`git` / `pr_lifecycle` / `graph`)
to `orion:substrate:codebase_delta`. `_codebase_delta_listener_loop()` (flag
`SUBSTRATE_CODEBASE_DELTA_LISTENER_ENABLED`, default on; renamed from
`SUBSTRATE_WRITE_CODEBASE_PREDICTION_ERROR_NODE`) scores each event with
`codebase_prediction_error()` and appends:

1. the EWMA baseline to `substrate_codebase_mass_baseline`
   (`SUBSTRATE_CODEBASE_MASS_BASELINE_RETENTION_DAYS`, default 30);
2. the raw payload and the score to `substrate_codebase_delta_log`
   (`SUBSTRATE_CODEBASE_DELTA_LOG_RETENTION_DAYS`, default 180).

It no longer writes `node:substrate.codebase` or a field receipt. PE suite rebuild
(`docs/superpowers/specs/2026-11-08-prediction-error-suite-rebuild-design.md`): the churn z is not a
forecast, yet in the 7 days before removal it won 2.8% of attention frames, seeded 128 curiosity
candidates and opened 14 metacog episodes. The id is on
`RETIRED_PREDICTION_ERROR_NODE_IDS` and the digester's `RETIRED_PSEUDO_NODES`. The score's
remaining readers (Hub co-creation tab, cortex-exec self-study) read it as churn, not as
prediction error.

**Alarms are not prediction errors (2026-11-13).** `node:substrate.cabinet`, `node:substrate.strain`
and `node:substrate.street` still write the node's `prediction_error` field and history rows,
because attention competes on them and strain news rebuilds its budget from those rows. They are
listed in `orion.substrate.prediction_error_freshness.ALARM_NODE_IDS`: curiosity's
prediction-error seeds and the PE domain panels skip them, and their labels say alarm / news.

## Unified turn bus listeners

Besides grammar poll reducers, substrate-runtime subscribes to RPC-style harness channels:

| Listener | Channel | Env keys |
|----------|---------|----------|
| Finalize appraisal (5a) | `orion:substrate:finalize_appraisal:request` | `CHANNEL_FINALIZE_APPRAISAL_REQUEST`, `CHANNEL_FINALIZE_APPRAISAL_RESULT_PREFIX` |
| Post-turn closure (step 7) | `orion:substrate:post_turn_closure` | `CHANNEL_POST_TURN_CLOSURE`, `ENABLE_POST_TURN_CLOSURE_LISTENER` |

Post-turn closure logs `post_turn_closure received …` on ingest. When
`surprise_unresolved=true`, it persists the turn referent (`substrate_turn_referent`, read by
reverie). It writes no prediction error: `node:substrate.harness_closure` (a fixed 0.65) was
retired 2026-11-11 (retire step 3,
`docs/superpowers/specs/2026-11-08-prediction-error-suite-rebuild-design.md`).

**Retired 2026-11-24 (PE suite rebuild retire step 6, #3576): `node:substrate.execution`, the
last fake prediction-error node.** It was an EWMA z of the mean change in four cortex-exec
pressure hints, negatives clipped, /3 -- not a forecast (59% exact 0 from the clipping).
`execution_prediction_error()`, its receipt and node write are deleted; `_execution_tick` still
runs the execution trajectory reducer and projection (`/projections/execution_trajectory`, the
Hub chat-turn trace). Successors are scored forecasts written elsewhere:
`node:prediction.chat_turn` (the "more steps than usual" turn self-bet) and
`node:prediction.body_joint`. With it gone, `ACTIVE_INFERENCE_DOMAINS` and
`_PREDICTION_ERROR_DOMAIN_NODE_IDS` are empty: the self-model's `prediction_error_confidence`
and `predicted_shift` read unknown (None) every tick, and the world-model publish tick's
`execution_context` group is zero-filled and named in `meta.zero_filled_groups`.

**Retired 2026-11 (PE suite rebuild step 5): `node:substrate.bus_synaptic` and
`node:substrate.route`'s prediction error.** Neither was a forecast: bus_synaptic counted the
fraction of bus edges with `|z| >= 3` (a lull-ending detector), route scored a categorical
decision-mismatch rate. `_bus_synaptic_tick`, `bus_synaptic_prediction_error()`,
`route_prediction_error()` and the route PE receipt/node write are deleted; `_route_tick` still
runs the route reducer and projection. The `SUBSTRATE_BUS_SYNAPTIC_*`, `FALKORDB_BUS_GRAPH` and
`TRANSPORT_THRESHOLDS_*` env keys are gone from this service. Lingering stored values (the
FalkorDB nodes, 7-day history rows) are skipped by every generic reader via
`orion/substrate/prediction_error_freshness.py::RETIRED_PREDICTION_ERROR_NODE_IDS`, and the field
digester prunes both node ids. `ACTIVE_INFERENCE_DOMAINS` is now execution/biometrics/chat. The
history notes below describe these domains as they were.

`_write_prediction_error_node()` (`app/worker.py`) writes to a single, fixed `node_id` per
lane (`node:substrate.execution`, `node:substrate.transport`, `node:substrate.biometrics`,
`node:substrate.chat`, `node:substrate.route`), so repeat writes collapse instead of spawning a new node per event.

`node:substrate.biometrics` (`biometrics_prediction_error()`, `orion/substrate/
prediction_error.py`, wired into `_tick()`) is the third instrument in this family, shadow-
built 2026-07-21 per the Sentience Striving Program charter §6 item 3. Unlike execution's
fixed four-key `pressure_hints` diff, biometrics `pressure_hints` keys vary per node role
(GPU nodes carry `gpu`/`strain`; orchestration nodes carry `disk_pressure`/
`memory_pressure`/`thermal_pressure` — confirmed live against real
`substrate_node_biometrics_projection` data), so this instrument diffs the union of keys
present on either side of a given node rather than a fixed list. See `docs/superpowers/
specs/2026-07-21-biometrics-prediction-error-shadow-design.md` for the full metric-quality-
gate writeup.

(History: `node:substrate.chat` was retired 2026-11-13, successor `node:prediction.chat_turn`.)
`node:substrate.chat` (`chat_prediction_error()`, wired into `_chat_tick()`) and
`node:substrate.route` (`route_prediction_error()`, wired into `_route_tick()`) are the
fourth and fifth instruments in this family, shadow-built 2026-07-21, closing charter §6
item 3's producer-instrumentation sweep across all five named domains. `chat_prediction_
error()` diffs `compute_chat_pressure_hints()` (`orion/substrate/chat_loop/
grammar_extract.py` — `conversation_load`/`repair_pressure`; `topic_coherence` was removed
2026-09-25 as a mirror of `repair_pressure` (definition v2, see below), computed
transiently, not persisted on `ChatTurnStateV1`) across successive turn states, same
fixed-key/`_THRESHOLD`-scaled shape execution/transport originally shared (execution moved off
this shape 2026-07-28 -- see the EWMA-baseline entry below; `chat_prediction_error()` itself still
uses the fixed `_THRESHOLD` scaling as of this writing, and separately has never actually written a
`node:substrate.chat` receipt in production -- confirmed live 2026-07-28, its reducer emits zero
receipts of any kind, a different bug from normalization, not yet root-caused). `route_prediction_error()` is
**deliberately different in shape**: `RouteArbitrationRunStateV1`'s decision fields
(`lane`, `lane_reason`, `output_mode`, `mind_requested`) are categorical, not continuous, so
it scores a per-field mismatch rate (1.0 if a field differs, else 0.0, averaged across
compared fields and matched runs) instead of an absolute-value delta, and does **not** apply
the module's `_THRESHOLD = 0.30` scaling — that scaling exists to saturate an unbounded
continuous delta, and a mismatch rate is already bounded to `[0, 1]` by construction. See
`docs/superpowers/specs/2026-07-21-chat-route-prediction-error-shadow-design.md` for the
full metric-quality-gate writeup and the reasoning for route's different scoring shape.
Repeat writes to the same node accumulate bounded per-event attribution in
`metadata['contributing_turn_ids']` (capped at 20, deduped, oldest dropped) — this is
attribution, not the pressure/dormancy state itself, which `DYNAMICS_ENGINE_OWNED_METADATA_
KEYS` (`orion/substrate/falkor_codec.py`) separately carries forward on every rewrite so
`SubstrateDynamicsEngine.tick()`'s computed state doesn't get clobbered. `contributing_turn_
ids` is durable against the live Falkor backend via `orion/substrate/falkor_codec.py`'s
`DYNAMICS_METADATA_KEYS` allowlist (JSON-string-encoded as `contributing_turn_ids_json`,
same pattern as `taxonomy_path_json`) and is consumed by `orion/substrate/attention_
broadcast.py::substrate_pressure_signals()` (`evidence_refs`) and world-first attention's
`evidence_refs` (the `harness_closure_signal` reducer argument was removed 2026-11-11 with
the node) — see `docs/superpowers/specs/2026-07-18-prediction-error-attribution-
wiring-design.md`.

**Fixed: execution/route prediction-error was structurally always 0.0, not "quiet" (2026-07-22).**
`execution_prediction_error()` and `route_prediction_error()` (`orion/substrate/prediction_error.py`)
both diffed a `curr` run against the `prev` run sharing its exact `trace_id`, skipping any run with
no match. Traced live 2026-07-21/22 while investigating why `node:substrate.execution`/
`node:substrate.transport` looked "3.6-3.7d stale" for a since-in-flight attention-salience
replacement design (branch `docs/attention-salience-tentative-plan`, not yet merged as of this
fix — see that branch's `docs/superpowers/specs/2026-07-21-attention-salience-cathedral-
replacement-tentative-plan.md` if it has landed by the time you're reading this) work:
`substrate_reduction_receipts` itself was healthy and flowing continuously for every
domain, but 26/26 sampled live `execution_trajectory_reducer` receipts were `operation: "create"`
with a unique `target_id` each — real cortex-exec runs are single-shot (created once, never
revised), so an exact `trace_id` match structurally never occurs. `execution_prediction_error()`
therefore returned `0.0` in perpetuity regardless of real execution volume — an instrument defect,
not a data-scarcity or dormancy signal. `route_prediction_error()` shares the identical trace_id-
match design (same live one-shot-per-turn shape, sparser sample). **`transport_prediction_error()`
did not have this bug** — `transport_bus_reducer` genuinely revises the same `bus_id` (`bus:athena`)
in place every tick, so its trace_id-equivalent match works; its low variance is a real quiet bus
(confirmed live: `bus_health`/`delivery_confidence` each took exactly 1 distinct value across the
last 500 live receipts checked), not an instrument bug. **Correction, 2026-07-22 (see the "transport
domain scope" note below): "quiet bus" is true for `bus_health`/`delivery_confidence` specifically,
but `transport_pressure`'s own quietness is not about the bus being calm — it's about what this
instrument is structurally capable of observing at all.**

Fix: when no exact `trace_id` match exists, both functions now fall back to diffing against
`prev`'s most-recently-updated run (by `last_updated_at`) instead of contributing nothing — the
best available "what did we expect" reference, equivalent to comparing this tick's freshest
observation against last tick's freshest one. A run that genuinely does get revised in place still
prefers its own exact match (regression-tested — see `_prefers_exact_trace_id_match_over_fallback`
in `orion/substrate/tests/test_prediction_error.py`). This does not change `biometrics_prediction_
error()`, which keys off persistent node identities that already recur across polls in real
traffic.

Implication for any future replay/precision work reading these instruments' history (e.g. the
attention-salience-cathedral candidates above): execution/route history *before* this fix landed
is contaminated with false zeros from the unmatched-trace_id bug, not real "no surprise" ticks —
exclude pre-fix rows the same way `field_channel_corpus.v1`'s own training-quality cutoff excludes
its pre-fix window (see `orion-field-digester`'s README).

**Fixed: `chat_prediction_error()` was structurally always 0.0 too, same symptom as execution/route
but a different root cause (2026-07-22).** Chat turns are single-shot bursts the same shape as
execution/route's runs (`build_chat_turn_grammar_events` in `services/orion-hub/scripts/
grammar_emit.py` shares one `trace_id` across every layer of a turn — trace_started, chat root,
context, raw_input, repair_signal, stance_disposition, trace_ended — emitted together), so a
`turn_id` is created once and never revisited. The bug here wasn't an unmatched-key comparison —
it was that a brand-new `turn_id` (the only kind that ever appears in a fresh tick, since
`updated.turns` is a persistent, cumulative dict of 241+ turns and everything else is unchanged
between `prev`/`curr`) hit `prev_turn is None: continue` and was silently skipped, never
contributing to the surprise score. Confirmed live: `node:substrate.chat` had never been written
in `substrate_field_state.node_vectors` despite `substrate_chat_session_projection` holding 241
real turns accumulated since 2026-06-19 — a genuine instrument defect, not a sign chat's
substrate-grammar reduction itself was broken (it wasn't; the 241 turns are real). Fix: reuse the
identical `_latest_run()` fallback pattern from execution/route, applied to `prev.turns` instead
of `prev.runs` — see `docs/superpowers/specs/2026-07-22-chat-route-prediction-error-audit.md`.

**Root-caused and fixed 2026-07-26.** `route_prediction_error()`'s live value was a subnormal
float (~3e-322 at time of writing above) in `substrate_field_state.node_vectors` heading toward
exact 0.0. The mechanism: `services/orion-field-digester/app/digestion/decay.py`'s
`NODE_DECAY_CHANNELS` included `prediction_error`, so field-digester's generic per-tick
staleness decay (0.92/tick after 90s with no fresh write) applied to it — despite
`prediction_error` being designed to behave as an undecayed raw snapshot everywhere else
(`pressure.py::prediction_error_pressure()`, which is why that function itself was correctly
ruled out above). Confirmed via a direct Postgres history query: an exact geometric ratio of
0.92 between every successive persisted value for 48+ hours straight, since route arbitration
has only 9-10 real events ever and nothing refreshed it. Fixed by removing `prediction_error`
from `NODE_DECAY_CHANNELS` — this also protects every other domain from the same silent bias
whenever real events are sparse enough for staleness to kick in, not just route's already-visible
case.

**The "transport domain" is one queue, not the bus (found 2026-07-22, while re-verifying the "quiet
bus" claim above against real numbers).** `bus_health`/`delivery_confidence`/`transport_pressure`
(`orion/substrate/transport_loop/extract.py::compute_transport_pressures()`) are computed entirely
from whatever streams `orion-bus`'s bus-observer role is configured to watch
(`BUS_OBSERVER_STREAMS`, `services/orion-bus/app/settings.py`/`.env_example`). That config, and its
own inline comment, are blunt about the scope: *"`orion:evt:gateway`/`orion:bus:out` were
placeholder names from the original bus-observer commit (`ee810551`, 2026-05-25), never once
wired [to real streams]... These are the only two real Streams in the current architecture, so
they are now the entire default"* — `BUS_OBSERVER_STREAMS=orion:stream:world_pulse:run:result,
orion:stream:world_pulse:run:result:dlq`. Almost all of Orion's actual inter-service traffic runs
over Redis pub/sub channels, which have no XLEN-style depth/backlog concept the way a Stream does
— `world_pulse`'s result queue is the *only* thing on the entire bus built as a Stream, so it is
structurally the only thing this instrument can ever measure. "Transport domain" and "bus health"
are the wrong names for what this actually is: **whether one specific service's result queue is
backing up.**

Confirmed live (2026-07-22): `redis-cli -h <bus host> XLEN orion:stream:world_pulse:run:result` →
`91`; `:dlq` → `0`. `services/orion-bus/.env_example`'s own `BUS_STREAM_DEPTH_CRITICAL=100000`
divides this 91 down to `0.00091` (`orion/substrate/transport_loop/extract.py:86`,
`stream_depth_pressure = min(max_stream_depth / critical, 1.0)`) — a ~1,099x ratio between the real
number and the "critical" threshold, which reads as "quiet" no matter what the real queue is doing,
short of it growing to tens of thousands of messages. Checked against the training corpus
(`/mnt/telemetry/field_channels/corpus/field_channels.jsonl`): before the second cutoff
(2026-07-22T04:35:01Z, PR #1248's `mode="add"` fix), this same value was pinned at ~100,000 for 80%
of the corpus's history — that saturation was the already-documented accumulation bug, not evidence
this queue is normally busy. After the fix, it has been *exactly* 90 or 91, with zero movement, for
the entire ~18h observed post-fix window.

**Correction, 2026-07-23 — the "permanently unconsumed backlog" read above was wrong; do not carry
it forward.** An earlier draft of this note speculated the constant 91 meant messages sitting
unconsumed, with a dead consumer as an open question. Checked directly against the real consumer
group and it's the opposite: `redis-cli -h <bus host> XINFO GROUPS
orion:stream:world_pulse:run:result` → `cg:concept-induction`, `pending=0`, `lag=0` — every entry
ever written has been read and acknowledged; the consumer is fully caught up, not stuck. The real
explanation is simpler and more structural: this Stream has no `MAXLEN`/`XTRIM` policy, so `XLEN`
returns the *cumulative message count since the stream's creation* (its oldest entry dates to
2026-07-07), not a backlog depth. A perfectly healthy, zero-lag consumer and a genuinely dead one
would produce an *identical* `XLEN` reading either way — this instrument cannot distinguish "backed
up" from "healthy but never trimmed," independent of and in addition to the narrow single-queue
scope problem above. Two compounding, separate defects, not one.

**Update, 2026-07-23: the same root cause also governs the raw pressure channels, not just
`prediction_error`.** `transport_pressure` (the raw current-level channel, distinct from
`prediction_error`'s tick-over-tick delta) now sits flat at the same `0.00091` in the field-digester
corpus, and `catalog_drift_pressure` — one of mood-arc `v2`/`v3`'s actual 15 trained channels — is
now structurally pinned to `0.0` (permanently, by construction: it counts uncataloged streams the
observer watches, and the observer now only ever watches cataloged ones). Full detail, live numbers,
and history (including a since-fixed ceiling-saturation phase for `transport_pressure` from the same
`mode="add"` bug already documented for `catalog_drift_pressure`/`observer_failure_pressure`/
`reliability_pressure`) in `services/orion-field-digester/README.md`'s `transport_pressure` and
`catalog_drift_pressure` channel-catalog entries.

**Implication for the charter and for `mood-arc`:** Sentience Striving Program charter §9b item 3
(Predictive Processing/Active Inference) names "transport" as one of five domains with "equivalent
shadow-measurement instrumentation" to execution/biometrics/chat/route — true in the sense that
code exists and runs, misleading in the sense that this domain's real coverage is one queue, not
general bus stress across services. `prediction_error` (the `max()`-merge across all five domains'
instruments, `orion/field/pressure.py::collect_field_channel_pressures()`) is also one of
`field_channel_corpus.v1`'s trained mood-arc channels — this domain's contribution to that merge
has the same narrow-scope caveat. See `orion/mood_arc/README.md` and this document's "fourth
training-data quality cutoff" section for the corpus-facing side of this.

**Redesign in progress, 2026-07-23 — this is not a documented-and-abandoned problem.**
`docs/superpowers/specs/2026-07-23-transport-domain-rpc-health-redesign.md` proposes a real
replacement rather than a rename: `OrionBusAsync.rpc_request()` (`orion/core/bus/async_service.py`)
already times every RPC round-trip via `perf_counter()` and is called from 37+ files across nearly
every real service — genuinely cross-service, unlike `BUS_OBSERVER_STREAMS`. First measurement step
shipped (PR #1290): closed a logging gap where the common "worker" RPC path logged nothing on
success (only timeouts were ever logged), then built `scripts/analysis/measure_rpc_health_baseline.py`
to parse real `[rpc]` log lines into a latency/timeout baseline. Live-confirmed real, non-degenerate,
genuinely cross-service variance (a real 8% timeout rate observed in one run; success-latency p50
~1.5s, p95 in the tens of seconds, across 4-5 distinct real request channels) — the opposite of
`transport_pressure`'s permanent flat zero. No schema, aggregator, or live-consumer wiring yet;
that's explicitly sequenced for a later patch once more baseline data accumulates.

**Update 2026-07-24: the naming half of the "rename vs. deprecate" question below resolved,
independent of this redesign's own timeline.** `transport_pressure`/`bus_health` renamed to
`stream_backlog_pressure`/`stream_backlog_health` (Juniper's explicit choice, scope-honesty only
— see `services/orion-field-digester/README.md`'s sixth training-data cutoff entry) — a plain
rename, not a deprecation, and not a product of this RPC-health redesign reaching the point of
replacing it. This redesign's own "not yet wired to replace this channel" status is unchanged; do
not assume this redesign has already replaced it, only that the old channel's name changed.

**Third evidence source, built 2026-07-25: the bus synaptic graph (`orion_bus_synapse`,
`services/orion-bus-mirror`).** Live-verified 2026-07-25: `hub -> orion-harness-governor` shows a
real `CAUSALLY_FOLLOWED_BY` edge (`latency_zscore=-2.10, count=5`) — real coverage of exactly the
blind spot `docs/superpowers/specs/2026-07-23-transport-domain-rpc-health-redesign.md` names in
its own "Related work" section: `orion-harness-governor` uses a bespoke long-poll RPC, not
`OrionBusAsync.rpc_request()`, so the RPC-health signal that spec proposes structurally cannot see
it. The bus-mirror graph is a passive wiretap on envelope `correlation_id`s, agnostic to which RPC
mechanism produced them, so it catches this traffic anyway.

Built as the "no threshold needed" half of that spec's two consumption-mode options
(`orion/substrate/prediction_error.py::bus_synaptic_prediction_error`, a sixth domain node
`node:substrate.bus_synaptic`, written via the same shared `_write_prediction_error_node()` the
other five domains use) — **not** the metacog-trigger dispatch half, which still needs a real
threshold decision and stays explicitly tabled. Deliberately not a prev/curr diff like the other
five instruments: the bus synaptic graph's own EWMA baseline per edge already encodes "prev
expectation," so this reads current `|zscore|` values from FalkorDB fresh each tick (both
`PUBLISHES.gap_zscore` and `CAUSALLY_FOLLOWED_BY.latency_zscore`, filtered to `count >
SUBSTRATE_BUS_SYNAPTIC_MIN_EDGE_COUNT` to respect the graph's own cold-start reliability floor) and
aggregates `mean(|zscore|)`, saturating at 3.0 (reuses Hub's own `zscore_threshold=3.0` convention,
not this module's `_THRESHOLD=0.30` — that's calibrated for the other domains' 0-1-scale deltas, a
different unit entirely). New periodic tick `_bus_synaptic_tick`/`_bus_synaptic_tick_loop`
(`services/orion-substrate-runtime/app/worker.py`), mirroring `_dynamics_tick_loop`'s shape (no
grammar-event batch, since there's no grammar event to poll for here). Does not change Missing
Question 5's still-open "rename vs. deprecate" call for
`stream_backlog_pressure`/`stream_backlog_health`.

**Enabled 2026-07-25** (`SUBSTRATE_BUS_SYNAPTIC_TICK_ENABLED=true`, Juniper's explicit go-ahead) —
confirmed via repo-wide grep that `node:substrate.bus_synaptic` has exactly two references
anywhere in the codebase, both this tick's own upsert calls, so nothing consumes this node yet and
flipping the flag can't propagate a bad signal. Enabling it is how CLAUDE.md's metric-quality-gate
step 4 (live-data sanity check) actually gets real accumulated history to check against — it
couldn't happen while the tick was off. Live-verified immediately post-deploy: real, varying,
non-degenerate output (`edge_count=219`, `error=0.162` then `0.308` ~30s later), 0 container
restarts. **Do not wire any consumer to `node:substrate.bus_synaptic`** (e.g. folding it into
`prediction_error_confidence`, PR #1329) until the sanity-check pass has run against real
accumulated history, not just this first live sample.

**Sanity-check pass cleared, 2026-07-25/26: first consumer wired.** A 2h real-window query
against `substrate_field_state` (not the first-sample check above) found 3534/3534 ticks (100%
coverage) with real, non-degenerate variance (min=0.17, max=1.0, mean=0.30) — better coverage
than 3 of the original 5 `prediction_error` domains at time of writing. On that basis,
`orion/substrate/attention_self_model.py`'s `ACTIVE_INFERENCE_DOMAINS` frozenset now includes
`"bus_synaptic"` (five active domains: execution, biometrics, chat, route, bus_synaptic), feeding
`prediction_error_confidence`. This is a different consumer than `orion-equilibrium-service`'s
transport metacog gate (PRs #1385/#1387, wired separately, same node). The broken `transport`
domain (`transport_prediction_error()`) was excluded here on 2026-07-25 and **fully retired
2026-07-31** — function deleted, reducer map entry removed, live node deleted; see the
"COMPLETED, 2026-07-31" section below and
`docs/superpowers/specs/2026-07-22-l6-self-model-ast-hot-active-inference-design.md`'s
2026-07-25 revision for the original caveat.

**Corrected 2026-07-26: the sanity-check pass above was incomplete.** It checked non-degeneracy
(step 4 of CLAUDE.md's metric-quality-gate) but skipped the theory-anchor/commensurability check
(step 3) -- whether this domain's "calm" value is actually comparable to its four siblings'.
It wasn't: `bus_synaptic_prediction_error()` computed `mean(|zscore|) / 3.0`, and `mean(|Z|)` for a
calm, ~N(0,1)-distributed edge population has an expected value of `sqrt(2/pi) ≈ 0.798`, not 0 --
averaging absolute values of a zero-mean distribution can't average to zero. Confirmed against the
same 2h real window used above (recovering raw `mean(|z|)` from the already-stored aggregate):
median raw `mean(|z|)` was 0.7995, essentially exactly this constant, and the reported
`prediction_error` never read below ~0.17 across the whole window regardless of real mesh
conditions -- a permanent floor bias silently pulling `prediction_error_confidence` down whenever
this domain had any traffic at all, unrelated to genuine surprise. Fixed in
`orion/substrate/prediction_error.py::bus_synaptic_prediction_error()` by subtracting this floor
before saturating (same 3.0 ceiling, now genuinely resting near 0 when calm). Re-validated against
the same real window under the corrected formula: median drops to 0.0 (55.8% of ticks now read
`<0.01`), real spikes up to ~0.98 preserved -- not degenerate, matches the shape of the other four
domains instead of permanently reporting "moderately surprised." `orion-equilibrium-service`'s
transport metacog gate (PRs #1385/#1387) is unaffected: its `error_threshold` default is `1.0`, the
saturation ceiling, which both the old and new formulas only reach at raw `mean(|z|) >= 3.0` --
identical fire condition before and after this fix, confirmed by reading
`services/orion-equilibrium-service/app/settings.py` and its `.env_example` (both `1.0`).

**Fixed 2026-07-30: `_bus_synaptic_tick()` skipped the node write entirely on a calm (error == 0.0)
tick, letting `node:substrate.bus_synaptic` go stale indefinitely once any nonzero error was ever
written.** Confirmed live: the node was frozen at `prediction_error=1.0` for hours while this tick
kept logging real, varying, non-saturated values (0.000-0.144) every 30s the whole time --
`orion-equilibrium-service`'s `_bus_synaptic_poll_loop` (`transport_metacog_gate.py`) polls this
node's raw current value with no staleness check of its own, so the frozen value produced recurring
false "Bus Anomaly Detected" alerts (that Hub notifier was retired 2026-11-10), functionally the same downstream symptom as the
`SubstrateDynamicsEngine.tick()` clobber bug fixed 2026-07-29 (`falkor_codec.py`'s
`EXTERNALLY_OWNED_METADATA_KEYS`) but via a different, still-live mechanism that fix didn't touch.
Split the gate in `_bus_synaptic_tick()`: the receipt write (an audit trail of notable events) stays
gated on `error > 0.0` (superseded 2026-09-25 -- the receipt is ungated too, see below); the node write (the polled current-state value) now runs unconditionally
every tick, including a calm tick writing `prediction_error=0.0` -- the node can finally read a
genuine calm state again instead of only ever ratcheting up. The other four `_*_tick` methods in
this file (biometrics, execution, chat, route) share the identical `if error > 0.0:` gate around
both their receipt and node write and were deliberately left unfixed here -- same latent risk,
scoped out of this patch, worth a follow-up. Separately, and not fixed by this patch: live tracing
during this same incident found `orion/substrate/reconcile.py`'s `merge_node()` (used by
`SubstrateGraphMaterializer`, driven by `orion-cortex-exec-background`'s concept-induction
pipeline) unconditionally prefers `existing.metadata` over `incoming.metadata` for every key,
including reducer-owned ones like `prediction_error`, then re-persists that through `upsert_node()`
with no `skip_metadata_keys` protection -- confirmed live via `CLIENT LIST`/`MONITOR` on FalkorDB
that this path re-touches `node:substrate.bus_synaptic` every few seconds, far more often than this
tick's 30s cadence, so it wins the race and durably re-locks whatever `prediction_error` value it
last read back into itself (a self-reinforcing fixed point). This is the real reason the false
alerts persisted even after this fix landed, and needs its own fix in `reconcile.py`/
`materializer.py` -- out of scope here since `merge_node()` is shared by any concept merge, not
just this node.

**Fixed 2026-09-25: the prediction-error receipt is no longer gated on `error > 0.0` either.**
The split above treated the receipt as audit-only, but it is the only write path into two
current-state reads: `orion-field-digester`'s field node vector `prediction_error` channel
(`state_deltas.py`, `target_kind="prediction_signal"`, `mode="replace"`) and
`orion-attention-runtime`'s Candidate A precision baseline (`substrate_node_prediction_error_baseline`,
whose `last_value` is the target's current error). Gated, both froze at the last non-zero value --
live, `node:substrate.route` sat at `0.0003` in `substrate_field_state` with its
`node_vector_updated_at` 12h+ old while the tick kept writing `0.0` to FalkorDB. `prediction_error`
is not decayed, so nothing corrected it. The receipt is now saved on every tick for biometrics,
execution, chat, route, bus_synaptic and codebase (vision/perception already did this).
`tests/test_prediction_error_receipt_not_gated.py` refuses any `_prediction_error_receipt()` call
inside an `if <x> > 0:` block.

**RETIRED, 2026-07-26: `transport_prediction_error()`'s live write removed entirely.** Following
Juniper's explicit go-ahead after proposal mode
(`docs/superpowers/specs/2026-07-26-transport-domain-retirement-bus-synaptic-successor-design.md`),
`_transport_tick()` (`app/worker.py`) no longer computes or writes `node:substrate.transport`'s
`prediction_error` -- the narrow `world_pulse`-census instrument documented above was not just
excluded from `attention_self_model.py`'s `ACTIVE_INFERENCE_DOMAINS`, it kept winning real
curiosity-candidate budget slots in `orion/substrate/endogenous_curiosity.py` (confirmed pinned at
`signal_strength=1.0` for 1,428 candidate sets over 24h, 2026-07-16 -- see that module's own
comment, now updated to note resolution). `bus_synaptic_prediction_error()` is the real successor
and required zero new wiring in that consumer: `endogenous_curiosity.py`'s node iteration is
already fully generic, so `bus_synaptic` was already flowing into it before this patch. Checked and
confirmed unaffected by removing this write: reducer-health/cursor tracking (`record_success`/
`_advance_cursor`, driven by `last_id` from real event processing, not by this block),
`_log_transport_incident_signals()` (a separate, still-running diagnostic logger),
`catalog_drift_pressure`/`observer_failure_pressure` (fed by a different function,
`compute_transport_pressures()`, and still live in `config/field/orion_field_topology.v1.yaml`'s
`capability:transport` edge per PR #1394). Review also caught one dead read: `prev_projection =
load_projection()` was only ever consumed by the removed call, deleted alongside it.

**COMPLETED, 2026-07-31: the rest of the retirement.** The 2026-07-26 pass killed the *write* and
deliberately kept everything else -- `transport_prediction_error()` "kept (not deleted) as the
cheapest option", and `app/worker.py`'s `_PREDICTION_ERROR_DOMAIN_NODE_IDS` still mapping
`node:substrate.transport -> transport`. The cost of that showed up five days later: the brain-frame
reducer had gone on reading that node every tick and handing `transport` to
`reduce_attention_self_model()`, off a node that stopped moving on 2026-07-24
(`prediction_error=0.556`, `observed_at=2026-07-24T21:55:26Z`, zero relationships). Nothing failed
while it stayed, which is exactly why a comment was not enough. Now:

- `transport_prediction_error()` **deleted** from `orion/substrate/prediction_error.py`.
- The `node:substrate.transport` map entry **removed**, gated by a set-equality test against
  `ACTIVE_INFERENCE_DOMAINS` (`tests/test_prediction_error_domain_map.py`) so the two cannot drift
  apart again in either direction.
- `reduce_attention_self_model()`'s `predicted_shift` argmax, previously **unfiltered**, now
  restricted to `ACTIVE_INFERENCE_DOMAINS`. `transport` never actually won it (0 of 7,119 persisted
  rows) -- but only because a frozen node has a flat `0.0` trend. That is a dead domain being
  invisible for as long as it stays dead, not a filter.
- The stale node itself: **NOT deleted. `UNVERIFIED` / open defect — see below.** All four changes
  above are reader-side and stand on their own; the node is now unreferenced by any of them, but it
  is still physically present in `orion_substrate`.

  **`node:substrate.transport` cannot be deleted from the live graph.** Three attempts, each
  reporting `Nodes deleted: 1`, each undone:

  1. Plain `GRAPH.QUERY ... DELETE n` while everything ran — back within a minute, `activation`
     ticking (`0.166125 → 0.166074 → 0.166064`, i.e. actively written).
  2. `stop orion-substrate-runtime` → delete (verified `count(n) = 0` while stopped) → `up -d`.
     Back anyway.
  3. Delete again on the running system, polled every 2s: **resurrected after 6 seconds.**

  What rules out the obvious explanations:

  - **Not the dynamics loop.** `SUBSTRATE_DYNAMICS_TICK_INTERVAL_SEC` defaults to 30s; the
    resurrection took 6s.
  - **Not `FalkorSubstrateStore`'s in-process cache alone.** That cache dies with the process, and
    attempt 2 deleted the node while the process was down.
  - **Not a fresh write.** The restored node carries `activation: 0.166125` — the *exact*
    pre-deletion value, not a decayed one — plus `recency_score: 0.0`,
    `observed_at: 2026-07-24T21:55:26Z`. Something replays a frozen 7-day-old snapshot verbatim.
  - **No log line anywhere.** Checked `substrate-runtime`, `recall`, `attention-runtime`,
    `field-digester`, `graph-compression` over the resurrection window: nothing.

  `prediction_error` is the one property that does *not* come back, because it sits in
  `EXTERNALLY_OWNED_METADATA_KEYS` and is excluded from the `MERGE` write — which is itself a clue
  about the shape of the writer. `salience: 0.556078` does come back.

  **Root cause found 2026-07-31 via FalkorDB `MONITOR`** (the writer logs nothing, so the only way
  to see it was to watch the wire). The resurrecting client is `172.18.0.39` =
  `orion-athena-cortex-exec-background`, and it is not transport-specific:

  ```text
  distinct node_ids written in ONE ~0.8s burst, 17 writes each:
    node:substrate.biometrics      node:substrate.bus_synaptic   node:substrate.chat
    node:substrate.codebase        node:substrate.execution      node:substrate.harness_closure
    node:substrate.route           node:substrate.transport
    sub-concept-seed-orion         sub-concept-seed-juniper
    sub-concept-seed-orion_juniper_relationship

  MATCH (n) RETURN count(n)  ->  11
  ```

  Eleven written, eleven in the graph. **`orion-cortex-exec-background` round-trips the entire
  substrate node set back into FalkorDB from a stale in-process snapshot**, via
  `chat_stance.py`'s process-level `_UNIFICATION_LAYER` singleton →
  `CognitiveUnificationLayer` → `SubstrateGraphMaterializer.apply_record()`. The written values are
  the frozen originals at full float precision (`salience=0.556077777777778`,
  `activation=0.166125`), not anything freshly computed.

  Two compounding defects, both visible in `orion/substrate/materializer.py::apply_record()`:

  1. **Deleting a node makes the write *less* safe, not safer.** With the node present it takes the
     `else` branch — `merge_node()` plus `skip_metadata_keys=EXTERNALLY_OWNED_METADATA_KEYS`. With
     the node absent it takes `if existing_node is None:` → `upsert_node(canonical_node)`, a
     **wholesale overwrite with no merge and no clobber protection at all**. So the delete is what
     moves the node onto the unprotected path.
  2. **`EXTERNALLY_OWNED_METADATA_KEYS` only covers `metadata`.** `observed_at`, `recency_score`,
     `salience`, and `activation` are not metadata keys, so this writer overwrites them on every
     burst even on the protected merge branch — which is the mechanism behind the previously
     unexplained `observed_at` oscillation seen on live nodes (a fresh timestamp replaced by an
     older one, then forward again).

  So this is broader than transport: **no substrate node can be retired from the graph** while a
  general snapshot round-tripper rewrites all eleven of them, and every reducer-owned temporal field
  on live domains is being clobbered by stale values several times a second. Fixing it is a change
  to the cognitive unification layer's write scope, not to this retirement — flagged for a decision
  rather than patched here. No denylist was added: a retired-id registry would paper over the
  round-tripper instead of scoping it.

  **Adversarial re-check, same day. The first re-check was ITSELF partly wrong; this is the
  verified position after re-running the experiment properly.**

  **Method error that produced bad conclusions twice:** the container IP map was captured at a
  different time than the `MONITOR` trace, and Docker had recreated containers in between, so IPs
  had shifted. Re-run with the IP map captured in the same instant as the trace:

  ```text
  writers that touched node:substrate.transport after a DELETE:
    172.18.0.43  x5  -> orion-athena-cortex-exec-background     (t = +11.6s .. +16.9s)
    172.18.0.57  x1  -> orion-athena-substrate-runtime          (t = -1.4s, i.e. BEFORE the delete)
  ```

  The attribution to `orion-cortex-exec-background` holds. Resurrection latency varied across runs
  (6s, then 13s), so this is event-driven, not a fixed timer.

  **Retracted, and then re-retracted — `prediction_error` is protected, and the precision argument
  was invalid.** An intermediate version of this note claimed the writer could not be reading from
  the graph, on two grounds. Both were wrong:

  - *"The wire carries more precision than the graph stores."* It does not.
    `RETURN n.salience * 1000000000` gives `556077777.777778` and
    `n.salience - 0.556078` gives `-2.22e-07` — FalkorDB stores full double precision, and
    `toString()`/`properties()` were rounding the **display**. The precision evidence distinguishes
    nothing in either direction.
  - *"`prediction_error` does not come back, so the source lacks it."* It does not come back because
    **`n.prediction_error` is not in the SET clause at all** — confirmed on the wire. That is
    `skip_metadata_keys=EXTERNALLY_OWNED_METADATA_KEYS` working exactly as the 2026-07-30 fix
    intended, and says nothing about the source.

  **What the wire actually shows.** The write carries `activation=0.165877`, decayed from the
  `0.166125` seen earlier — and `orion-cortex-exec` runs no dynamics engine (checked: no
  `SubstrateDynamicsEngine` anywhere in `services/orion-cortex-exec/app/`, nor in
  `relational/layer.py` or `materializer.py`). Activation decay happens only in
  `orion-substrate-runtime`. So the value cortex-exec writes back is one it **read from the graph**.
  It is a genuine round-trip through a re-hydrating cache, not a frozen snapshot.

  `salience=0.556077777777778` and `observed_at=2026-07-24T21:55:26Z` are frozen simply because
  nothing updates them anymore — the domain is retired — not because the cache is stale.

  **Verified position:** `orion-cortex-exec-background`, via `chat_stance.py`'s process-level
  `_UNIFICATION_LAYER` singleton → `CognitiveUnificationLayer` → `SubstrateGraphMaterializer`,
  re-materializes the substrate nodes it holds back into FalkorDB. Its store re-hydrates from the
  graph, so it carries whatever the graph last had — including nodes nobody produces anymore. A node
  deleted from the graph is re-created from that in-flight copy before the next hydrate, which is why
  no substrate node can be deleted while this runs.

  **Also withdrawn:** `observed_at` is not clobbered backwards on the protected merge branch —
  `orion/substrate/reconcile.py:288` takes `max(existing, incoming)`. The earlier `observed_at`
  oscillation is **not** explained by this path and remains unexplained.

  **Still true, and the reason this matters:** the mechanism was already partly known
  (`79acfd871`, `1c444ce72`, both 2026-07-30) and the materializer's own comment already names this
  container. What is new is that the write set covers every node in the graph, so retirement of any
  substrate node is blocked at the graph layer regardless of how cleanly its readers are removed.



  Snapshot of the node as it stood: `/tmp/retire-substrate-transport-node/before_snapshot.txt`.

`config/field/orion_field_topology.v1.yaml`'s `capability:transport` edge had already migrated to
`node:substrate.bus_synaptic` and needed no change -- the EWMA successor was already in place there.

**Fixed 2026-07-28: `execution_prediction_error()` moved off the fixed `_THRESHOLD=0.30` divisor
onto a self-calibrating EWMA baseline (PR #1434).** Live Postgres data (120 real
`substrate.execution_trajectory` receipts) showed this instrument reading ~0 essentially always
(mean 0.0001, max ever observed 0.0009) -- real cortex-exec pressure-hint deltas run about three
orders of magnitude below `_THRESHOLD`, so it was structurally incapable of ever reading
"surprised," the mirror-image of `bus_synaptic_prediction_error()`'s pre-2026-07-26 calm-floor bug
above (that one couldn't read "calm"; this one couldn't read "surprised"). Same root cause both
times: a hand-picked constant standing in for a self-calibrating baseline. Fixed the same way
`recent_perturbations` (`orion/field/pressure.py`) was fixed the same week: track this domain's own
EWMA mean/variance of the raw per-tick pressure-hint delta (`ExecutionTrajectoryProjectionV1.
prediction_error_baseline_ewma`/`_var`/`_n`, persisted alongside `runs`) via `orion.bus.ewma.
compute_ewma_update`, and score each tick's raw delta as a z-score against that live baseline
instead of dividing by a fixed constant. `biometrics_prediction_error()` was checked against the
same live data and found healthy (real spread 0-0.6, no floor/ceiling degeneracy) -- not touched.

A second, deeper instance of the identical disease was found while verifying the fix against real
replayed data, not assumed from code review alone: `compute_ewma_update`'s own `_MIN_VARIANCE`
(1e-6, calibrated for this same file's own `orion-bus-mirror` real-time-gap-in-seconds domain) is
about five orders of magnitude larger than execution's real warmed-up variance (~4e-11) --
replaying the 120-receipt history through the "fixed" formula with the shared floor still topped
out at error 0.015, barely moving off the original disease's ceiling. `compute_ewma_update` gained
an optional `min_variance` parameter (default unchanged for existing callers, including
`recent_perturbations`'); `execution_prediction_error()` passes its own calibrated floor (1e-10).
Re-replayed against the same real history: max error 0.97, mean 0.12, no saturation -- a genuinely
discriminating signal. Lesson for any future domain reusing `compute_ewma_update`: a borrowed,
already-calibrated constant (variance floor, saturation threshold, alpha) has to be re-checked
against the new domain's real value scale, not just cited as "already established elsewhere" --
see `docs/superpowers/pr-reports/2026-07-28-execution-prediction-error-ewma-baseline-pr.md`.

**Live-verified in production, 2026-07-28 22:12 UTC -> 2026-07-29 04:21 UTC (~6h, PR #1434 merged
and redeployed).** Confirmed the running container actually had the new code (`grep`'d
`_EXECUTION_PREDICTION_ERROR_MIN_VARIANCE` inside the container's `prediction_error.py`, not just
"the PR merged"). A background monitor polled every 10 minutes for container health, exceptions,
and real `execution_prediction_error` receipt stats; 7 heartbeats over ~6h all landed in a healthy,
non-degenerate range (mean 0.33-0.52, 8-35% saturated at 1.0, never fully pinned to 0 or 1). Zero
exceptions/tracebacks in the logs across the whole window. The container also happened to restart
cleanly once mid-window (03:56 UTC, `RestartCount: 0`, `ExitCode(prev): 0`, unrelated to this
patch) — a real, unplanned test of the persistence fix this PR depends on:
`prediction_error_baseline_ewma_n` read **5507** afterward, not reset to 0, confirming the EWMA
baseline survives a process restart via the unconditional `save_execution_trajectory` call in
`_execution_tick()`, exactly as designed. Cumulative post-restart stats (76 ticks, ~29 min --
older rows already pruned by the routine `substrate_receipt_safe_prune` retention job, not data
loss): mean 0.4378, min 0.0024, max 1.0, 18.4% saturated, 0% stuck-at-zero.

**Fixed 2026-07-25 (same day, follow-up): the 5 new env keys above weren't reaching the
container.** Same class of gotcha already documented for `SUBSTRATE_STORE_BACKEND`/`FALKORDB_URI`
in this service's `.env_example` (not elsewhere in this README) — `docker-compose.yml` passes env vars through via an explicit
`environment:` list, not a blanket `env_file:` load, so a key only present in `.env`/`.env_example`
is silently invisible to the container until it's also added to that list. Confirmed live before
the fix: `docker exec orion-athena-substrate-runtime env | grep BUS_SYNAPTIC` returned nothing,
even though `.env` had all 5 keys. Not a behavior bug (the flag's pydantic default is already
`false`, matching the intended shadow-off state), but it meant an operator flipping
`SUBSTRATE_BUS_SYNAPTIC_TICK_ENABLED=true` in `.env` would have silently done nothing. Fixed by
adding all 5 keys to `docker-compose.yml`'s `environment:` list; confirmed live post-redeploy
(`docker exec ... env | grep BUS_SYNAPTIC` now shows all 5, container 0 restarts).

**Reverie semantic lift:** unresolved closures also upsert human referent rows into
`substrate_turn_referent` via `turn_referent_store.persist_turn_referent`. Apply
`services/orion-sql-db/manual_migration_substrate_turn_referent_v1.sql` before enabling
`ORION_REVERIE_SEMANTIC_LIFT_ENABLED` on orion-thought.

## Vision organ lane (capability:vision)

The frame router (`services/orion-vision-frame-router`) reports on the eye once per
60 s window: per camera stream, frames received, age of the newest frame, tasks sent
to the vision host, failures by class (timeout, invalid reply, host `error_code`),
and detection/caption yield. Trace prefix `vision.organ:`, source
`orion-vision-frame-router`, cursor `vision_organ_grammar_reducer`, reducer
`orion/substrate/vision_organ_loop/`, projection table
`substrate_vision_organ_projection` (migration
`services/orion-sql-db/manual_migration_vision_organ_substrate_loop.sql`).

One delta per completed window lands on `node:substrate.vision_organ`:

- `vision_frame_staleness` -> `capability:vision` pressure. Staleness of the freshest
  stream (can Orion see at all). A configured stream that never sent a frame is aged
  from router start, never read as calm. If the router stops reporting for
  `VISION_ORGAN_SILENCE_SEC` (180 s), this tick writes 1.0 on a clock.
- `vision_processing_failure_pressure` -> `capability:vision` reliability_pressure.
  Rolling 600 s share of dispatched frames with no usable answer (`hop_pressure`
  rule: `failures / max(attempts, 10)`, 0 until 2 failures). Absent when nothing was
  dispatched.

Per-stream status (`live` / `stale` / `never_seen`) and yield are on the projection
and in each receipt's delta, not in the field.

This replaced the `SUBSTRATE_VISION_CHANNEL_TICK_*` artifact tick (retired
2026-10-02): it pooled detect artifacts from every camera, so one live camera hid
every dead one -- `node:substrate.vision` read 0.0 on all 124,612 field ticks
2026-09-29..10-02 while the carbon webcam sent nothing.
`node:substrate.vision` is pruned from the field (`RETIRED_PSEUDO_NODES`).

Flags: `ENABLE_VISION_ORGAN_REDUCER` (here), `VISION_ORGAN_GRAMMAR_ENABLED` (router),
`ENABLE_VISION_ORGAN_FIELD_DIGESTION` (field digester). All off in code, on in the
`.env_example` templates.

## Perceptual prediction error (P2)

> 2026-10-02: `node:substrate.vision`, `_vision_channel_tick` and
> `SUBSTRATE_VISION_CHANNEL_TICK_*` mentioned below are retired; see "Vision organ
> lane" above. The comparisons are kept as history.

`docs/superpowers/specs/2026-08-12-perception-frontier-design.md`'s P2: `surprise = 1 -
cos(frame_embedding, EWMA_embedding)` per camera stream, feeding a new node,
`node:substrate.perception` -- deliberately **separate** from `node:substrate.vision` (P3, the
section above/below covering `perception_staleness`/`perception_yield`). That node measures
arrival timing and object count; this one measures the embedding model's own content encoding of
the frame, and is independent of both it and `node:substrate.bus_synaptic` -- see
`orion/substrate/prediction_error.py`'s P2 section for the full causal-chain independence check
(metric quality gate step 2).

**Two hard blockers this patch clears, both named in the design doc's own P2 section.**

1. `config/vision_frame_router.yaml`'s baseline tier had `want_embeddings: false`, so no
   `frame_embedding` input existed at baseline (every-few-frames) cadence -- only the rare
   `triggered` tier (a detected person) computed one. Checked before flipping, not assumed cheap:
   `config/vision_profiles.yaml`'s `embed_image` profile (SigLIP2) has `warm_on_start: true` and is
   already resident in VRAM regardless of this flag (`triggered` already exercises it live), so
   flipping it on adds one extra forward pass on an already-warm model per baseline task
   (`cost.latency_class: low`), not a new model load or new steady-state VRAM footprint.
2. The embedding vector itself lived only in an on-disk `.npy` inside orion-vision-host's own
   model-cache volume (`VisionEmbedding.ref`/`.path`/`.dim`, no vector) -- not a documented
   cross-service seam another service may read (CLAUDE.md section 5). Fixed by a small wire-
   contract patch: `orion/schemas/vision.py`'s `VisionEmbedding` gained an additive
   `vector: list[float] | None` field, populated by `orion-vision-host`'s `_run_embedding_siglip`
   and passed through by `artifacts.py::build_artifact_payload`. `ref`/`path`/`dim` are unchanged.

**Producer.** Two cooperating pieces in `app/worker.py`, both gated by the same
`SUBSTRATE_PERCEPTION_PREDICTION_ERROR_TICK_ENABLED` flag (default `false`):

- `_perception_prediction_error_listener_loop` / `_handle_perception_prediction_error_message` --
  an independent subscription to `orion:vision:artifacts` (own flag, not shared with
  `_vision_artifact_listener_loop`/`SUBSTRATE_VISION_CHANNEL_TICK_ENABLED` -- same domain-
  independence convention every tick in this service follows). Scores each real embedding-bearing
  artifact against its own camera stream's running EWMA (`perception_prediction_error()`,
  `orion/substrate/prediction_error.py`), keyed by `stream_id`/`camera_id` from the artifact's
  `inputs`. Persists the per-stream baseline to a new table,
  `substrate_perception_embedding_baseline` (apply
  `manual_migration_perception_embedding_baseline_v1.sql` first) -- same "brand-new table, exactly
  one writer" reasoning as `substrate_codebase_mass_baseline`.
- `_perception_prediction_error_tick` / `_perception_prediction_error_tick_loop` -- a clock-driven
  companion (default 30s), writing `node:substrate.perception` on a fixed interval regardless of
  whether a new embedding arrived. **Not optional**: an event-only write would reproduce the exact
  `node:substrate.route` decay-to-zero incident CLAUDE.md section 0A names -- silence would mean
  the node is never rewritten again, and `orion-field-digester`'s generic staleness decay would
  multiply whatever was last written toward 0.0 forever, indistinguishable from genuine calm.
  Mirrors `_vision_channel_tick`'s own reasoning for the identical failure mode. Two channels on
  the node: `prediction_error` (the cosine-surprise score, or 0.0 once staleness has faulted, so a
  stale reading never outlives its own evidence) and `embedding_staleness` (the separate freshness
  channel the task requires -- age of the newest embedding-bearing artifact, same
  `vision_channel_staleness_pressure` genuinely-reachable-rest-point shape `node:substrate.vision`
  uses).

**Walkway camera has its own node (2026-10-15).** Baselines were always per stream, but the
published score used to be one process-wide cache that held whichever stream scored last. The
outdoor walkway camera samples a busy street at 2 frames/s and would have overwritten the room
cameras' reading. Now streams listed in `SUBSTRATE_PERCEPTION_WALKWAY_STREAM_IDS` (comma-separated,
default `walkway`) keep their own cache and feed `node:substrate.perception_walkway`; every other
stream (cam0, carbon-webcam) feeds `node:substrate.perception` exactly as before. The tick writes
both nodes every tick through `_publish_perception_group` (same missing-input marking, receipt
every tick); a failure on one never skips the other. Receipts for the walkway node
carry `reducer_name = substrate.perception_walkway`, which has its own rung in
`orion/substrate_ladder_liveness.py`. The world-model `vision_embedding` group stays a room
embedding: walkway frames never touch `_last_perception_embedding_vector`. Since 2026-10-15
endogenous curiosity reads the walkway node like any other prediction-error node (live-data check
in `docs/superpowers/pr-reports/2026-10-15-walkway-street-into-mind-pr.md`). Since 2026-10-21 the
walkway is a world source in the two world-first contests (substrate broadcast and
orion-attention-runtime), eligible only at its own p99+ band by mid-rank
(`orion/schemas/attention_candidate.py` `ATTENTION_MIN_BAND_BY_NODE_ID`); the broadcast's salience
signals still skip it (`NO_ATTENTION_CONSUMER_NODE_IDS`). Set the key to `none` to fold the
walkway back into the room node.

**Missing input is missing, not 0.0 (2026-10-21).** Each tick publishes the latest scored frame
that arrived since the previous tick (taken and cleared, so a frame is never published twice).
When the input is missing -- embeddings stale (`embedding_staleness` 1.0, no embedding for 60 s),
baseline still warming, or no new scored frame -- the tick still writes the receipt and the graph
node (0.0, the field digester's refresh path), but marks the node
`prediction_error_missing_reason` (`stale` / `warming` / `no_scored_frame_since_last_tick`). A
marked node is never sampled into `substrate_node_prediction_error_history`, has no magnitude in the
broadcast (absent), and is omitted by the self-model freshness rule
(`orion/substrate/prediction_error_freshness.py` `STATUS_MISSING_INPUT`). Before this, 49 h with no
embeddings (2026-10-18..20) were recorded as calm 0.0 readings and skewed the 7-day percentile
window every attention contest ranks against. The latest frame, not the window peak: peak-hold
failed the metric gate (the 1.0 ceiling made the window max saturate in 10% of windows), see
`docs/superpowers/pr-reports/2026-10-21-camera-surprise-honest-input-pr.md`. A camera that stops
delivering for 15 min is carded by the ladder watch (`camera_input:cam0` / `camera_input:walkway`
rungs in `orion/substrate_ladder_liveness.py`, host cron every 10 min).

**Reading is one world-first candidate (2026-10-31).** When
`ATTENTION_WORLD_READING_ENABLED=true`, accepted `world_pulse_read_stage2` relationship-link
materializations from `substrate_graph_journal` are counted in a trailing 15-minute window against
their own seven-day minute grid. The candidate carries up to eight endpoint concept ids as evidence;
it does not score or rewrite the existing unscored link seeds. `world:chat` yields over it whenever
Juniper is busy, and the candidate is absent (not calm) if the journal query fails. A one-minute
in-memory cache bounds the read path. Set the flag to `false` and restart substrate-runtime to
disable it.

**Play is the third world candidate (2026-11-24, game company patch 4).** When
`ATTENTION_WORLD_PLAY_ENABLED=true` (ships on), `world:play` counts the minutes with player input on the
Retro service (every minute of a `retro_sitting` row, first to newest mask change) in a trailing 30-minute
window against its own seven-day minute grid (`orion/attention/world_first.py` `play_candidate`; the read is
`orion/attention/play_read.py`, shared with orion-attention-runtime, cached 30 s). It competes only while Orion
WATCHES the open sitting: the watch in force is not off and a look note was stored in the last 3 minutes (the rule
the replay chose, `scripts/analysis/replay_world_play.py`). It yields to `world:chat`; nothing makes reading yield to
it. An unreadable `retro_sitting` makes it absent, never calm. Its signal carries `retro_sitting:<id>`, and a game
line said while it holds the workspace answers that loop (`orion/grammar/act_ledger.py`). **Hunger (2026-11-25):** with
`ATTENTION_WORLD_PLAY_HUNGER_ENABLED=true` (ships on), a watched sitting does not need to be busy for its own week:
play is eligible and ranks by its pull, `1 - exp(-t / 90 s)`, t = time since this broadcast last gave play the win
in this sitting (or since the sitting began). A win resets it, so a short sitting gets a turn and a long one cannot
take over. The clock is in memory: after a restart a sitting's pull counts from its first input. `false` restores
the top-tenth rule.

**A feeling that wins attention (2026-12-30).** When the selected loop of a stored contest is `node:substrate.feeling`, the row says which change won (`frame.debug.world_first.feeling_transition_id`), and Redis `orion:feeling:won` hands its facts on once, for 40 minutes. orion-harness-governor and orion-durable-runs read it. A pulse that can not be named is logged as `substrate_feeling_won_unnamed`, never guessed. `FEELING_NOTICED_ENABLED=false` and a restart turn both off. Design: `docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md`.

**Reactions and Feeling, both off (2026-12-24, mind design steps 5 and 6).** `ATTENTION_REACTIONS_ENABLED=true` adds
one candidate, `thought:reaction`: the newest thing an organ or a replicant made of a thought that won attention, by its
stored citation (`orion/attention/reactions.py`). It names the thought it answers in `world_evidence`, wins once, and a chain
ends at two. `AROUSAL_SPELL_ATTENTION_ENABLED=true`: while Orion has been strained or engaged for longer than is usual for them, a
source that is only "high" for itself does not win (`orion/feeling/shift.py`, spec
`docs/superpowers/specs/2026-12-24-feeling-joined-design.md`); chat, alarms and a watched game are never held. Both need
`scripts/sql/2026-12-24_grant_mind_reactions_and_feeling.sql` first (then `2026-12-24_check_mind_reactions_and_feeling.sql`), and both change who wins, so neither goes on without
Juniper's yes, or while an attention winner test runs (the last one closed on 2026-12-24). A failed read logs `substrate_reactions_read_failed` or `substrate_arousal_spells_read_failed`
and changes nothing. On an old graph copy, which stores no `substrate_attention_broadcast_log` row, in the first tick of a new process, and after any tick that left none, neither
switch acts, and `substrate_attention_switches_held` says why (the row's `mind_joins_held` too, where there is a row). A tick that acted and then could not store its row logs one line, `substrate_attention_switches_acted_without_row`: whether its winner was stored, the switches, the winner, the feeling (level, why, `winner_without`, what it held), and the reaction (its ref, or `none`, `unread`, `off`). An empty `thought:reaction` says in its row what was read and left out. `substrate_reactions_read` says how many reactions were found and what was left
out, when that changes. `python scripts/analysis/mind_reactions_and_feeling.py trace|reactions|attention` reads what they did, or would do. `false` and
a restart turn them off.

**`world:chat` carries what Juniper said (2026-11-12).** The chat candidate's label is the fixed
text "Juniper is talking", so its open-loop id stays the same through a conversation (it used to
carry the message count, and each new message gave the conversation a new loop id). When a turn is
in the 15-minute window, the worker reads Juniper's newest turn (`fetch_latest_chat_turn`, the same
turn definition as the count) and puts a whitespace-collapsed excerpt of at most 200 characters,
its `chat_history_log` id, its time and the window count on the candidate's `evidence`. The
broadcast copies it to the winning loop's `provenance["world_evidence"]`; reverie renders it as her
words. It is evidence only: ranking, band and refs do not change. A failed read drops the excerpt,
never the candidate.

Where the excerpt is stored: it is part of the broadcast frame, so it is in the current snapshot
(`substrate_attention_broadcast_projection`), in `substrate_attention_broadcast_log` on every tick
chat wins (168 h retention), on the broadcast bus message (and the bus mirror, 24 h), and in the
reverie prompt. It is not in the world-first debug trace or any log line.

One id for all conversations: the fixed label gives `world:chat` one loop id
(`open-loop-3aa14b029771`) forever, not one per conversation, and reverie's 15-min
refractory treats chat as one theme. A Resolve or Dismiss has no effect on the contest (removed
2026-12-15; until then it hid a loop for 48 h). The old 1-message id, the most common, already worked this
way. Replay: `evals/run_world_chat_loop_id_replay.py --days 7`; after deploy add
`--stored-since <deploy time>` to check the stored ids directly.

**Ships shadow-only, default off, no consumer wired.** Deliberately **not** added to
`ACTIVE_INFERENCE_DOMAINS` or any capability edge in `config/field/orion_field_topology.v1.yaml`
in this patch (that file documents the node's existence in a comment only -- no `edges:` entry).
Unlike `SUBSTRATE_BUS_SYNAPTIC_TICK_ENABLED`/`SUBSTRATE_VISION_CHANNEL_TICK_ENABLED`/
`SUBSTRATE_CODEBASE_DELTA_LISTENER_ENABLED` above, this flag has **not** been given Juniper's
explicit go-ahead to flip true yet.

**NOT YET VERIFIED -- required before flipping the flag or wiring any consumer** (metric quality
gate step 4; same two-phase pattern `bus_synaptic_prediction_error` used -- ship shadow, wait,
verify by hand later):

(a) does `prediction_error` reach a genuine near-zero rest point on a verified-static camera
window, confirmed by pulling raw per-tick scores by hand from
`substrate_perception_embedding_baseline`/the receipt log, not by eyeballing aggregate variance;
(b) does it fire (score clearly above that rest point) on at least one transition
`orion-vision-window`'s existing label-habituation gate already called a stable scene -- the design
doc's own explicit requirement to measure this side-by-side before it earns a place;
(c) run the successive-value geometric-ratio check on the persisted `embedding_staleness` channel
specifically to rule out a silent decay-to-zero artifact -- the `node:substrate.route` incident
CLAUDE.md section 0A names, caught only by pulling raw history and checking the exact ratio
between successive values by hand, not by eyeballing the aggregate.

## World-model publish tick

`SUBSTRATE_WORLD_MODEL_PUBLISH_TICK_ENABLED` (default `false`). The first real producer for
`orion:exec:request:WorldModelService` (`services/orion-world-model`, PR #1775/#1861) --
previously only a manual test-publish CLI
(`services/orion-world-model/scripts/publish_test_task.py`) issued requests. Producer:
`app/world_model_features.py` (pure feature assembly) + `app/worker.py`'s
`_world_model_publish_tick`/`_world_model_publish_tick_loop` (bus publish, async -- not
`asyncio.to_thread`-dispatched like most ticks in this file, since the only real work is an
in-memory assembly plus `bus.publish`, both already async-safe).

**Single step per request, not a buffered rolling window.** `WorldModelService.__init__`
(`services/orion-world-model/app/main.py`) holds no session/window cache across requests --
every request is built fresh from `payload.trajectory` -- so this tick publishes one
`WorldModelTrajectoryStepV1` per tick, gated by
`SUBSTRATE_WORLD_MODEL_PUBLISH_TICK_INTERVAL_SEC` (default 30s).

**Honesty split -- which of the six feature groups are real vs. zero-filled, every tick** (CLAUDE.md
"no empty-shell cognition": a schema-valid payload with meaningless content is not success, so this
must be flagged in `payload.meta`, not hidden):

| Group | Status | Source |
|---|---|---|
| `execution_context` | **Always zero-filled** (since 2026-11-24) | Its only real slot was the execution prediction-error scalar, retired with `node:substrate.execution` (#3576). The dim (16) is unchanged so the world-model consumer is unaffected. |
| `temporal` | **Real** | Pure function over wall-clock time (`world_model_features.temporal_features`): hour-of-day/day-of-week/minute-of-hour sin/cos pairs + tanh-squashed session-elapsed time. |
| `vision_embedding` | **Real when available and correctly dimensioned; zero-filled + flagged otherwise** | See "Unresolved vision-embedding dim" below. |
| `biometrics` | **Always zero-filled** | The real biometrics numeric vector lives in `orion-field-digester`, not cheaply reachable from this process per CLAUDE.md section 5's service-boundary rule. This is a different signal from `node:substrate.biometrics`'s own prediction-error *scalar* (which this worker does compute) -- that scalar is deliberately not folded into `execution_context` either; see `world_model_features.py`'s module docstring. |
| `affect` | **Always zero-filled** | Orion's own affect has no producer anywhere in this repo as of this patch. |
| `memory_pointers` | **Always zero-filled** | Memory-pointer vectors are an unbuilt design. |

`payload.meta` names exactly which groups were zero-filled this tick
(`zero_filled_groups`), which `execution_context` domains were real
(`real_execution_context_domains`), and the vision-embedding source
(`vision_source`: `real` / `unavailable` / `dim_mismatch` / `stale`, plus
`vision_dim_observed`/`vision_dim_configured` on a mismatch and `vision_embedding_age_sec` whenever
an embedding was actually cached) -- so a downstream reader (or a human inspecting the bus) never
mistakes a zero vector for a real "nothing is happening" reading.

**`transport` is deliberately excluded from `execution_context`.** `transport_prediction_error()`
is a retired metric -- excluded from `ACTIVE_INFERENCE_DOMAINS` since 2026-07-26 because it measures
a narrow 2-Redis-Stream `world_pulse` census, not real inter-service bus traffic (CLAUDE.md 0A "kill
means kill" -- confirmed live 2026-07-26 that its tick kept running and winning real budget slots in
`orion/substrate/endogenous_curiosity.py` even after every *other* consumer had already excluded it).
Wiring a known-dead signal into this brand-new consumer would repeat that exact mistake.

**Unresolved vision-embedding dim -- do not guess a fix.** `SUBSTRATE_WORLD_MODEL_DIM_VISION_EMBEDDING`
(default 512, mirroring `services/orion-world-model/app/settings.py`'s own `WM_DIM_VISION_EMBEDDING`
default) was never verified against the real deployed SigLIP2 profile
(`google/siglip2-so400m-patch14-384` on `orion-vision-host`, profile `embed_image`). As of this patch
that profile has never actually been exercised on athena (no HF model cache under
`/mnt/telemetry/models/vision/hf` in the container, zero pubsub history) -- there is no live number to
check yet, so this patch does not hardcode a "corrected" dim guess (e.g. 1152); that would just trade
one unverified constant for another. Instead, `world_model_features.build_vision_embedding_group`
compares the real observed embedding vector's length to the configured dim at publish time:
match -> use it (`vision_source="real"`); missing -> zero-fill (`"unavailable"`); length mismatch ->
zero-fill **and** log a WARNING naming both the observed and configured dims (`"dim_mismatch"`). The
first time a real embedding actually flows through, this either silently confirms the config is right
or surfaces the real number for a human to fix -- instead of crashing the tick or sending
`orion-world-model` a shape its own `trajectory_steps_to_tensors` (`app/main.py`) would reject anyway
(that check is stricter: it raises `ValueError` on any dim mismatch across any of the six groups,
not just vision).

**Vision embedding source.** The real vector is only available if
`SUBSTRATE_PERCEPTION_PREDICTION_ERROR_TICK_ENABLED` (P2, see the section above) is also on --
`_handle_perception_prediction_error_message` is the only place that decodes
`orion:vision:artifacts` and caches the actual embedding vector
(`self._last_perception_embedding_vector`, added by this patch; the P2 tick itself previously only
ever cached the timestamp/stream_id/score, never the raw vector). If P2 is off, this group is always
`"unavailable"` and zero-filled -- not a bug, an honest reflection of no cached vector existing.

**Vision-embedding staleness floor** (`SUBSTRATE_WORLD_MODEL_VISION_EMBEDDING_MAX_AGE_SEC`, default
120s -- 4x `SUBSTRATE_PERCEPTION_PREDICTION_ERROR_TICK_INTERVAL_SEC`'s own 30s default). Review
finding: an earlier draft of this patch compared dimension only, never age -- so a P2 listener outage
(this repo has a documented 21h vision-host outage precedent, `project_vision_host_vram_outage_and_
gate_2026-08-21`) would have kept publishing `vision_source="real"` off an arbitrarily stale cached
vector forever, with no age field anywhere in `meta` for a downstream reader to catch it. That is
exactly the "decayed value indistinguishable from real" failure class CLAUDE.md's metric-quality-gate
item 4 names by name. `build_vision_embedding_group` now checks `self._last_perception_embedding_at`
against `now` before checking dimension at all -- an embedding older than the configured floor
zero-fills with `vision_source="stale"` and a `vision_embedding_age_sec` field, regardless of whether
its dimension happens to still be correct.

**Real cross-service dim coupling, not automatically enforced.** `SUBSTRATE_WORLD_MODEL_DIM_*` must
match `services/orion-world-model/app/settings.py`'s `WM_DIM_*` on whatever host runs that service
(circe as of this patch). A mismatch is caught defensively for `vision_embedding` only (see above);
the other five groups are rejected outright by `orion-world-model`'s own `trajectory_steps_to_tensors`
(`ValueError`, logged there as `error_code="bad_trajectory"` in the (unused, since this producer sets
no `reply_to`) reply payload) if an operator changes one side's dim without the other.

**Activation.** `SUBSTRATE_WORLD_MODEL_PUBLISH_TICK_ENABLED=true` on whichever host runs
`orion-substrate-runtime` (athena as of this patch), then rebuild + restart the container (see
"Restart required" in this patch's PR report -- new code, not just a config flip, so the image must
be rebuilt regardless of the flag's value).

## Downstream of this service: Layers 6-11

This service (Layers 1-5: grammar events → reducers → `substrate_field_state` via
`orion-field-digester`) is the root of a full substrate ladder. Each layer below is its
own service, one Postgres table, one poll loop. This section documents the whole chain
so nobody has to re-derive it from scratch again — see the 2026-07-12 archaeology in
`docs/notes/2026-07-12-metrics-swamp-arsonist-review.md` for how this was traced.

```text
L1-5  substrate_field_state          orion-field-digester        (this service's output)
  |     decay 0.92/tick, node/capability lattice, real biometrics + cortex-exec receipts
  v
L6    substrate_self_state           orion-self-state-runtime    "how is Orion doing"
  |     13 named 0-1 dimensions, memoryless recompute every 2s (see below)
  v
L7    (retired 2026-11-07)          proposals: each real act starts itself (want market)
  v
L8    (retired 2026-11-07)          policy: becomes the want market's consent gate
  v
L9    (retired 2026-11-07)          dispatch: the act ledger grades every real act
  v
L10   (retired 2026-11-04)          the act ledger grades every real act; world-action
                                                                   scoring runs in orion-sql-writer
  v
L11   (retired 2026-11-04)          killed outright
```

Each layer's own README states its literal `X + Y -> service -> Z` data flow; this
diagram just makes the whole chain visible in one place. Whether L11's output actually
changes anything a human or Orion would notice (vs. terminating in Hub debug tiles) was
still an open question as of 2026-07-12 -- verify live before assuming either way.

### L6 (`SelfStateV1`) metric shape and mechanics

**Historical (retired).** Producer deleted 2026-07-22; the schema module and every
remaining reader (brain-frame `self_state` region, causal-geometry
`self_state_predictions` source) were removed 2026-10-07. Kept below as a record.

Schema: `orion/schemas/self_state.py` (deleted). Computation: `orion/self_state/{builder,scoring,
prediction}.py`. Tuning surface: `config/self_state/self_state_policy.v1.yaml` (weights,
channel->dimension map, thresholds -- config, not code).

**How a score is built:** raw named channels (`cpu_pressure`, `execution_load`,
`staleness`, `repair_pressure`, ...) come from `substrate_field_state` node/capability
vectors and from attention targets' channels (weighted by
`salience x attention_target_weights[target_kind]`), merged by `max()`. Those channels
route into dimensions via `policy.channel_dimension_map`, again via `max()` when several
channels land on one dimension. A few dimensions get bespoke formulas on top:

| Dimension | Formula |
|---|---|
| `coherence` | `Σ(stabilizing_channel × weight) − 0.25×Σ(penalty_channels)` |
| `uncertainty` | `overall_salience × (1 − coherence)` |
| `field_intensity` | `0.6×overall_salience + 0.4×recent_perturbation_saturation` |
| `agency_readiness` | `coherence − 0.25×execution_p − 0.35×reliability_p − 0.25×uncertainty − 0.15×resource_p` |
| `resource/execution/reasoning/reliability/continuity/introspection/social_pressure` | pure channel-map `max()`, no extra math |
| `policy_pressure` | hardcoded `0.0`, always (see Known issues) |
| `transport_integrity` (conditional 13th dim) | separate formula from field `capability:transport` hints, gated by `ENABLE_TRANSPORT_SELF_STATE_INFLUENCE` |

`overall_intensity` = weighted average of the 12 core dims per `dimension_weights`.
`overall_condition` buckets `overall_intensity` via `condition_thresholds`
(quiet/steady/loaded/strained/unstable).

**How it evolves tick-to-tick:** Layer 6 itself is memoryless -- every poll
(`SELF_STATE_POLL_INTERVAL_SEC=2.0`) fully re-derives from the current field+attention
snapshot. Decay lives one layer down (this service, `BIOMETRICS_FIELD_DECAY_RATE`), not
here. The only inter-tick state Layer 6 keeps is:

- **Trajectory**: per-dimension delta vs. `previous_self_state` (age-gated ≤300s), kept
  if `|delta|≥0.02`; weighted net delta vs. `trajectory_threshold=0.03` →
  `improving/degrading/stable`.
- **Prediction/surprise** (`orion/self_state/prediction.py`): each tick emits a naive
  one-step linear extrapolation (`score + last_delta`). Next tick compares actual vs.
  that prediction → `prediction_error_scores` (kept if ≥0.01), and
  `overall_surprise = max(...)` (deliberately max, not mean -- one badly-mispredicted
  dimension is enough to call the whole self "surprised"). This is the real
  predictive-coding mechanism in the ladder and feeds the `predictive` drive downstream.

Retention: `SELF_STATE_RETENTION_HOURS=72`, pruned hourly.

### Known issues in the L6 metric shape (2026-07-12 audit)

- **`policy_pressure` is a dead dimension** -- full schema slot, `0.00` weight in the
  policy, hardcoded `0.0` in `builder.py`, no producer anywhere. Keyword-cathedral entry:
  a label with zero runtime behavior.
- **`confidence` and `reasons` carry no per-dimension signal.** Every dimension in a
  given tick gets the *same* `overall_confidence`
  (`0.5 + 0.5×(len(dominant_targets)/5)` -- a proxy for "how many attention targets
  fired," unrelated to the specific dimension), and `reasons` is the fixed template
  `f"{dim_id} from field+attention channel synthesis"` for all 13 dimensions. Anything
  reading these fields expecting real differentiation is reading a constant.
- **`transport_integrity` doesn't affect `overall_intensity`.** It's not in
  `ALL_DIMENSION_IDS` or `dimension_weights` -- a display-only side channel dressed as a
  13th dimension.
- **`max()`-everywhere aggregation likely explains the "resource_pressure saturated at
  1.0" finding** from the scarcity-economy audit
  (`docs/notes/2026-07-12-metrics-swamp-arsonist-review.md`). `resource_pressure` is fed
  by `max(cpu_pressure, gpu_pressure, memory_pressure, disk_pressure, thermal_pressure,
  "pressure", transport_pressure)`, both at the channel-merge stage and again at the
  channel→dimension mapping stage. Any single spiking channel pins the whole dimension
  to 1.0 regardless of the other six being calm -- `resource_pressure` currently measures
  "worst channel," not an aggregate, everywhere it's computed this way.

## Brain Frames

`SubstrateBrainFrameV1` snapshots are persistent, visual readouts of substrate state at
5-second intervals (configurable). Frames assemble _regions_ from independent signal sources,
each individually live-verified against real running data before being wired in (2026-07-28):

| Dimension | Source | Computation | Live-verified variance |
|-----------|--------|-------------|-------------------------|
| `node_kind` | graph | max activation per node category | **Ceiling-pinned** (0.9687–1.0 over 2min) — display only, not a good driver |
| `lane` | reducer health | freshness + backlog composite | **Pinned regardless of `max()`/`min()`** — a dead reducer lane (`chat_grammar`, 70h+ stale) is either masked (`max`) or becomes a permanent floor (`min`) |
| `self_state` | Postgres `substrate_self_state` | 13-dim projection read | **Dead.** Zero producer since the 2026-07-22 SelfStateV1 burn (confirmed in `orion-consolidation-runtime/app/store.py`) — this dimension never emits a region. **Removed from the brain-frame contract 2026-10-07.** |
| `honesty_metrics` | Active Inference | `prediction_error_confidence`, no transform beyond clamp+threshold | **Real, live.** 0.7929–0.9935 over a real 2-minute window |
| `field_anomaly` | mood-arc encoder (orion-field-digester) | `recon_loss` | **Retired 2026-12-02** (#4310): v4 flagged 100% of windows every day; listener, region and schema value removed |

**`honesty_metrics` / `prediction_error_confidence`:** computed live in `_brain_frame_tick()`
by calling `orion.substrate.attention_self_model.reduce_attention_self_model()` — a pure
function that, before this wiring, was called only by offline analysis scripts
(`scripts/analysis/measure_ast_hot_reducer.py`), never in any live service. Its
`prediction_error_by_domain` input is built by `_brain_frame_prediction_error_by_domain()`
from the same node snapshot the tick already fetches for `node_kind` regions (zero extra
I/O) — reading back the `metadata['prediction_error']` that `_write_prediction_error_node()`
durably upserts per Active-Inference domain (`node:substrate.<domain>`,
`SUBSTRATE_WRITE_PREDICTION_ERROR_NODES=true`). An earlier version of this wiring passed
`AttentionBroadcastProjectionV1` (`load_attention_broadcast()`) instead — a real object, but
one with no `prediction_error_confidence` field at all, so the region silently never emitted
until this was caught and fixed. **Scope caveat (2026-08-20):** this is an overall-systemic-calm
reading (`1 - mean(prediction_error)` across domains), live-measured to be *anti*-correlated with
whether `predicted_shift` (this same tick's own "what's about to change" claim) turns out correct
— see the item-5 finding above. Displaying it as "honesty" is accurate to what it actually measures
(is the system's overall predictive state calm) but would be misleading if read as "how much to
trust the current predicted_shift claim."

**`field_anomaly` / mood-arc encoder -- retired 2026-12-02 (#4310):** the listener on
`orion:field_channel:anomaly_score`, the cached score, `FIELD_CHANNEL_ANOMALY_SCORE_CHANNEL`,
`_field_anomaly_regions()` and the `"field_anomaly"` value of `BrainRegionV1.dimension` were all
removed with their producer, orion-field-digester's anomaly scorer, after its v4 encoder marked
100% of windows anomalous every day. Frames already in `substrate_brain_frame_log` may still
carry a `field_anomaly` region; they are read back as plain dicts and the Hub rail no longer
selects that dimension.

**Dropped candidates, all live-checked before being rejected:** `self_state` (dead producer),
`node_kind`/`lane` region aggregates via both `max()` and `min()` (ceiling/floor-pinned against
real data — `max()` masks a genuinely dead lane, `min()` just relocates the pin to that same
dead lane), raw `bus_synaptic` `gap_zscore` (not independent — it's already one of
`honesty_metrics`' 5 input domains). Full trace, including the live numbers behind each
rejection: `docs/superpowers/specs/2026-07-28-spark-introspector-retirement-and-honest-
substrate-convergence.md`.

Frames live in `substrate_brain_frame_log` (24-hour retention, 5s cadence) and are exposed
read-only via orion-hub's `/api/self-brain/frames/` endpoints. The Self-Brain tab renders all
five dimensions above (including the pinned/dead ones, disclosed as such). The old `/spark/ui`
substrate-state page that drew three of these signals as a synthwave grid was retired 2026-11-25; the
Hub's drawer is now the Inner Sky (`services/orion-hub/static/inner-sky.html`), which draws stored rows.

**Frame storage / sampling:** Full node/edge graph samples are included (best-effort
decoration, no continuity guarantee across frames). Regions are the trackable spine.

### Downstream drive taxonomy overlap — RESOLVED BY DELETION, not unification (2026-07-30)

This section used to describe two independently-computed drive-pressure vectors
over the same 6-key taxonomy (`coherence, continuity, capability, relational,
predictive, autonomy`): `orion/spark/concept_induction/drives.py`'s `DriveEngine`
and `orion/autonomy/reducer.py`'s `AutonomyStateV2`. Neither exists anymore.
`AutonomyStateV2`'s reducer was already retired 2026-07-16 (its call site deleted
outright, no flag); `DriveEngine` and the rest of the drive-pressure/goal-generation
system were deleted 2026-07-30 (`chore/delete-orion-drives`, PR #1486), following
through on `orion/sentience_striving_program/README.md` §8's halt. The "merge or
keep separate" question this section used to pose never got answered — the whole
question became moot once both sides were deleted instead. `orion/autonomy/
signal_drive_map.py` (the shared taxonomy config both used to import) is also
deleted.

## Chat prediction error v3, gateway failure floor (2026-09-29)

(History. `chat_prediction_error()` and its replay script were deleted 2026-11-13, PE suite rebuild
step 6; see "Chat-turn surprise node" above.)

- `chat_prediction_error()` averages over only the turns a batch touched (definition v3,
  same fix route got in v2). v2 averaged over every stored turn (~1,700, never evicted),
  so a new turn's change was divided by the whole history and the variance floor set the
  score on 55% of turns. `_CHAT_PREDICTION_ERROR_MIN_VARIANCE` re-derived for the v3 scale
  (3e-5). Deploy step: zero the projection's EWMA fields with
  `services/orion-sql-db/manual_migration_chat_projection_pe_baseline_v3_reset.sql`.
- `llm_inference` reducer: `inference_failure_pressure` is a rolling 600 s reading with the
  RPC delivery bridge's floor (failures / max(attempts, 10), 0 below 2 failures), worst of
  node-pooled and per-worker; the per-window history lives on
  `LlmInferenceProjectionV1.recent_windows`, and each receipt's `after.failure_window`
  names the counts and scope behind the number.
- Replays: `scripts/analysis/replay_route_chat_prediction_error_definitions.py`,
  `scripts/analysis/replay_llm_inference_failure_window.py`; numbers in
  `docs/superpowers/pr-reports/2026-09-29-attention-input-honesty-pr.md`.

## Prediction-error definition v2 for route and chat (2026-09-25)

- `route_prediction_error()` averages its decision-mismatch rate over only the runs a batch
  touched (new, or changed since `prev`). v1 averaged over every run in the 24h projection
  (~600-800), so one flip read ~0.0003 and route could never read non-calm.
- `chat_prediction_error()` diffs `conversation_load` and `repair_pressure` only;
  `topic_coherence` (`1 - repair_pressure`) is deleted from `compute_chat_pressure_hints()`.
- Every prediction-error receipt carries `after.definition_version`
  (`orion/schemas/prediction_error_definitions.py`) so the attention runtime restarts
  Candidate A's baseline for a domain whose formula changed.
- Before/after replay over the live projections:
  `scripts/analysis/replay_route_chat_prediction_error_definitions.py`; numbers in
  `docs/superpowers/pr-reports/2026-09-25-route-pe-touched-runs-and-topic-coherence-pr.md`.


## Street events -> workspace attention (`node:substrate.street`, 2026-10-20)

Spec: `docs/superpowers/specs/2026-10-20-street-continuity-handoff-design.md` section 6.
Pure rules: `orion/substrate/street_attention.py`.

- **Listener:** `SUBSTRATE_STREET_EVENTS_CHANNEL` (`orion:vision:street:events`,
  `StreetEventV1`) via `run_subscription` (resubscribes after a drop; shown in `/health`
  `listeners` as `substrate_street_events_listener`).
- **Gate:** `doorbell_ring` always passes (it still uses up the hourly budget). Every other
  kind needs `p_value < 0.05`, every camera in `stream_ids` up (a frame seen on
  `orion:vision:artifacts` within `SUBSTRATE_STREET_CAMERA_UP_MAX_AGE_SEC`, 600 s; recorded by
  the perception listener, so with `SUBSTRATE_PERCEPTION_PREDICTION_ERROR_TICK_ENABLED=false`
  every non-ring event is refused as `camera_unseen`), and fewer than
  `SUBSTRATE_STREET_ATTENTION_MAX_PER_HOUR` (4) passes in the trailing hour. No event-level
  "unusual for the hour" reading exists yet, so the event's own `p_value` stands in for it.
- **Node:** every `SUBSTRATE_STREET_ATTENTION_TICK_INTERVAL_SEC` (30 s) and on every pass,
  `prediction_error` = the strongest passed salience inside `SUBSTRATE_STREET_ATTENTION_HOLD_SEC`
  (90 s), else a real 0.0. Nothing is written while the listener is down or no street camera
  (walkway, doorbell) sent a frame recently (after one closing 0.0 if a hold just ended), so
  attention reads the node absent, not calm. The
  node is an outside-world source (`is_world_source_id`) and is fenced from endogenous curiosity.
- **Trace:** one `substrate_street_event kind=... salience=... verdict=pass|block reason=...
  correlation_id=...` line per event; `substrate_street_attention_won` when the broadcast's
  coalition contains the node; counters under `/health` -> `street_attention`. A passed event's
  correlation id rides on the node (`contributing_turn_ids`) into the broadcast's
  `attended_node_ids`.
- **Handoff surprise (`street_handoff`):** one raw reading per `handoff_met|late|missed`:
  `-ln(p_value)` nats (p floored at 1e-6). Calibrated rest point: mean 1 nat, variance 1 (`-ln U`
  is Exponential(1)). Scored against a fixed EWMA (alpha 0.2, variance floor 1e-3) and logged as
  `handoff_surprise_z`; not stored.
- **Kill switch:** `SUBSTRATE_STREET_ATTENTION_ENABLED=false` (no listener, no writes), or add
  the id to `NO_ATTENTION_CONSUMER_NODE_IDS`.

## Cabinet warming -> workspace attention (attend-to-act loop, 2026-10-01)

`SUBSTRATE_CABINET_HEAT_ATTENTION_ENABLED` (OFF; Juniper flips): every 30 s writes
`node:substrate.cabinet`'s `prediction_error` = the cabinet warming error
(`orion/autonomy/cabinet_heat.py`: non-zero only while elevated AND rising >= 0.5 C / 15 min, via the
shared `orion.hardware_watch.rules.cabinet_rise_c`), so the existing dynamics engine admits it to the
broadcast. Replay: `scripts/analysis/replay_attention_eligibility.py --hours 72`.


## Strain news -> workspace attention (strain loop Part 2, 2026-10-20)

Spec: `docs/superpowers/specs/2026-10-20-strain-loop-design.md` Part 2. Pure rule:
`orion/regulation/strain_news.py`.

`SUBSTRATE_STRAIN_ATTENTION_ENABLED` (ON) runs a tick every
`SUBSTRATE_STRAIN_ATTENTION_TICK_INTERVAL_SEC` (30 s). It reads Redis `orion:regulation:latest`
(judged by `orion.regulation.arousal_view`) and writes `node:substrate.strain`'s `prediction_error`:

- **1.0 on a strain news event.** Onset (the level turns strained), escalation (a new strain cause
  joins the episode, or the cabinet first crosses critical 34 C in the episode), reminder (still
  strained 30 min, 1 h, 2 h, 4 h, 8 h, then every 8 h after the onset was sent). At most 8 per local
  day (`ORION_SITUATION_TIMEZONE`), at least 30 min apart; reminders may not take the last 2 slots.
  An escalation blocked by the daily cap is carried to the next local day and sent if it still holds.
- **Nothing for 300 s after an event**, so the 1.0's age is the event's age. World-first treats the
  node as event-written (glossary `absent_means` starts "only written"): it fades and stops competing
  at the 300 s orienting window.
- **0.0 on every other tick with a known reading.** World-first needs 200 readings in 7 days before
  it can call any value unusual. A node written only on events (<= 56 a week) would never compete.
- **Nothing while the reading is unknown or stale.** Unknown is never strain and never relief.

The strain level itself never competes for attention. Each event is also written straight to
`substrate_node_prediction_error_history`. After a restart the tick rebuilds the budget from those
rows (`seed_state`), so an onset that was already sent is not sent again. Until the node has 200
history rows, the tick writes only 0.0 and sends no event (log `substrate_strain_news_tick_warming`).

Logs: `substrate_strain_news_event kind=... episode_since=... causes=... events_today=...`,
`substrate_strain_news_tick_completed ...`, `substrate_strain_news_tick_unmeasured reason=...`.

Budget replay (exit 1 on any day over 8 events, 3 % of ticks, or 10 % taken from other winners):
`python scripts/analysis/replay_strain_news.py`.

### Follow-ups from reading resonance

The existing curiosity tick reads accepted resonance receipts with `explore_next` and real landed/cited atlas IDs. It offers at most four unscored `concept_expand` candidates per tick. `source:reading_resonance` and the result ID identify their provenance; persisted candidate notes prevent reminting during the bounded retention window. Rows without graph anchors are filtered before the SQL limit so they cannot starve usable follow-ups. This adds no ranking score and does not assert a graph relationship.

Apply `manual_migration_reading_resonance.sql` before rollout. Missing tables/stores log a source failure without stopping ordinary curiosity seeds. [Implementation report](../../docs/superpowers/pr-reports/2026-11-11-reading-resonance-runtime-pr.md).
