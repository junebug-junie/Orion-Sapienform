# Orion Topic Foundry (Phase 1)

Spec-driven service for building topic artifacts (runs, segments, model registry) without implicit training on startup.

Also publishes a bus-native `SystemHealthV1` heartbeat to `orion:system:health` every
`HEARTBEAT_INTERVAL_SEC` (default 10s), independent of the drift daemon's own bus usage.

## Endpoints
- `GET /health` — process liveness.
- `GET /ready` — dependency checks (Postgres, embedding endpoint, model dir).
- `GET /capabilities` — supported modes and defaults for UI clients.
- `POST /datasets` — register a dataset spec.
- `GET /datasets` — list datasets.
- `POST /datasets/preview` — preview derived documents (time-gap windowing).
- `POST /models` — register a model spec.
- `GET /models` — list models.
- `GET /models/{name}/versions` — list model versions.
- `GET /models/{name}/active` — fetch the active model (if any).
- `POST /models/{model_id}/promote` — promote or demote a model stage.
- `POST /runs/train` — start a training run.
- `GET /runs` — list recent runs (legacy response).
- `GET /runs?limit=20&offset=0&format=wrapped` — paginated run summaries with filters (`status`, `stage`, `model_name`).
- `GET /runs/{run_id}` — poll run status.
- `GET /runs/compare?left_run_id=...&right_run_id=...` — compare run stats and top aspect diffs.
- `GET /segments?run_id=...` — list segment records.
- `GET /segments?run_id=...&include_snippet=true&include_bounds=true` — include snippet/char counts and time bounds.
- `GET /segments?run_id=...&limit=200&offset=0&format=wrapped` — paginated segments with limit/offset and total.
- `GET /segments?run_id=...&q=...&sort_by=friction&sort_dir=desc` — search and sort segments (searches title/aspects/snippet).
- `GET /segments/facets?run_id=...` — facets for aspects/intents/friction buckets.
- `GET /segments/{segment_id}/raw` — segment provenance (row_ids/timestamps).
- `POST /runs/{run_id}/enrich` — enrich segments for a run.
- `GET /segments/{segment_id}` — segment record including enrichment fields.
- `GET /topics?run_id=...&limit=200&offset=0` — list topic clusters for a run.
- `GET /topics/{topic_id}/segments?run_id=...&limit=200` — list segments for a topic.
- `GET /topics/{topic_id}/keywords?run_id=...` — list topic keywords.
- `POST /drift/run` — run a drift check against the active model. `window_label` (optional,
  defaults to `"custom"`) tags the resulting row/alert.
- `GET /drift?model_name=...` — list drift records (includes thresholds, deltas, topic share
  snapshots, and each record's `window_label`).

### Drift bands

`TOPIC_FOUNDRY_DRIFT_DAEMON=true` runs a background loop (`drift_daemon_loop`,
`TOPIC_FOUNDRY_DRIFT_POLL_SECONDS` cadence, default 900s) that checks every *active*
model against `TOPIC_FOUNDRY_DRIFT_BANDS` -- `label:hours` pairs, comma-separated,
default `daily:24,weekly:168,monthly:720`. Added 2026-09-04: a single 24h window was
too noisy against a sparse, bursty personal chat corpus (real days with zero
messages, others with a lot), so wider bands smooth over that while daily stays
available for anyone who wants the twitchier signal. Each band writes its own
`topic_foundry_drift` row, distinguished by `window_label` (a real column, not
inferred from `window_end - window_start`).

`run_drift_check()` is synchronous (blocking HTTP to the embedder, joblib loads,
HDBSCAN predict) with no internal awaits -- the daemon loop runs it via
`asyncio.to_thread()` so a tick (now up to `len(bands) x active_model_count` checks)
doesn't block this process's event loop, and therefore doesn't block `/health` or any
other request this service serves while a tick is in flight. Confirmed live: without
the thread offload, a 2-model x 3-band first tick left the service refusing all HTTP
connections for 2+ minutes.
- `GET /edges?run_id=...` — list KG edges for a run.
- `GET /kg/edges?run_id=...&q=...&predicate=...&limit=...&offset=...` — list KG edges with filters.
- `GET /events?limit=...&offset=...&kind=...` — list recent run/enrich/drift alert events.

**KG edges: bus publish retired 2026-07-28, HTTP consumption is now the only live path.**
`app/services/kg_edges.py::generate_edges_for_run()` computes real, LLM-enriched typed edges
(`mentions`/`asks_about`/`claims_about`/`next_step`) from each run's enriched segments and
persists them to Postgres (this is what `GET /edges`/`GET /kg/edges` above serve) — that part
is unchanged. It used to *also* publish every batch on `orion:kg:edge:ingest.v1`
(`KgEdgeIngestV1`), but that channel had zero live consumers going back to at least
2026-07-17 (`orion-rdf-writer` never actually subscribed to it despite being declared as one;
`orion-graphdb` never existed as a real service at all). The publish call, the channel
declaration in `orion/bus/channels.yaml`, and the `KgEdgeIngestV1`/`KgEdgeIngestItemV1`
schemas are all removed as of this date — `orion-hub`'s Concept Atlas ingestion now pulls
`mentions`-predicate edges directly via `GET /kg/edges` instead (see
`services/orion-hub/README.md` §5.5 and `orion/substrate/adapters/topic_foundry.py`'s module
docstring). `asks_about`/`claims_about`/`next_step` are unaffected by any of this (they never
had a bus consumer either, and still don't) — they remain queryable via the two GET routes
above, just not wired into the substrate graph yet.

**`POST /runs/{run_id}/enrich` is now called automatically (2026-07-28).** Confirmed live
that day: `topic_foundry_segments` had 0 of 22 rows ever enriched — nothing in this codebase
had ever called this endpoint; it was purely manual/operator-triggered before now, meaning
none of the KG edges described above (including the `mentions` edges Concept Atlas now
consumes) had any real data to work with. `orion-hub`'s scheduler
(`services/orion-hub/scripts/main.py`'s `substrate_topic_foundry_scheduler_task`) now calls
it for the latest completed run on each tick, gated by its own
`SUBSTRATE_TOPIC_FOUNDRY_ENRICH_ENABLE` flag (**`true`**, flipped on live 2026-07-28 per
explicit operator go-ahead — see `services/orion-hub/README.md` §5.5). `force=False` on
every call, so repeat ticks only process segments with no prior enrichment
(`enriched_at IS NULL`), never re-enriching the same segment.

## Required env vars
- `SERVICE_NAME`, `SERVICE_VERSION`, `NODE_NAME`, `LOG_LEVEL`
- `PORT`
- `TOPIC_FOUNDRY_PG_DSN`
- `TOPIC_FOUNDRY_EMBEDDING_URL`
- `TOPIC_FOUNDRY_COSINE_IMPL`
- `TOPIC_FOUNDRY_MODEL_DIR`
- `TOPIC_FOUNDRY_LLM_BUS_ROUTE`
- `TOPIC_FOUNDRY_LLM_TIMEOUT_SECS`
- `TOPIC_FOUNDRY_LLM_MAX_CONCURRENCY`
- `TOPIC_FOUNDRY_LLM_USE_BUS`
- `TOPIC_FOUNDRY_CORTEX_REQUEST_CHANNEL`
- `TOPIC_FOUNDRY_CORTEX_RESULT_PREFIX`
- `TOPIC_FOUNDRY_LLM_ENABLE`
- `TOPIC_FOUNDRY_TRAIN_DEDUP_COMPLETE_WINDOW_SECS` (default 86400 = 24 h; see "Repeat-work guards")
- `ORION_BUS_ENABLED`, `ORION_BUS_URL`
- `TOPIC_FOUNDRY_DRIFT_DAEMON`, `TOPIC_FOUNDRY_DRIFT_POLL_SECONDS`, `TOPIC_FOUNDRY_DRIFT_WINDOW_HOURS`

## Model lifecycle
The model registry supports staged lifecycle events. Use `POST /models/{model_id}/promote` with a target
stage of `candidate`, `active`, or `archived`. Promoting a model to `active` automatically demotes any
other active model with the same name to `candidate` and records the transition in
`topic_foundry_model_events` for auditability.

## Artifact layout
```
${TOPIC_FOUNDRY_MODEL_DIR}/
  registry/{model_name}/versions/{version}/
    model/clusterer.joblib
    model_meta.json
    settings.json
    manifest.json
  runs/{run_id}/
    run_record.json
    documents.jsonl
    segments.jsonl
    boundary_judgements.jsonl
    segments_enriched.jsonl
    enrichment_meta.json
    topics_summary.json
    topics_keywords.json
    stats.json
```

## Smoke scripts
Run from repo root:
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_health.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_preview.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_train_and_poll.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_enrich.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_llm_segmentation.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_drift.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_drift_list.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_kg_edges.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_kg_edges_list.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_events.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_capabilities_and_snippets.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_runs_and_segments_paging.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_facets_and_search.sh`
- `services/orion-topic-foundry/scripts/smoke_topic_foundry_topics.sh`

Environment overrides (common):
- `TOPIC_FOUNDRY_BASE_URL` (default `http://localhost:${PORT}`)
- `PORT` (default `8615`)
- `START_AT`, `END_AT`, `LIMIT`, `MIN_DOCS`, `TIMEOUT_SECS`, `SLEEP_SECS`

## Troubleshooting
- `docs_generated too low` — widen `START_AT/END_AT` to include more rows.
- `embedding unreachable` — confirm `TOPIC_FOUNDRY_EMBEDDING_URL` and upstream service.
- `pg unreachable` — check `TOPIC_FOUNDRY_PG_DSN` and DB connectivity.
- `cosine metric errors` — cosine is implemented via L2-normalize + euclidean by default. Set `TOPIC_FOUNDRY_COSINE_IMPL=generic` to force HDBSCAN generic cosine implementation (slower but avoids tree metrics).

## Phase 2: Enrichment
Phase 2 adds optional semantic segmentation and segment enrichment.

- Set `segmentation_mode` in `WindowingSpec` to `semantic` or `hybrid` to enable semantic breaks.
- Use `llm_judge` or `hybrid_llm` to enable LLM boundary decisions (see knobs below).
- Enrichment is controlled by `EnrichmentSpec` in `/models` or via `POST /runs/{run_id}/enrich`.
- LLM enrichment requires setting `TOPIC_FOUNDRY_LLM_ENABLE=true` and the LLM URL/model env vars.
- If LLM JSON parsing fails, the service falls back to the heuristic enricher.
- LLM requests go through cortex on the bus (`TOPIC_FOUNDRY_LLM_USE_BUS=true`, verb `topic_foundry_extract`). With the bus off, the call is skipped.

### Repeat-work guards (2026-10-30)

Hub sends a train request and an enrich request on every restart (7-11 a day).
Two guards stop that from repeating work:

- **Train dedup.** `POST /runs/train` returns the existing run when a run with
  the same `spec_hash` is queued, running, or completed within
  `TOPIC_FOUNDRY_TRAIN_DEDUP_COMPLETE_WINDOW_SECS`. Send `"force": true` to
  train again anyway (a queued or running twin still dedups). Log line:
  `train_dedup_hit`.
- **Enrichment cache.** `topic_foundry_enrichment_cache` stores each LLM
  enrichment under a hash of the exact LLM request (prompt with segment text
  and taxonomy, system prompt, bus route, temperature). A segment in a later
  run with the same request reuses the stored answer and makes no LLM call.
  The enrich `limit` caps fresh enrichments only. `force=true` skips the cache
  read. Heuristic fallbacks are never cached. Run stats count reuse as
  `enrichment_cache_hits`; log line: `enrichment_pass ... cache_hits=N`.
  Empty LLM answers (title "untitled" and no content) are not cached either.
  `force=true` overwrites the stored answer. The table is created by
  `ensure_tables()` at startup. The key names the bus route, not the model
  behind it: if the route starts serving a different model, bump
  `ENRICHMENT_CACHE_VERSION` in `app/services/enrichment.py` (or delete the
  rows) to invalidate it.
- **Code changes do not reset the train dedup.** The spec hash covers the
  spec, not the training code. After a training-code fix, send `"force": true`
  or wait for the next UTC day.

### LLM boundary judge knobs
- `llm_boundary_context_blocks` (default 3)
- `llm_boundary_max_chars` (default 4000)
- `llm_candidate_top_k` (default 200)
- `llm_candidate_strategy` (`semantic_low_sim` | `all_edges`)
- `llm_candidate_threshold` (defaults to `semantic_split_threshold`)

## Capabilities Contract

`GET /capabilities` is implemented in `app/routers/capabilities.py` and returns runtime UI contract values (service/version/node, LLM flags, segmentation/enricher modes, metric support, defaults, and introspection summary).

Example (truncated, representative):

```json
{
  "service": "orion-topic-foundry",
  "version": "0.1.0",
  "node": "...",
  "llm_enabled": true,
  "llm_transport": "bus",
  "llm_bus_route": "",
  "llm_intake_channel": "orion:exec:request:LLMGatewayService",
  "llm_reply_prefix": "orion:llm:reply",
  "segmentation_modes_supported": ["time_gap", "semantic", "hybrid", "llm_judge", "hybrid_llm"],
  "enricher_modes_supported": ["heuristic", "llm"],
  "supported_metrics": ["cosine", "euclidean", "l1", "l2", "manhattan"],
  "default_metric": "cosine",
  "cosine_impl_default": "normalize_euclidean",
  "defaults": {
    "embedding_source_url": "http://orion-vector-host:8320/embedding",
    "metric": "cosine",
    "min_cluster_size": 15,
    "llm_bus_route": ""
  },
  "introspection": {
    "ok": true,
    "schemas": ["public"]
  },
  "default_embedding_url": "http://orion-vector-host:8320/embedding"
}
```

### Key env knobs backing `/capabilities`
- `TOPIC_FOUNDRY_LLM_ENABLE` → `llm_enabled`
- `TOPIC_FOUNDRY_LLM_USE_BUS` + `ORION_BUS_ENABLED` → `llm_transport` (`bus` vs `http`)
- `TOPIC_FOUNDRY_LLM_BUS_ROUTE` → `llm_bus_route` and `defaults.llm_bus_route`
- `TOPIC_FOUNDRY_CORTEX_REQUEST_CHANNEL`, `TOPIC_FOUNDRY_CORTEX_RESULT_PREFIX` → bus fields (only emitted when transport is `bus`)
- `TOPIC_FOUNDRY_EMBEDDING_URL` → `defaults.embedding_source_url` and `default_embedding_url`
- `TOPIC_FOUNDRY_COSINE_IMPL` → `cosine_impl_default`
- `TOPIC_FOUNDRY_INTROSPECT_SCHEMAS` → `introspection.ok` / `introspection.schemas`

## Act ledger: each training run is one act (2026-10-23, body economy A5)

Each `_run_training` call publishes one `maintain` act (actor `topic_foundry.run`) on
`orion:grammar:event`, persisted by orion-sql-writer to `grammar_acts`
(`app/services/act_emit.py`, flag `TOPIC_FOUNDRY_ACT_EMIT_ENABLED`, default on).

- Opens when the run starts work. Closes once: 1 on `status=complete`, 0 on failure (including
  "No documents available for training"), any exception, or anything that escapes (`finally`).
- Act key = the run id. A restart mid-run (a deploy) leaves the act open; the writer expires it
  at 0 at its horizon (3600 s: p90 of complete runs over 30 days, rounded up to the hour).
- GPU cost: not joined yet. The act's correlation id is derived from the run id, but each LLM call
  keeps its own envelope id (sharing one across a run's ~200 calls would make orion-bus-mirror
  record fake causal hops). Follow-up: the gateway forwards an explicit turn id to the GPU pool.
- Cost `seconds` = wall time from open to close.

## Body economy shadow bid (Patch C3b, 2026-10-27)

Each training run asks the body economy "would you fund this run?" at run start, then ignores the
answer. The answer is only logged. Nothing changes what the run does.

- Where: `_run_training`, right after the run's act opens. Family `topic_foundry.run` (Tier 2),
  verb `maintain`. `want_id` = `act_emit.run_correlation_id(run_id)`, the run act's correlation id.
- Real outcome: always `ran`, meaning admitted, not completed (a run that later fails still
  logged `ran`; its act closes at 0). The run has no gate of its own at that point (the `/runs/train`
  route already created it), so the comparison is "would the economy have deferred a run that ran".
- Log line: `physiology_shadow_bid family=topic_foundry.run want_id=... shadow=... real=ran`.
  durable-runs writes the decision into `want_ledger`.
- The bid runs on a daemon thread (the run is synchronous, in a BackgroundTasks worker); the run
  never waits on it. Switch: `TOPIC_FOUNDRY_PHYSIOLOGY_SHADOW_BID_ENABLED` (default on). Code:
  `app/services/physiology_shadow.py`.

## LLM over bus

LLM path is considered usable when:
1. `TOPIC_FOUNDRY_LLM_ENABLE=true` (feature enabled), and
2. `TOPIC_FOUNDRY_LLM_USE_BUS=true` and `ORION_BUS_ENABLED=true` (transport resolves to bus).

**GPU heat shed:** a batch makes one LLM call per topic/boundary. The call is a cortex verb.
When the gateway block inside that result says
the GPU pool is shedding (`raw.details.reason` = `shed:<name>`, e.g. `shed:cabinet_hot`),
`TopicFoundryLLMClient.request_json` returns `None` for later calls without sending them, for
30 s doubling to 180 s (or the gateway's `retry_after_sec` if longer); one call per window
probes, and the first real answer ends it. `None` is what a refused call already returned, so
callers fall back exactly as before. Logs: one `gpu_shed_backoff_start` / `gpu_shed_backoff_end
... skipped=N` pair per episode. Code: `orion/gpu_pool/shed_backoff.py`.

**`TOPIC_FOUNDRY_LLM_BUS_ROUTE` is a route *key* into `orion-llm-gateway`'s route table**
(`LLM_GATEWAY_ROUTE_TABLE_JSON`, e.g. `chat`/`agent`/`metacog`/`quick` — check that gateway's
own live env for the current real keys, they're operator-configured and can change). The
client sends it as `options.llm_route` on cortex verb `topic_foundry_extract`
(`TOPIC_FOUNDRY_CORTEX_REQUEST_CHANNEL`, default `orion:cortex:request`). It is
**not** a channel name. The old `TOPIC_FOUNDRY_LLM_INTAKE_CHANNEL` key is unused.
A prior version of this example set
`TOPIC_FOUNDRY_LLM_BUS_ROUTE=LLMGatewayService` by mistake — that's the channel-name string
sitting in the route-key field, which doesn't match any real route table key.

**Leaving `TOPIC_FOUNDRY_LLM_BUS_ROUTE` blank (the actual shipped default) is not "no
route" — it silently falls through to whatever `orion-llm-gateway`'s own
`LLM_ROUTE_DEFAULT` is set to** (`llm_backend.py`: `route or settings.llm_route_default or
"chat"`). Confirmed live 2026-07-28: the gateway's `LLM_ROUTE_DEFAULT=quick`, so every
enrichment LLM call currently lands on whichever worker the `quick` route table entry points
at — a lane picked by whatever else happens to be the global default, not one chosen for
this workload. Set it explicitly if that's not what you want; the `metacog` route's own
model-profile notes in `config/llm_profiles.yaml` describe it as tuned for exactly this
shape of work ("optimized for episodic structured JSON (draft + enrich)"), but routing
enrichment's background batch traffic onto the same dedicated lane other live,
latency-sensitive metacog-trigger consumers use is a real capacity/contention trade-off,
not just a config toggle — deliberately not changed here, flagging it for an operator
decision instead.

Recommended env example:

```env
TOPIC_FOUNDRY_LLM_ENABLE=true
TOPIC_FOUNDRY_LLM_USE_BUS=true
ORION_BUS_ENABLED=true
ORION_BUS_URL=redis://<tailnet-redis-host>:6379/0
TOPIC_FOUNDRY_LLM_BUS_ROUTE=quick_background
TOPIC_FOUNDRY_CORTEX_REQUEST_CHANNEL=orion:cortex:request
TOPIC_FOUNDRY_CORTEX_RESULT_PREFIX=orion:cortex:result
TOPIC_FOUNDRY_LLM_TIMEOUT_SECS=60
TOPIC_FOUNDRY_LLM_MAX_CONCURRENCY=4
```

Reply correlation:
- Foundry creates `correlation_id` per request.
- It sets `reply_to = <TOPIC_FOUNDRY_CORTEX_RESULT_PREFIX>:<correlation_id>`.
- RPC response is matched using that reply channel + envelope correlation metadata.

## Troubleshooting

### `LLM disabled` in Hub Topic Studio
- Verify `TOPIC_FOUNDRY_LLM_ENABLE=true` in Topic Foundry runtime env.
- Check `/capabilities` returns `"llm_enabled": true`.
- If `llm_enabled=true` but `llm_transport` is not `bus`, check `TOPIC_FOUNDRY_LLM_USE_BUS` and `ORION_BUS_ENABLED`.

### Capabilities missing keys
- Confirm you are hitting this service’s `/capabilities` route (not stale proxy target).
- Check service logs for startup/env load errors.
- Validate required env vars above, especially embedding + introspection settings.

### Hub proxy issues
- Hub uses `TOPIC_FOUNDRY_BASE_URL` to proxy `/api/topic-foundry/*`.
- If direct service works but Hub doesn’t, test:
  - `curl "$HUB_BASE/api/topic-foundry/ready"`
  - `curl "$HUB_BASE/api/topic-foundry/capabilities"`
