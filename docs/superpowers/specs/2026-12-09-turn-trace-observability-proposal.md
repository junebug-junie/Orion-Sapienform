# One trace per chat turn, then retire the signal gateway

**Status:** proposal. Not a spec. No code in this document.
**Asked by:** Juniper, 2026-12-09.
**For:** Claude, to argue with before anyone writes a spec.
**Prior art, do not redo:** `docs/superpowers/specs/2026-05-03-hub-otel-traces-metrics-observability-design.md` and `docs/superpowers/specs/2026-05-02-orion-errors-otel-bus-bridge-design.md`. Those drafts already said Hub deep-links into Grafana, Tempo holds the spans, and a bus correlation id is not an OpenTelemetry trace id. This proposal narrows the first live slice to one chat turn, and it retires the organ-signal gateway those drafts left in place.

Claude's job is to push on the recommendation. A spec, a task list, or a new signal schema is a miss.

## Arsonist summary

The organ-signal gateway should die as it exists. It was built to give Orion one body-sense: rewrite each organ's private report into a level, a trend, and a short family tree, so one hot GPU would count once. That reader never landed in the mind. The one reader that did change Orion's pressure, the drive engine, was deleted on 30 July 2026.

What is left is a live translator and an operator tab. On 9 December 2026 the gateway had been up 17 hours and was healthy on port 8879, talking to the shared bus at `redis://100.92.216.81:6379/0`. Its 30-second window held 16 organs. Biometrics was a real moving picture. Equilibrium's mesh health was about 0.97. The vision line was still a stub at 0.5 and published again inside 5 seconds. The spark line still wears the retired introspector's name, and its source id was a biometrics timestamp. Recall spoke, noted that its parents were missing, and aged out. About a dozen RPC-health copies mostly said "fully healthy" at confidence 0.1, which is the adapter's shape for "nothing happened." The bus catalog still names cortex-exec and concept-induction as listeners. Neither subscribes. The three channels the old drive engine used had zero subscribers.

There are about 100 service directories and 23 hand-written adapters, 6 of them empty stubs. The method could not cover the mesh. Killing the gateway process blanks the Hub Organ Signals tab within about 30 seconds. Chat, memory, recall, equilibrium, and the transport health gate keep running. Equilibrium and the substrate already read the raw RPC health snapshot.

The collector, Tempo, and Grafana that sit in the gateway's compose file are a real pipe, and the gateway is their only application client. The collector rewrites every span's service name to `orion-signal-gateway`, so the picture lies about who did the work. Grafana is wired to Tempo only. The collector already scrapes host metrics onto port 8889, and Grafana does not show them.

**Proposal.** Keep that pipe. Put one OpenTelemetry trace on a chat turn. Hub starts it. The bus envelope's existing trace slot carries one key, `otel_trace_id`. Cortex-orch, cortex-exec, and `orion-llm-gateway` continue the same trace, under their own service names. Tempo stores the tree. Hub's existing Grafana link opens it, after `HUB_OTEL_GRAFANA_BASE_URL` is set to `http://127.0.0.1:3001`. After one real turn shows up that way, take the gateway service out of the compose file that would start it again. Leave the collector, Tempo, and Grafana running.

Body-sense observability is retired, not replaced. Biometrics, equilibrium, and recall do not get spans in this slice. Their own records stay where they are.

Do not rebuild organ levels, trends, or parent lists inside the collector. That is the same hand-rolled layer again.

## Current architecture

The gateway (`services/orion-signal-gateway`) subscribes to a wide set of organ channels, runs one adapter per organ, and republishes `OrionSignalV1` on `orion:signals:{organ_id}`. Memory is about 30 seconds, one latest signal per organ. A parent appears in the family tree only if that parent spoke inside that half-minute. The gateway also subscribes to its own output and ignores envelopes it sent itself.

Hub does not call port 8879. `SignalsInspectCache` pattern-subscribes to `orion:signals:*` and serves `/api/signals/active`. The Organ Signals tab and the "View in Organ Signals" button read that cache. If the signal chain for a correlation id is missing, Hub falls back to the cognition-trace cache. At audit time the Hub process had been up about 6 minutes and logged that subscribe at 18:30:40 UTC. Whether the previous Hub process was listening is unknown.

The observability stack is three containers in the same compose file:

- The collector receives OTLP on 4317 and 4318. Its trace pipeline is receive, batch, stamp `service.name=orion-signal-gateway`, export to Tempo and to a debug log. Its metrics pipeline adds host metrics and exposes Prometheus on 8889.
- Tempo stores traces. Host port 3200.
- Grafana on host port 3001 has one datasource, Tempo. Anonymous login is on.

In this repo, only the gateway sets `OTEL_EXPORTER_OTLP_ENDPOINT`. A bus envelope already has a UUID `correlation_id` and an opaque `trace` dict described as baggage. Cortex often copies the correlation id into a field named `trace_id`. That UUID is not a 32-character OpenTelemetry trace id. A Grafana link built from it finds nothing. The May 2026 Hub note already says so.

These records stay the truth for their own jobs, and this proposal does not fold them into Tempo:

- The full turn, in the cognition-trace table.
- The causal picture of a turn, in the substrate execution trajectory, built from grammar events.
- Transport health, judged from the raw RPC snapshot inside equilibrium.
- Body readings, published by biometrics on their own channel.

`orion-signals` is only the script that starts the mesh. `orion-athena-cocreation-signals` is a different container. Neither is this proposal.

## Decisions after Orion's reads (2026-12-11)

Orion read the draft and checked it against the running mesh. These are the decisions. A spec should follow them.

1. **Tempo is not empty.** At 22:55 UTC the Tempo counter `tempo_distributor_spans_received_total` for tenant `single-tenant` was 11,231,169, read inside `orion-signal-gateway-otel-tempo-1`. Those spans are the gateway's, stamped with its name. A new turn trace is found by its own trace id. It is not found by searching the store for "a span that is not the gateway." `otel/tempo.yaml` sets no retention and leaves `compactor` empty. How old the oldest stored block is, is UNVERIFIED. The proof does not depend on that window.
2. **Order.** Land one real turn trace first, found by its trace id, while the gateway is still emitting. Then take the gateway out of compose. Stopping it first would blank the only application client before the replacement exists. Leaving it up forever buries new spans in the same store, which is why the proof is by trace id.
3. **Width.** The first trace is four hops: Hub, cortex-orch, cortex-exec, and `orion-llm-gateway`. Recall, SQL, spark, and the writers stay off this trace. Hop 4 is the llm-gateway process, not the llama-server containers and not the GPU pool. Queue wait and token generation sit inside that one span. A child span for pool wait is a later slice. It is the lane where model wait could be seen at all, and this first slice does not split it out.
4. **One key, copied by `derive_child`.** The key is `otel_trace_id`. It is not `trace_id`. The chassis log line at `bus_service_chassis.py` already reads `trace["trace_id"]` and falls back to the correlation UUID. Grammar is a different case, and the first draft of this decision described it wrong. `grammar_events.trace_id` is an organ lane key, not a UUID slot. `orion/grammar/acts.py` writes `act:<act_id>`. `orion/grammar/ledger.py` upserts on that column. Orion counted the live table on 11 December 2026: over 7 days, 1,434,247 of 1,472,648 rows held an organ-prefixed lane key and 38,401 held a UUID. I did not re-run that query. A 32-hex OpenTelemetry id under `trace_id` would be a third shape in a lane-key column, and the chassis log would print it in place of the correlation UUID. `derive_child` in `bus_schemas.py` currently builds the child with no `trace` argument, so the child starts from an empty dict. The later change copies `otel_trace_id` only. It does not copy the rest of the dict. The degraded-reply stamp (`_stamp_degraded_reply`) drops a marker the reply inherited from the request, by comparing the degraded key and then stripping it. Copying the whole dict would copy that marker onto children and blur inherited versus original. The chat-turn id is not written into `grammar_events.trace_id` or the grammar ledger. Those lanes stay as they are.
5. **The link needs a live value.** `services/orion-hub/.env_example` already comments `HUB_OTEL_GRAFANA_BASE_URL=http://127.0.0.1:3001` and ships the key empty. The live Hub `.env` has that key empty too, so `/api/signals/trace/{id}` does not attach a Grafana URL today. The implementation sets the live value to `http://127.0.0.1:3001`. Anonymous admin stays for this local proof. A login wall is a later decision, when the stack is treated as shared.
6. **Hub has no OpenTelemetry library today.** `opentelemetry-api`, `opentelemetry-sdk`, and `opentelemetry-exporter-otlp-proto-grpc` at 1.27.0 appear only in `services/orion-signal-gateway/requirements.txt`. The first patch adds them to Hub, plus `OTEL_SERVICE_NAME` and `OTEL_EXPORTER_OTLP_ENDPOINT` in Hub's `.env_example`. Export uses a batch processor, the same kind the gateway uses, so the chat reply does not wait on the export. The other three hops get the same dependency when their spans are added, not before.
7. **The collector stamp comes off both pipelines.** `otel/collector-config.yaml` upserts `service.name=orion-signal-gateway` on traces and on metrics. Remove that upsert. If the resource processor is then empty, remove the processor. Do not "stamp only when unset": the gateway SDK already sets the name, and the upsert is what overwrites it. Port 8889 then loses the fake name. Grafana does not read 8889. Host metrics stay unwired.
8. **Stop means compose, not `docker stop`.** The gateway service has `restart: unless-stopped`, and `depends_on` the collector. A reboot or `docker compose up` brings it back. The retirement deletes the gateway service from that compose file. A profile that hides it is not the plan, because the launcher in decision 12 would still name it. On 11 December 2026 the bundled `orion-redis` in the same file had no client except the inspection command itself. The gateway's live health line points at the mesh bus, not that Redis. Removing the Redis service is part of removing the gateway service. It is not a separate cleanup project. If a client is connected on the day of the change, stop and look before deleting it.
9. **The tab, the two routes, and the script go together.** Retirement removes the Organ Signals tab, `GET /api/signals/trace/{trace_id}`, and the signal fetches in `static/js/organ-signals-graph-ui.js` (`/api/signals/trace/` and `/api/signals/correlation/`). `GET /api/signals/correlation/{id}` may keep its cognition-trace fallback until the turn's Grafana link is the button a person presses. Memory consolidation's direct publish onto `orion:signals:memory_consolidation` is deleted in that same retirement, not left as a surprise feed.
10. **The catalog lines are real, and they rot until retirement.** `orion/bus/channels.yaml` lists `orion-cortex-exec` on `orion:signals` and on `orion:signals:*`, and lists `orion-spark-concept-induction` on `orion:signals:*` (the block that starts at the organ-signal comment). Neither service subscribes. Those `consumer_services` entries come out in the retirement change. Not in this document's pull request.
11. **The proof is one real turn.** `scripts/e2e_otel_phase1.py` posts a synthetic span and does not count. The trace id on the Grafana trace is the same id stored at `cognition_traces.metadata.otel_trace_id` on that turn's row, and the URL that opens it is one Hub returned.
12. **The launcher is part of retirement.** Live bring-up is `services/orion-signals/scripts/up.sh`, which reads `roster.v1.yaml` and, for the gateway id, runs compose with `--no-deps` on `orion-signal-gateway` (the branch at lines 133–159). `down.sh` stops that service by name (line 119). Deleting only the compose service leaves the launcher naming a service that is gone, and it also stops Tempo, the collector, and Grafana from coming up, because today those three start only inside that gateway branch. Retirement removes the gateway id from `roster.v1.yaml`, removes the gateway branch from `up.sh` and `down.sh`, and adds roster entries so the same launcher still starts `otel-tempo`, `otel-collector`, and `otel-grafana` without starting the gateway or the bundled Redis. `services/orion-signals/README.md` loses the core-tier line that calls the gateway the spine. Acceptance check 4 does not run `up.sh core`. That script starts containers on the live machine. The check is a static read: those three files do not contain `orion-signal-gateway`, and the three observability services are still named.
13. **The census is a canary, not `PUBSUB CHANNELS`.** `PUBSUB CHANNELS` and `PUBSUB NUMSUB` list direct subscribers. The gateway and Hub subscribe by pattern (`SIGNALS_PASSTHROUGH_PATTERN`, `SIGNALS_INSPECT_SUBSCRIBE_PATTERN=orion:signals:*`), so those commands return an empty channel list while `PUBSUB NUMPAT` is non-zero. Neither listener replies to a publish, so a reply-count protocol is not the census. The census publishes one envelope on `orion:signals:census_canary` and counts who logged that id. Before retirement the expected count is 2: the gateway and Hub. After the gateway is gone and the tab remains, the expected count is 1: Hub. After the tab is removed, the expected count is 0. Spark must not appear. The same retirement corrects `services/orion-signals/README.md` line 13, which calls spark-concept-induction a downstream consumer of `orion:signals:biometrics`, `:spark`, and `:equilibrium`. That service's code has no `orion:signals` subscription.
14. **The signal fields come out with the gateway.** `OrionSignalV1` already has `otel_trace_id`, `otel_span_id`, and `otel_parent_span_id` (`orion/signals/models.py`). The gateway writes them from its own span (`app/processor.py`). `orion/substrate/signal_bridge.py` copies the trace id and span id into molecule provenance. `SubstrateSignalBusWorker` is the only caller of that bridge and nothing constructs it, so this is not a live memory path. Retirement deletes the three fields, the provenance copy, and `orion/substrate/signal_bus_worker.py`. They do not stay as a way to revive body-sense. The envelope key `trace["otel_trace_id"]` is a different field, on `BaseEnvelope`. Same spelling. After the signal fields are gone, that spelling belongs to the chat-turn trace only.
15. **The trace id sits in metadata. No new column.** The live `cognition_traces` columns are correlation_id, mode, verb, final_text, timestamp, source_service, source_node, recall_used, packs, options, steps, recall_debug, and metadata. `metadata` is already a JSON column (`CognitionTraceSQL`). The named path is `cognition_traces.metadata.otel_trace_id`. There is no migration and no index. Check 3 reads that key on the one known turn. It does not scan the table.
16. **This trace is for a person in Grafana.** It does not answer a question Orion's grammar lanes already answer. The turn's trace id reaches Tempo and `cognition_traces.metadata.otel_trace_id`. It does not reach `grammar_events`, the grammar ledger, or any other lane. Orion reads nothing new about their own turns from this slice. The grammar trajectory stays the causal picture it already is.

## Proposed schema / API changes

No new bus channel. No new `OrionSignalV1` field. No Hub table of spans.

The later spec names one existing-dict key, `otel_trace_id`, copied by `derive_child` and no other trace key. It sets `HUB_OTEL_GRAFANA_BASE_URL` to `http://127.0.0.1:3001` in the live Hub env. It adds the OpenTelemetry libraries and the two exporter env keys to each service that emits a span, Hub first. The cognition-trace write puts that same id at `metadata.otel_trace_id`. No new column. Hub still does not store the span tree. Retirement, not this proposal, removes the three `otel_*` fields from `OrionSignalV1`.

## Files likely to touch

A spec, not this proposal, would start here:

- `services/orion-signal-gateway/otel/collector-config.yaml` — remove the `service.name` upsert from both pipelines.
- `services/orion-signal-gateway/docker-compose.yml` — remove the gateway service, and the bundled Redis with it, when retiring. Collector, Tempo, and Grafana stay.
- `services/orion-signals/roster.v1.yaml`, `scripts/up.sh`, `scripts/down.sh`, and `README.md` — drop the gateway from the launcher, keep the three observability containers startable, and correct the spark-consumer line.
- `orion/core/bus/bus_schemas.py` — `derive_child` copies `otel_trace_id` only.
- Hub requirements, `.env_example`, and the turn start, first. Then cortex-orch, cortex-exec, and `orion-llm-gateway`, the same way.
- `services/orion-hub/scripts/api_routes.py` and `static/js/organ-signals-graph-ui.js` — removed with the tab at retirement.
- `orion/bus/channels.yaml` — drop the stale `orion:signals` consumers at retirement.
- The cognition-trace write, so `metadata.otel_trace_id` is set on the row.
- `orion/signals/models.py`, `orion/substrate/signal_bridge.py`, and `orion/substrate/signal_bus_worker.py` — removed with the gateway, so the signal `otel_*` fields and the unwired bridge do not remain.

## Non-goals

- A new organ-signal schema, adapter, or causal parent list.
- Spans for biometrics, equilibrium, or recall. Body-sense observability is retired, not replaced.
- Instrumenting the ~100 services, the llama-server containers, or the GPU pool queue.
- Replacing the cognition-trace table, the grammar trajectory, or equilibrium's health gate with Tempo.
- A metrics board, alerts, or SLOs. Port 8889 stays unwired.
- Hub as a second span store.
- Stopping Tempo, Grafana, or the collector in the same breath as the gateway.
- Choosing a vendor or moving off the local Tempo.
- A Grafana login wall for this local proof.

## Acceptance checks

A spec is done when a person can see this, on a live turn, without reading adapter code:

1. One real chat turn is one trace in Grafana. A synthetic span from `scripts/e2e_otel_phase1.py` does not count.
2. That trace's spans are named for Hub, cortex-orch, cortex-exec, and `orion-llm-gateway`. None of the spans on that trace id are named `orion-signal-gateway`. Older spans in Tempo may still carry that name.
3. The trace id at `cognition_traces.metadata.otel_trace_id` on that turn's row matches the Grafana trace, and the URL that opens Grafana is one Hub returned after `HUB_OTEL_GRAFANA_BASE_URL` is set.
4. `up.sh`, `down.sh`, and `roster.v1.yaml` do not name `orion-signal-gateway`, and they still name Tempo, the collector, and Grafana. The check is that static read. It does not run `up.sh core`. A reboot does not bring the gateway back. Chat still answers. Equilibrium still gates from the raw health snapshot. A canary publish on `orion:signals:census_canary` is logged by nobody once the tab is gone.
5. The Organ Signals tab, `/api/signals/trace/{id}`, and the signal fetches in the graph script are gone. The cognition-trace fallback, if it remains for a correlation id, is named as a fallback.

## Recommended next patch

Remove the collector's `service.name` upsert. Add the OpenTelemetry libraries to Hub only, with a batch exporter. Have Hub emit one span for one real chat turn, store that trace id at `cognition_traces.metadata.otel_trace_id`, set `HUB_OTEL_GRAFANA_BASE_URL` to `http://127.0.0.1:3001`, and open the link Hub returns.

Do not add the other three hops in that patch. Do not remove the gateway service in that patch. The historical Tempo store will still be full of gateway spans. The proof is the new trace id, not a quiet store.
