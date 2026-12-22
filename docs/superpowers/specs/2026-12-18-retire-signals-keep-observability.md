# Retire the organ-signal mesh, keep the trace pipe

**Status:** spec. No code in this document.
**Follows:** `docs/superpowers/specs/2026-12-09-turn-trace-observability-proposal.md`, merged as PR #5032.
**Date:** 2026-12-18.

PR #5032 decided to kill the organ-signal gateway and keep the collector, Tempo, and Grafana. That decision stands. One part of it does not. It named the first trace as Hub, cortex-orch, cortex-exec, and `orion-llm-gateway`, with the id copied by `derive_child`. A Hub chat in Orion mode does not take that path. The first trace follows the turn a person actually sends.

## Arsonist summary

Retire the organ-signal mesh as it exists today. Keep the collector, Tempo, and Grafana, and give them one real client: a chat turn.

The mesh was built so Orion would feel the organs as one body: each organ's private report rewritten into a level, a trend, and a short parent list. That reader never landed in the mind. What remains is a translator, an operator tab, and a launcher whose job is to start that translator. The collector, Tempo, and Grafana sit in the translator's compose file. The collector stamps every span with the translator's name, so the picture lies about who did the work.

A finished Hub chat, with Orion mode on, does this:

1. Hub starts the turn in `run_unified_turn` (`orion/hub/turn_orchestrator.py`).
2. Hub sends `harness.run.request.v1` from `HarnessGovernorClient.run` (`services/orion-hub/scripts/harness_governor_client.py`). The envelope's `trace` dict is empty.
3. The harness governor (`_handle_bus_message` in `services/orion-harness-governor/app/bus_listener.py`) runs the motor. The motor is one Claude process (`run_fcc_turn`). That process is the wait.
4. After the motor, finalize calls cortex-exec through `HarnessCortexClient.execute_plan` (`orion/harness/cortex_client.py`). That constructor also leaves `trace` empty.
5. Cortex-exec publishes the cognition-trace row from `build_cognition_trace_metadata`. The row has no OpenTelemetry id. Hub's cache stores `otel_trace_id` as null.

Cortex-orch, the cortex gateway, and `orion-llm-gateway` are a different chat path. `CortexGatewayClient.chat` still exists. It is not the Orion-mode turn. `derive_child` is not on the Orion-mode turn either. Copying the id only there would never reach Grafana for the chat a person sends.

**Decision.** Patch 1 puts two spans on that turn. Hub owns the turn. The harness governor owns one child span around the Claude process. The harness request carries `trace["otel_trace_id"]` and `trace["otel_span_id"]` (the Hub span, so the child can share the trace). Only `otel_trace_id` is copied onto the cortex-exec request, and written to `cognition_traces.metadata.otel_trace_id`. The execution-steps panel opens Grafana. The gateway stays up until that one turn is visible. Retirement then removes the gateway, the Organ Signals tab, and the launcher's special case, and starts the collector, Tempo, and Grafana under a roster id `orion-otel-stack`.

Body-sense is retired, not replaced. Biometrics, equilibrium, recall, and the other organs keep their own records. They do not get spans in this work.

## Current architecture

`orion-signals` is not a running service. It is the script set in `services/orion-signals/` that starts a roster. Core starts the bus and `orion-signal-gateway`. The gateway's compose file also starts a private Redis, the collector, Tempo, and Grafana, but only inside the `svc_id == "orion-signal-gateway"` branch of `scripts/up.sh`. Nothing else in the roster names those three.

The gateway subscribes to organ channels, runs one adapter per organ, and republishes `OrionSignalV1` on `orion:signals:{organ_id}`. Hub does not call port 8879. `SignalsInspectCache` listens to `orion:signals:*` and serves `/api/signals/active`. The Organ Signals tab and the "View in Organ Signals" button read that cache.

The collector receives spans on 4317 and 4318, stamps `service.name=orion-signal-gateway`, and exports to Tempo. Grafana is on host port 3001, with anonymous admin and one datasource, Tempo. In this repo, only the gateway sets `OTEL_EXPORTER_OTLP_ENDPOINT`.

`HUB_OTEL_GRAFANA_BASE_URL` is commented in Hub's `.env_example` and shipped empty. `/api/cognition/trace/{correlation_id}` does not add a Grafana URL. `/api/observability/grafana-tempo-trace/{trace_id}` can build one, and nothing in the UI calls it.

These records stay the truth for their own jobs:

- The turn row, in the cognition-trace table.
- The causal picture of a turn, in the grammar trajectory.
- Transport health, judged from the raw RPC snapshot inside equilibrium.
- Body readings, on the biometrics channel.

The live containers on 18 December 2026 were not rechecked. The December audit (gateway up, Tempo holding gateway spans, bundled Redis with no other client) is historical. `UNVERIFIED` until the retirement patch looks again.

## Missing questions

None that change this spec. The live process check happens the day the gateway is deleted, as PR #5032 already required. It is a check, not an open design choice.

## Proposed schema / API changes

No new bus channel. No new column. No new `OrionSignalV1` field. No Hub table of spans.

One existing key, `otel_trace_id`, on the envelope `trace` dict. It is a 32-character hex OpenTelemetry trace id. It is not the correlation UUID, and it is not `trace["trace_id"]`. The chassis log already prints `trace["trace_id"]` and falls back to the correlation UUID. Grammar's `trace_id` column stays an organ lane key. This id is not written there.

Patch 1 writes it in four places, and only these:

1. Hub sets `trace={"otel_trace_id": <id>, "otel_span_id": <hub span>}` on `harness.run.request.v1`. The span id is the parent. It does not continue past the governor.
2. The governor copies `otel_trace_id` only onto the cortex-exec request inside `HarnessCortexClient.execute_plan`. It does not copy `otel_span_id` or the rest of `trace`.
3. Cortex-exec sets `metadata["otel_trace_id"]` from the request envelope in `build_cognition_trace_metadata`.
4. Hub's cognition-trace cache stores that same value. `GET /api/cognition/trace/{correlation_id}` adds `grafana_explore_trace_url` when `HUB_OTEL_GRAFANA_BASE_URL` is set.

`derive_child` still starts a child with an empty `trace`. Patch 1 does not change it. The chat id does not travel through it. A later patch copies `otel_trace_id` only, for the reason PR #5032 gave: copying the whole dict would also copy the degraded-reply marker.

Retirement, not patch 1, removes `otel_trace_id`, `otel_span_id`, and `otel_parent_span_id` from `OrionSignalV1`. After that, the spelling belongs to the chat-turn trace only.

The live Hub env value `HUB_OTEL_GRAFANA_BASE_URL=http://127.0.0.1:3001` is a production write. The patch names it and waits for a yes. Anonymous admin stays for this local proof.

## Files likely to touch

Patch 1, the proof:

- `services/orion-signal-gateway/otel/collector-config.yaml` — remove the `service.name` upsert from both pipelines. If the resource processor is then empty, remove the processor.
- `orion/observability/turn_span.py` — the two spans. `chat.turn` on `orion-hub`, `fcc.motor` on `orion-harness-governor`. No parent ids, no governor span.
- `services/orion-hub/scripts/harness_governor_client.py` — set `otel_trace_id` and `otel_span_id` on the harness request, both or neither. Hub requirements gain `opentelemetry-api`, `opentelemetry-sdk`, and `opentelemetry-exporter-otlp-proto-grpc` at 1.27.0. Export uses a batch processor, so the reply does not wait on the export. `OTEL_SERVICE_NAME` and `OTEL_EXPORTER_OTLP_ENDPOINT` go in Hub's `.env_example`.
- `orion/hub/turn_orchestrator.py` — `dispatch_unified_harness_run` wraps `HarnessGovernorClient.run` for a unified chat. Other callers of that client do not start this span in patch 1.
- `services/orion-harness-governor/app/bus_listener.py` — `_handle_bus_message` passes the two ids into `handle_harness_run_request`. One child span wraps the motor run (`HarnessRunner.run`), service name `orion-harness-governor`. The SDK and grpc exporter pins are `>=1.44,<1.46`, not 1.27.0: the live image's FastAPI requires `opentelemetry-api>=1.44`. The env keys land here, not on cortex-orch or the llm-gateway.
- `orion/harness/cortex_client.py` — `execute_plan` accepts the id and sets only that key on the exec envelope.
- `services/orion-cortex-exec/app/main.py` — `build_cognition_trace_metadata` reads `env.trace["otel_trace_id"]`. This is a metadata write, not a span.
- `services/orion-sql-writer/app/worker.py` — `_row_kwargs` copies that payload's `metadata` onto the `metadata_` attribute. The generic filter drops it, because the column is `metadata_ = Column("metadata")`. Without this, `cognition_traces.metadata` stays null.
- `services/orion-hub/scripts/cognition_trace_cache.py` — stop passing `otel_trace_id=None`.
- `services/orion-hub/scripts/api_routes.py` — the cognition-trace response gains `grafana_explore_trace_url`, built by the helper the signals route already uses.
- `services/orion-hub/static/js/thought-process.js` — the execution-steps panel replaces "View in Organ Signals" with "Open in Grafana".

Retirement, after one real turn is visible:

- `services/orion-signal-gateway/docker-compose.yml` — delete the gateway service and the bundled Redis. Collector, Tempo, and Grafana stay. A profile that hides the gateway is not the plan. `restart: unless-stopped` would bring it back.
- `services/orion-signals/roster.v1.yaml`, `scripts/up.sh`, `scripts/down.sh`, `README.md` — remove the gateway id, delete the special-case branch, add roster id `orion-otel-stack` with `compose_dir: orion-signal-gateway`. The directory name may stay. The README stops saying spark-concept-induction consumes `orion:signals`.
- `services/orion-hub/scripts/api_routes.py` and `static/js/organ-signals-graph-ui.js` — the Organ Signals tab, `GET /api/signals/trace/{trace_id}`, and the signal fetches go. `GET /api/signals/correlation/{id}` may keep its cognition-trace fallback until the Grafana button is the one a person presses.
- `orion/bus/channels.yaml` — drop the `orion:signals` and `orion:signals:*` consumer lines for cortex-exec and spark-concept-induction. Neither subscribes.
- `orion/signals/models.py`, `orion/substrate/signal_bridge.py`, `orion/substrate/signal_bus_worker.py` — delete the three `otel_*` fields, the provenance copy, and the worker. Nothing constructs that worker.
- Memory consolidation's direct publish onto `orion:signals:memory_consolidation` goes in the same retirement.

The organs in the tier1 roster stay. Retirement does not stop biometrics, equilibrium, recall, cortex, or the bus. It stops using this launcher to start the gateway.

## Non-goals

- Spans for cortex-orch, the cortex gateway, `orion-llm-gateway`, biometrics, equilibrium, or recall.
- A span inside the Claude process. Queue wait and token generation sit inside the one governor span.
- Instrumenting the legacy `CortexGatewayClient.chat` path in patch 1. That path gets no id until a later slice, if it is still alive.
- A new organ-signal schema, adapter, or parent list.
- Replacing the cognition-trace table, the grammar trajectory, or equilibrium's health gate with Tempo.
- A metrics board. Port 8889 stays unwired.
- Hub as a second span store.
- Stopping Tempo, Grafana, or the collector.
- A Grafana login wall.
- Renaming the `orion-signal-gateway` directory. The container that must be gone is the gateway, not the directory string.

## Acceptance checks

1. One real Hub chat, sent in Orion mode, is one trace in Grafana. A synthetic span from `scripts/e2e_otel_phase1.py` does not count. A turn sent only through `CortexGatewayClient.chat` does not count.
2. That trace has two spans, named for Hub and `orion-harness-governor`. None of the spans on that trace id are named `orion-signal-gateway`. Older spans in Tempo may still carry that name. The collector bind-mounts the primary checkout's config and reads it when the process starts. After that file is on the primary checkout, restart only the collector: `docker restart orion-signal-gateway-otel-collector-1`. Leave Tempo and Grafana up. Tempo's store is the named volume `orion-signal-gateway_tempo-data` at `/var/tempo` on `orion-signal-gateway-otel-tempo-1`. A compose down of the signal-gateway stack would drop that comparison. A collector restart before the pull still stamps the gateway name. The governor log for that turn is `harness_motor_span corr=<id> otel_trace_id=<id> otel_span_id=<id>`.
3. A SQL read of that turn's `cognition_traces` row shows `metadata.otel_trace_id` equal to the Grafana trace, and that trace has two spans. The execution-steps panel is a separate check: it reads Hub's in-memory cache, which is filled from the bus payload, not from the row. The panel prints `otel_trace_id` when the id is real, and it can show "Open in Grafana" while the row is still null if the writer and the background cortex-exec have not been rebuilt. The panel cannot tell a dropped export from a stored trace. The URL is one `GET /api/cognition/trace/{correlation_id}` returned after `HUB_OTEL_GRAFANA_BASE_URL` is set. The failure signal is the process log, not the row. On start, Hub and the governor each log either `OTEL tracing: OTLP gRPC exporter -> <endpoint>` or `OTEL tracing: dropping spans (no export)`. A failed export logs `Failed to export traces` and is not written to Postgres. The acceptance note pastes, for the traced turn, that start line from both containers, any export error from both, the governor `harness_motor_span` line, and the Tempo span count for that trace id. A rendered URL with zero spans in Tempo is a failed check. A turn that defers or refuses before the governor call has no trace, and that absence is not a lost span.
4. After `down.sh` and `up.sh core`, the gateway container is not running, and Tempo, the collector, and Grafana are. A new Hub span is still received by Tempo. Chat still answers. Equilibrium still gates from the raw health snapshot. Before the gateway is deleted, `GET /api/signals/active` shows `census_canary` after one canary publish. After the tab and the cache are gone, that route no longer serves it. If the bundled Redis has a client that day, stop and look before deleting it.
5. The Organ Signals tab, `/api/signals/trace/{id}`, and the signal fetches in the graph script are gone.

## Recommended next patch

Remove the collector's `service.name` upsert. Have Hub emit one span around `HarnessGovernorClient.run` for a unified chat, and have the harness governor emit one child span around the Claude process. The harness request carries `otel_trace_id` and `otel_span_id`. Copy only `otel_trace_id` onto the cortex-exec request, and from there into `cognition_traces.metadata.otel_trace_id` and the Hub cache. Set `HUB_OTEL_GRAFANA_BASE_URL` only after a yes for that live write. Put "Open in Grafana" on the execution-steps panel.

Do not remove the gateway in that patch. Do not add a span for cortex-orch, cortex-exec, or the llm-gateway. The proof is the new trace id on a real Orion-mode chat, not a quiet Tempo store.
