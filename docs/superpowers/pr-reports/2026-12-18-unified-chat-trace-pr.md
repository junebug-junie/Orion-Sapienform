## Why this exists

A finished Hub chat in Orion mode never showed up as one trace. The collector stamped every span with the gateway's name, and the chat's envelope left the trace slot empty, so the cognition row had no OpenTelemetry id to hand to Grafana.

## The broader arc

This follows the May 2026 Hub observability design, `docs/superpowers/specs/2026-05-03-hub-otel-traces-metrics-observability-design.md`: one path from a real trace id into Grafana Tempo, with Hub linking out and not storing the spans. PR #5032 decided to keep the collector, Tempo, and Grafana, and to retire the organ-signal gateway after one real chat is visible. The build spec is `docs/superpowers/specs/2026-12-18-retire-signals-keep-observability.md`. Searched `docs/superpowers/specs/` for otel, Tempo, and the signal gateway. No epic issue turned up.

## What came before

PR #5032 recorded the proposal and named the wrong hops for a live Orion-mode chat (cortex-orch, cortex-exec, and `orion-llm-gateway`). This patch traces the path that chat actually takes: Hub, the harness governor, then the cognition row. PR #3834 made the collector come back after a reboot. This patch leaves that collector running and stops it from renaming spans. PR #2607 stopped the gateway from logging every bus message. This patch does not touch that logging.

## Related tickets

No related ticket found. Searched open and closed issues for signal-gateway, orion-signal-gateway, and turn-trace observability. The hits were about other work.

## What this changes

After Hub, the harness governor, and the collector are restarted, a unified turn can be two spans on one trace: Hub around the governor call, and the governor around the Claude process. The spans carry the correlation id. The cognition row can store that trace id. The writer was dropping a payload `metadata` dict when the column attribute was renamed, and this patch copies it onto `metadata_`, `metadata_json`, and the three ChatGPT tables that had no later copy. The execution-steps panel prints the trace id, and it can open Grafana when `HUB_OTEL_GRAFANA_BASE_URL` is set. None of that is visible on the running system yet. A typed chat, the car clock, endogenous outreach, reading, and curiosity all reach this span. `utterance_origin` and `turn_source` say which.

## What this does not do

It does not stop the gateway, remove the Organ Signals tab, or start the collector under a new roster id. It does not set `HUB_OTEL_GRAFANA_BASE_URL`. It does not add spans for cortex-orch, cortex-exec, or `orion-llm-gateway`. It does not rebuild or recreate Hub, the governor, the sql writer, or cortex-exec. It does not show a live chat in Grafana. That proof waits on a rebuild Juniper has not approved. A turn that defers or refuses before the governor call has no trace.

## Summary

- The collector no longer upserts `service.name=orion-signal-gateway`.
- Hub opens one span, `chat.turn`, around `HarnessGovernorClient.run` for a unified chat only.
- The harness request carries `otel_trace_id` and `otel_span_id`. The governor opens `fcc.motor` as a child around the Claude process.
- Only `otel_trace_id` is copied onto the cortex-exec request, into `cognition_traces.metadata.otel_trace_id`, and into Hub's cache.
- `GET /api/cognition/trace/{correlation_id}` adds `grafana_explore_trace_url` when the Grafana base URL is set. The execution-steps panel prints `otel_trace_id` and says "Open in Grafana" for an http(s) URL.

## Outcome moved

A unified chat can be one Tempo trace whose spans keep their own service names, and the cognition row can point at that trace. The organ-signal tab is unchanged.

## Current architecture

`orion-signals` is a launcher. Core starts the bus and `orion-signal-gateway`. The gateway's compose file also starts the collector, Tempo, and Grafana. The collector received spans on 4317 and stamped `service.name=orion-signal-gateway`. A Hub chat in Orion mode calls the harness governor, which runs one Claude process, then finalize calls cortex-exec. Those envelopes left `trace` empty, and Hub stored `otel_trace_id` as null. The execution-steps panel linked to Organ Signals.

## Architecture touched

- Collector config in `services/orion-signal-gateway/otel/collector-config.yaml`.
- Hub unified-turn dispatch, the harness governor client, and the cognition-trace cache and API.
- Harness governor motor run, and `HarnessCortexClient.execute_plan`.
- Cortex-exec cognition-trace metadata.
- Hub and governor `.env_example` and requirements. No compose change. Both services already load `.env`.

## Files changed

- `services/orion-signal-gateway/otel/collector-config.yaml`: drop the resource processor that renamed every span.
- `orion/observability/turn_span.py`: the two spans, batch export when an endpoint is set, drop export when it is not.
- `orion/observability/otel_ids.py`: 32-hex trace id and 16-hex span id, rejecting all-zero ids.
- `orion/hub/turn_orchestrator.py`: `dispatch_unified_harness_run` wraps the one unified-chat call.
- `services/orion-hub/scripts/harness_governor_client.py`: both ids on the harness envelope, or neither.
- `services/orion-harness-governor/app/bus_listener.py`: child span around the motor; trace id onto the cortex client. The governor logs `harness_motor_span` with the correlation id and both OpenTelemetry ids.
- `orion/harness/cortex_client.py`: exec envelope gets `otel_trace_id` only.
- `services/orion-cortex-exec/app/main.py`: metadata write from the request envelope.
- `services/orion-sql-writer/app/worker.py`: a payload key `metadata` is copied onto `metadata_` and onto `metadata_json`. The three ChatGPT tables that publish `metadata` and have no later copy (`chat_gpt_conversation`, `chat_gpt_derived_example`, `chat_gpt_import_run`) get it on `meta`. `ChatGptMessageSQL` still nests that dict under `message_metadata`. `ChatMessageSQL` has no `metadata` field on its schema.
- `services/orion-hub/scripts/cognition_trace_cache.py`: store the id from metadata.
- `services/orion-hub/scripts/api_routes.py`: Grafana URL on the cognition-trace response.
- `services/orion-hub/static/js/thought-process.js`: "Open in Grafana" replaces "View in Organ Signals". The footer also prints `otel_trace_id` when the id is 32 hex and not all zeros. The panel cannot tell a dropped export from a stored trace.
- Hub `.env_example` and `requirements.txt`: service name, exporter endpoint, OpenTelemetry 1.27.0 (Hub's image is fastapi 0.111.0).
- Governor `.env_example` and `requirements.txt`: the same env keys. The SDK and grpc exporter are `>=1.44,<1.46`. The live governor image is fastapi 0.163.1, which requires `opentelemetry-api>=1.44`, so 1.27.0 would downgrade it. The API pin is left to FastAPI.
- Tests and the spec `docs/superpowers/specs/2026-12-18-retire-signals-keep-observability.md`.

## Schema / bus / API changes

- Added: `otel_span_id` beside `otel_trace_id` on `harness.run.request.v1` only. `grafana_explore_trace_url` on `GET /api/cognition/trace/{correlation_id}` when the base URL and the id are valid.
- Removed: the collector `service.name` upsert.
- Renamed: nothing.
- Behavior changed: `cognition_traces.metadata` is written from the payload's `metadata` dict, including `otel_trace_id` when the id is valid. Before this, that column stayed null. The same copy lands on `evidence_units.metadata` when the bus payload still says `metadata`, and on `meta` for the three ChatGPT tables named above. Hub's cache stops hard-coding null. The execution-steps footer prints the trace id.
- Compatibility notes: no new channel, column, or `OrionSignalV1` field. `derive_child` is unchanged. Callers of `HarnessGovernorClient.run` that omit the new kwargs are unchanged.

## Env/config changes

- Added keys: `OTEL_SERVICE_NAME` and `OTEL_EXPORTER_OTLP_ENDPOINT` on `orion-hub` (`http://127.0.0.1:4317`) and `orion-harness-governor` (`http://host.docker.internal:4317`).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: `services/orion-hub/.env_example`, `services/orion-harness-governor/.env_example`.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub` and `--all-keys orion-harness-governor`. `--check` is run again on the commit that adds those keys.
- skipped keys requiring operator action: `HUB_OTEL_GRAFANA_BASE_URL` stays empty until an explicit yes.

## Tests run

```text
DATABASE_URL= PYTHONPATH=<worktree> .venv/bin/python -m pytest \
  orion/observability/tests/test_turn_span.py \
  orion/harness/tests/test_cortex_client_otel_trace.py \
  services/orion-signal-gateway/tests/test_collector_does_not_stamp_service_name.py \
  services/orion-cortex-exec/tests/test_cognition_trace_metadata.py \
  -q
passed

services/orion-hub: test_harness_request_otel_trace.py, test_dispatch_unified_harness_span.py, \
  test_cognition_trace_api.py, test_observability_api.py, test_chat_stance_debug_panel.py
passed

services/orion-harness-governor: test_turn_span_wiring.py, test_finalize_reply_budget.py
passed

node --test services/orion-hub/static/js/thought-process.test.js
13 passed

Review fixes, same interpreter, DATABASE_URL empty:
  orion/observability/tests/test_turn_span.py and
  services/orion-sql-writer/tests/test_cognition_trace_metadata_column.py: 7 passed
  services/orion-hub tests/test_dispatch_unified_harness_span.py and
  tests/test_observability_api.py: 8 passed
  services/orion-harness-governor/tests/test_turn_span_wiring.py: 2 passed

Break-the-line: deleting the metadata write failed test_metadata_keeps_only_a_valid_otel_trace_id (KeyError). Starting the child with no parent context failed test_hub_and_governor_share_one_trace (two trace ids). Both lines were restored and the tests passed.
```

## Evals run

```text
No eval harness sends a live Orion-mode chat and reads Tempo. The unit tests are the gate. A live chat in Grafana is UNVERIFIED.
```

## Docker/build/smoke checks

```text
No image rebuild. No container restart. OpenTelemetry 1.27.0 was already installed in the primary checkout's .venv, which is what the tests imported.
```

## Review findings fixed

- Finding: a two-span test that nested the governor span inside the still-open Hub span passed even when the remote parent context was not set. That is not how the governor process runs.
  - Fix: the test starts the child after the Hub span closes, and `span_scope` sets that parent context from the two ids.
  - Evidence: with the context line removed, `test_hub_and_governor_share_one_trace` failed on two different trace ids. Restored, it passed.
- Finding: a read-only review of the branch reported no high-signal bugs. A second pass reported the contracts hold.
  - Fix: none required.
  - Evidence: those two reviews, after the tests above.
- Finding: Orion's first review. The SQL writer drops payload key `metadata` because the attribute is `metadata_`. 567,610 cognition rows, 0 with metadata. The governor pin `opentelemetry-api==1.27.0` would downgrade the API FastAPI 0.163.1 already requires (`>=1.44`). The cognition Grafana helper used the looser id check, which accepts 32 zeros. The spans carried no correlation id. A batch export had no flush on shutdown. An already-installed tracer provider was kept with no log.
  - Fix: `_row_kwargs` copies the dict onto `metadata_`. The governor pins the SDK and grpc exporter at `>=1.44,<1.46` and does not pin the API. The cognition URL uses `valid_trace_id`. Both spans set `correlation_id`; the Hub span also sets `utterance_origin` and `turn_source`. Shutdown calls `force_flush` (2s). An existing provider logs a warning and is left in place.
  - Evidence: `test_cognition_trace_metadata_column.py`, the span attribute assertions, `test_cognition_trace_rejects_an_all_zero_trace_id`, and the governor wiring test. No image was built. The live collector config on the primary checkout still has the upsert.
- Finding: Orion's third review. A blank exporter was silent, so a row id with nothing in Tempo could not be told from a stored trace. The governor did not log the two ids. `metadata_json` and three ChatGPT `meta` columns still dropped a payload `metadata` dict. Evidence's direct route would store `{}` because the column is not null.
  - Fix: a drop exporter logs `OTEL tracing: dropping spans (no export)`. The governor logs `harness_motor_span` with the correlation id and both ids. The panel prints `otel_trace_id`. `_row_kwargs` copies the dict onto `metadata_json`, and onto `meta` for `chat_gpt_conversation`, `chat_gpt_derived_example`, and `chat_gpt_import_run`.
  - Evidence: the drop-log assertion, the governor wiring test, and `test_cognition_trace_metadata_column.py`. The external-room census is still permission denied for `orion_readonly`. No image was built.

## Restart required

Not run. These images bake the Python. A restart of the old container does not load it. This waits for an explicit yes, after this merges and the primary checkout is updated. It does not set the Grafana base URL.

Rebuild and recreate:

- `orion-hub`. Static files are bind-mounted, so the panel script follows the checkout. The span and the API are in the image.
- `orion-harness-governor`.
- `orion-athena-sql-writer`.
- The cortex-exec image, then recreate `orion-athena-cortex-exec-background` only. The governor's finalize RPC goes to `orion:cortex:exec:request:background`. The legacy, chat, and spark containers listen on other channels. They share the image, and they do not need a recreate for this patch.

Restart one container, no rebuild, and no compose down of that stack:

- `docker restart orion-signal-gateway-otel-collector-1`. Its config is bind-mounted from the primary checkout, and that file still has the `service.name` upsert. A restart before the pull still stamps the gateway name. Tempo stays up. Its store is the volume `orion-signal-gateway_tempo-data` at `/var/tempo` on `orion-signal-gateway-otel-tempo-1`. Grafana stays up.

The exporter env keys are already in the running Hub and governor containers (started 2026-12-18 05:16 UTC). Nothing in those images reads them yet. `HUB_OTEL_GRAFANA_BASE_URL` is set and empty. From inside the governor, TCP to `host.docker.internal:4317` connected.

## Risks / concerns

- Opened: issue #5433. `orion_readonly` cannot count `external_room_messages.metadata` or `external_room_participants.metadata`. The copy in this patch is forward-only until that count exists.
- Severity: the live proof is still missing.
- Concern: Tempo will not show a new chat until Hub, the governor, and the collector restart, and the panel stays without a Grafana link until `HUB_OTEL_GRAFANA_BASE_URL` is set.
- Mitigation: the gateway stays up. The next patch is the retirement, and only after one real Orion-mode chat is visible.
- Severity: low.
- Concern: Hub's reading-test pin is `opentelemetry-api>=1.44,<1.46`, while the image pins 1.27.0. Those installs are separate.
- Mitigation: the SDK is imported inside the span functions, so a process without the SDK still imports the module and skips the span.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5393
