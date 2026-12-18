# orion-signal-gateway

The gateway container and its bundled Redis are retired. This directory still holds the collector, Tempo, and Grafana. The launcher starts those three as roster id `orion-otel-stack`. Do not add the gateway service back.

The Python package remains so the adapter tests still run. Nothing in the roster starts the process.

Chat traces are `chat.turn` on Hub and `fcc.motor` on the harness governor. The execution-steps panel prints the id. Open in Grafana appears when `HUB_OTEL_GRAFANA_BASE_URL` is set.

## What the package still does

Nothing starts this process. Adapter tests still build an `OrionSignalV1` from an organ event. They do not publish it. The model rejects `otel_trace_id`, `otel_span_id`, and `otel_parent_span_id`.

The old process subscribed to organ channels, adapted each event, and published `OrionSignalV1` on `orion:signals`. That container is gone.

### `rpc_health` adapter (tests only)

The container that subscribed is gone. This adapter remains so its tests still run. Design note: `docs/superpowers/specs/2026-07-23-rpc-health-signal-gateway-wiring-design.md`. It used to subscribe
`orion:rpc_health:*` (added to `ORGAN_CHANNELS`); `RpcHealthAdapter`
(`orion/signals/adapters/rpc_health.py`) maps `RpcHealthSnapshotV1` envelopes (published by
`orion-cortex-exec`/`orion-cortex-orch` when `RPC_HEALTH_PUBLISH_ENABLED=true` there) into an
`exogenous` `rpc_transport_health` signal: `level` = success fraction for the window,
`confidence` = scales with real call volume observed (an empty window is healthy-by-absence,
not a failure, so `level` stays 1.0 but `confidence` drops instead), `latency_level` = inverse
of `success_latency_ms_p95`. **Per-producer `organ_id`, keyed by `(service, instance)`**, not one
shared id: `rpc_health_<service>` for a service's primary instance (`instance` unset or `"main"`,
e.g. `rpc_health_cortex_orch`) and `rpc_health_<service>__<instance>` otherwise (the four
cortex-exec lane containers: `rpc_health_cortex_exec__{legacy,chat,spark,background}`).
`SignalWindow` keys its current-state view by `organ_id` alone, so a shared id across producers
would make each publish silently overwrite the previous producer's entry. Since 2026-09-24 this is
a pass-through, not a whitelist: an unregistered producer (hub, durable-runs, ...) still gets its
own exogenous signal instead of being dropped (`_organ_id_for()` in the adapter). Only
`rpc_health_cortex_orch` is registered; the former single `rpc_health_cortex_exec` organ, which
all four exec lanes overwrote, is retired, and the per-lane ids pass through unregistered. The
optional per-hop `channel_latency` field of `RpcHealthSnapshotV1` is ignored by this adapter
(consumed by orion-equilibrium-service's transport gate).

**Not the same pipeline as `orion-equilibrium-service`'s `transport` metacog trigger.** That
trigger's Option A subscribes to the same `orion:rpc_health:snapshot` channel as a second,
independent consumer, feeding `orion_metacog` instead of this service's `SignalWindow`/
`orion:signals:*`. Same source data, two separate destinations — see that service's README,
"The metacog trigger family — big picture", if you're trying to trace where this data ends up.

## Trace stack

Start it from the launcher, not by bringing this whole compose file up as a gateway:

```bash
./services/orion-signals/scripts/up.sh core
```

That starts `otel-tempo`, `otel-collector`, and `otel-grafana` on Docker network `app-net`. The compose file has no gateway service and no bundled Redis.

### Observability services

These services are the compose file (all on Docker network **`app-net`**):

| Service | Role | Default host ports |
|--------|------|---------------------|
| **otel-collector** | Receives OTLP from Hub and the harness governor; forwards traces to Tempo; exposes Prometheus scrape on **`:8889`** | `4317` (gRPC), `4318` (HTTP), `8889` (metrics) |
| **otel-tempo** | Trace backend (Grafana Tempo), OTLP ingest | `3200` (HTTP query API), `14317` (OTLP gRPC on host — avoids clashing with the collector’s `4317`), `14318` (OTLP HTTP) |
| **otel-grafana** | Operator UI; Tempo datasource is provisioned as uid **`tempo`** | `3001` → container `3000` (`GRAFANA_HTTP_PORT`) |

**Hub deep links:** Configure Hub with **`HUB_OTEL_GRAFANA_BASE_URL`** (e.g. `http://127.0.0.1:3001`) and, if needed, **`HUB_OTEL_GRAFANA_ORG_ID`** (default `1` for single-org Grafana) so `GET /api/cognition/trace/{correlation_id}` and `/api/observability/grafana-tempo-trace/{trace_id}` can return a Grafana Explore URL for the **32-character lowercase hex** trace id. See `services/orion-hub/.env_example`. Do not set the live base URL without a yes for that write.

**Metrics:** this compose file does **not** run a Prometheus server. Scrape the collector on the host at **`http://127.0.0.1:8889/metrics`** from your own Prometheus (or add a `prometheus` service in a follow-up).

**Security / Grafana auth:** by default, compose sets **`GRAFANA_ANONYMOUS_ENABLED=true`** (via `.env`) for local use. For any shared or routed network, set **`GRAFANA_ANONYMOUS_ENABLED=false`**, set **`GF_SECURITY_ADMIN_PASSWORD`** (or your org’s auth), and set **`GF_AUTH_DISABLE_LOGIN_FORM=false`** so login is not disabled while anonymous is off. See [Grafana configuration](https://grafana.com/docs/grafana/latest/setup-grafana/configure-grafana/).

**Smoke:** With the trace stack up, `services/orion-signals/scripts/smoke.sh` checks Tempo `/ready`, Grafana `/api/health`, and collector metrics. A real check is a Hub `chat.turn` with a child `fcc.motor` span in Tempo. `scripts/e2e_otel_phase1.py` only posts a synthetic span and does not count.

## Retired process

Compose does not publish `/health` or `/signals/active`, and it does not map port 8879. The bundled Redis hostname `orion-redis` is gone. `.env_example` still lists the unused package keys so a copied file does not surprise the tests. The keys compose still reads are `TEMPO_HTTP_PORT` (3200), `TEMPO_OTLP_GRPC_PORT` (14317), `TEMPO_OTLP_HTTP_PORT` (14318), `GRAFANA_HTTP_PORT` (3001), and `GRAFANA_ANONYMOUS_ENABLED` (true).

## OpenTelemetry

A processor test starts a local span named `signal.{organ_id}.{signal_kind}`. That span is not exported by a running gateway, and the published signal does not carry `otel_trace_id`, `otel_span_id`, or `otel_parent_span_id`. Chat traces are `chat.turn` and `fcc.motor`, recorded by the collector in this directory.

The old operator checklist for running gateway replicas is retired with the container. Do not add a replica back.
