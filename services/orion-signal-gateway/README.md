# orion-signal-gateway

The gateway container and its bundled Redis are retired. This directory still holds the collector, Tempo, and Grafana. The launcher starts those three as roster id `orion-otel-stack`. Do not add the gateway service back.

The Python package remains so the adapter tests still run. Nothing in the roster starts the process.

Chat traces are `chat.turn` on Hub and `fcc.motor` on the harness governor. The execution-steps panel prints the id. Open in Grafana appears when `HUB_OTEL_GRAFANA_BASE_URL` is set.

## What it does

Each organ publishes raw telemetry to the Orion bus (Redis pub/sub). This gateway subscribes,
routes each event through the matching adapter, normalizes dimensions via EWMA bands, and emits
a typed `OrionSignalV1` to `orion:signals` (and organ-specific sub-channels).

## Architecture

```
Orion Bus (Redis)
  └─ organ event (e.g. biometrics.induction.v1)
       └─ AdapterRegistry.route()
            └─ BiometricsAdapter.adapt()  →  OrionSignalV1
                 └─ SignalWindow.put()
                      └─ publish → orion:signals.*
```

Causal parents are resolved from the `SignalWindow` — the most recent non-stale signal per organ
is available for endogenous/hybrid organs to reference.

### `rpc_health` organ (Step 3 of the transport-domain RPC-health redesign)

`docs/superpowers/specs/2026-07-23-rpc-health-signal-gateway-wiring-design.md`. Subscribes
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

## Key endpoints

| Method | Path             | Description                              |
|--------|------------------|------------------------------------------|
| GET    | `/health`        | Liveness check — returns `{"status":"ok"}` |
| GET    | `/signals/active`| All non-stale signals in the current window |

## Environment variables

Copy `.env_example` to `.env` and adjust:

| Variable               | Default                      | Description                       |
|------------------------|------------------------------|-----------------------------------|
| `SIGNAL_GATEWAY_HTTP_PORT` | `8879`                   | Host port mapped to container `8000` (compose / curl) |
| `SERVICE_NAME`         | `orion-signal-gateway`       | Reported in OTEL spans            |
| `SERVICE_VERSION`      | `0.1.0`                      |                                   |
| `NODE_NAME`            | `athena`                     | Physical node identifier          |
| `ORION_BUS_URL`        | `redis://orion-redis:6379/0` | Redis connection string           |
| `ORION_BUS_ENABLED`    | `true`                       | Set `false` to disable bus I/O    |
| `LOG_LEVEL`            | `INFO`                       |                                   |
| `SIGNAL_WINDOW_SEC`    | `30.0`                       | TTL for the in-memory signal window |
| `SIGNALS_OUTPUT_CHANNEL` | `orion:signals`            | Base pub/sub channel for output   |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | _(unset)_             | OTLP gRPC endpoint (e.g. `http://otel-collector:4317`) |
| `OTEL_CONSOLE_EXPORT`    | `false`                      | Log spans to stdout (dev only)    |
| `OTEL_DIMENSION_ALLOWLIST` | JSON list (see defaults in `app/settings.py`) | Keys permitted on spans as `dim.*`; metric keys ending in `_level`, `_trend`, `_volatility` are also emitted. Never attaches `summary`, raw payload fields, or `notes` to spans. |
| `TEMPO_HTTP_PORT` | `3200` | Compose only: host port for Tempo HTTP/query API. |
| `TEMPO_OTLP_GRPC_PORT` | `14317` | Compose only: host OTLP gRPC (differs from collector `4317` to avoid clashes). |
| `TEMPO_OTLP_HTTP_PORT` | `14318` | Compose only: host OTLP HTTP. |
| `GRAFANA_HTTP_PORT` | `3001` | Compose only: host port for Grafana. |
| `GRAFANA_ANONYMOUS_ENABLED` | `true` | Compose only: Grafana anonymous login (set `false` + admin password on shared networks). |

## OpenTelemetry

Adapter-emitted signals get a span named `signal.{organ_id}.{signal_kind}` with attributes
`organ_id`, `organ_class`, `signal_kind`, `correlation_id`, and `dim.*` (spec §5). Hybrid and
endogenous signals inherit `trace_id` from the **first registry-listed parent** (``causal_parent_organs`` order) that has
`otel_trace_id` / `otel_span_id` in the current `SignalWindow`. Exogenous signals start a new trace.
If multiple parents carry OTEL context and **trace_ids disagree**, the gateway keeps first-wins for span linkage, emits a structured **warning** log (`orion_signal_parent_trace_disagreement`), and appends a **note** to the signal when a slot is free under the five-note cap.

## Multi-instance deployment (operator checklist)

Supported models:

- **(A) Singleton writer:** one gateway replica consumes organ bus traffic and publishes `orion:signals:{organ_id}` (recommended default).
- **(B) N replicas:** only with **downstream dedupe** by `signal_id` **and** gateway-side partitioning or leader election so **at most one** replica adapts a given raw channel.

**Unsupported:** multiple full subscribers republishing the same raw events with no dedupe or partitioning (duplicate `signal_id` / conflicting parent resolution).

Compose / Helm comments should state which model applies. Do not advertise multi-replica HA without meeting **(B)**.

### Cognition trace adapter removed (2026-07-28)
`CognitionTraceAdapter` (`cognition_run`/`cognition_step` signals from `orion:cognition:trace`)
and the `orion:cognition:*` entry in `ORGAN_CHANNELS` were removed. Its only real consumer was
`orion-hub`'s debug-only `SignalsInspectCache`; `orion-substrate-runtime`'s
`execution_trajectory` reducer (built from `GrammarEventV1`, the doctrinal substrate trace —
see `docs/context-engineering/00_substrate_trace_doctrine.md`) already does this job for real
and has a real consumer (`orion-spark-introspector`'s `inner_state.py`). See
`docs/superpowers/specs/2026-07-28-cognition-trace-signal-gateway-consumer-audit.md`.

## Bus semantics (Redis)

Default wiring uses Redis **pub/sub** (see mesh compose). Expect **at-most-once** delivery per subscriber and **no cross-channel ordering** guarantee. Under load, the gateway processes envelopes inline; slow adapters increase lag and can affect **parent resolution** inside `SIGNAL_WINDOW_SEC` (stale or missing parents if the window is exceeded). Reordering across channels can break lineage expectations—size the window and organ publish rates accordingly.

## Signal window vs `ttl_ms` vs Hub

| Concept | Role |
|--------|------|
| `ttl_ms` on `OrionSignalV1` | Hint for consumers (default 15s in schema). |
| `SIGNAL_WINDOW_SEC` | Gateway in-memory horizon for `prior_signals` / parent lookup (default 30s). |
| Hub cache (phase 2b) | Should be **≥** gateway window or explicitly aligned so operators do not see newer gateway state than Hub. |

## Graduation / dedupe

First-party consumers should treat **`signal_id`** (and when present **`source_event_id`**) as the idempotency key. Set **`SUPPRESS_ADAPTED_WHEN_PASSTHROUGH=true`** (with **`PASSTHROUGH_DEDUPE_WINDOW_SEC`**) to skip adapter emits when a passthrough for the same **`(organ_id, source_event_id)`** was seen recently; otherwise consumers dedupe on ingest.

## Self-hardening graduation

An organ publishes a validated `OrionSignalV1` payload using envelope kind
`signal.{organ_id}.{signal_kind}` on `orion:signals:{organ_id}`. The gateway treats that as
passthrough (no adapter), re-emits it, and skips adapter spans. Events whose kind is not this
prefix (for example `spark.signal.v1`) continue through organ adapters.

**Collector vs organ-bus biometrics:** the mesh causal chain uses **gateway-emitted biometrics signals**; Prometheus / DCGM sidecars remain parallel infra telemetry unless explicitly wired as parents in the registry.
