# Orion Signals — mesh launcher

`orion-signals` is not a runtime service. It is the launcher for the bus and the trace stack, plus the organ services in the later tiers.

The roster (`roster.v1.yaml`) is the machine-readable source of truth for which compose services belong to each tier.

## Tier definitions

| Tier | Includes | Purpose |
|------|----------|---------|
| **core** | `orion-bus` (bus-core), `orion-otel-stack` | Redis bus, plus the collector, Tempo, and Grafana |
| **tier1** | core + organ producers | Biometrics, equilibrium, collapse-mirror, cortex-exec, recall, memory-consolidation |
| **tier2** | tier1 + spark-concept-induction | Concept induction. It does not consume `orion:signals` |
| **routing** | cortex-gateway, cortex-orchestrator, llm-gateway | Chat/cortex routing lane (additive — does not include tier1/tier2 unless you launch `full`) |
| **full** | all tiers | Organs plus the routing lane |

Tiers are cumulative: `tier1` includes `core`, `tier2` includes `tier1`, and `full` includes everything.

`orion-otel-stack` uses compose directory `services/orion-signal-gateway`. That directory name stays. The gateway container and the bundled Redis are not in the compose file. Core starts `otel-tempo`, `otel-collector`, and `otel-grafana` only.

Chat traces are the Hub span `chat.turn` and the harness governor span `fcc.motor`. The execution-steps panel prints the trace id and, when `HUB_OTEL_GRAFANA_BASE_URL` is set, an Open in Grafana link.

## Prerequisites

1. **Docker network** — `app-net` must exist as an external network:

   ```bash
   docker network create app-net
   ```

2. **Per-service `.env` files** — each service in the roster needs its own `services/<compose_dir>/.env` synced from `.env_example`. Run from repo root:

   ```bash
   python scripts/sync_local_env_from_example.py
   ```

3. **`ORION_BUS_URL`** — set in `services/orion-signals/.env`. For mesh operation this must be `redis://<tailscale-node-ip>:6379/0` (not `bus-core` hostname from the host).

4. **Hub is external** — `orion-hub` uses `network_mode: host` and is not started by this stack.

## Launch

From repo root (or anywhere — scripts resolve `REPO_ROOT`):

```bash
# Default tier from SIGNALS_TIER in .env (core)
./services/orion-signals/scripts/up.sh

# Explicit tier
./services/orion-signals/scripts/up.sh tier1
./services/orion-signals/scripts/up.sh tier2
./services/orion-signals/scripts/up.sh routing   # routing only (additive launch)
./services/orion-signals/scripts/up.sh full
```

## Smoke check

```bash
./services/orion-signals/scripts/smoke.sh
```

Checks:

- Redis `PONG` via `bus-core` container (if running)
- Tempo `/ready`
- Grafana `/api/health`
- Collector metrics on port 8889

## Stop

Reverse-order teardown:

```bash
./services/orion-signals/scripts/down.sh [core|tier1|tier2|routing|full]
```

`down.sh` stops containers. It does not remove the Tempo volume `orion-signal-gateway_tempo-data`.

`down.sh` then `up.sh core` leaves the old gateway and bundled Redis containers running. Their compose services are gone, and those containers still restart unless stopped. Drop them without deleting volumes:

```bash
docker compose \
  --env-file services/orion-signal-gateway/.env \
  --env-file services/orion-signals/.env \
  -f services/orion-signal-gateway/docker-compose.yml \
  up -d --remove-orphans otel-tempo otel-collector otel-grafana
```

Do not pass `-v`. That would delete `orion-signal-gateway_tempo-data`.

## Restart

After `.env` or roster changes:

```bash
./services/orion-signals/scripts/down.sh full
./services/orion-signals/scripts/up.sh full
```

Restart the trace stack:

```bash
docker compose \
  --env-file services/orion-signal-gateway/.env \
  --env-file services/orion-signals/.env \
  -f services/orion-signal-gateway/docker-compose.yml \
  restart otel-collector otel-tempo otel-grafana
```

A deploy that removes the gateway service leaves the old gateway and bundled Redis containers running until compose is run with `--remove-orphans`, or those two containers are stopped by name. Do not remove the Tempo volume.

## Files

| File | Role |
|------|------|
| `roster.v1.yaml` | Tier → compose service mapping |
| `.env_example` | Launcher operator contract |
| `scripts/up.sh` | Cumulative tier launcher |
| `scripts/down.sh` | Reverse-order stop |
| `scripts/smoke.sh` | Bus + trace-stack health checks |
| `tests/` | Roster and script gate tests |
