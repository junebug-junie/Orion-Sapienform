## Why this exists

PR #5466 retired the organ-signal gateway, the Organ Signals Hub tab, and the memory-consolidation signal publish. Juniper reviewed that decision and asked to restore signals because their purpose is recording and normalizing signals across Orion's organs, not only tracing a chat turn.

## The broader arc

This reverses the retirement step in `docs/superpowers/specs/2026-12-18-retire-signals-keep-observability.md` (which followed `docs/superpowers/specs/2026-12-09-turn-trace-observability-proposal.md`, merged as PR #5032), while keeping PR #5393's chat-turn OpenTelemetry tracing intact.

## What came before

PR #5393 added chat-turn OpenTelemetry spans (`chat.turn` on Hub and `fcc.motor` on the harness governor) and removed the collector's `service.name` overwrite. PR #5466 then removed the signal gateway, its bundled Redis, Hub's Organ Signals tab and signal cache, `OrionSignalV1` OpenTelemetry fields, the substrate signal bus worker, and memory consolidation's organ-signal publish. This branch reverts PR #5466 without touching PR #5393.

## Related tickets

- Issue #5506 asked whether to retire the 208 leftover organ-signal metrics after the gateway was removed; restoring the gateway keeps those metrics in place.
- Issue #5485 asked whether `orion:signals` and `orion:signals:*` stay in the bus catalog; restoring the gateway keeps them active with their declared consumers.
- Issue #5475 tracks setting `HUB_OTEL_GRAFANA_BASE_URL` on Hub so trace links open Grafana; this branch does not change that env value.

## What this changes

After merge and deploy, the `orion-signal-gateway` container and its bundled Redis return in compose, the `orion-signals` launcher manages the gateway again, Hub restores the Organ Signals tab and `/api/signals/active`, `/api/signals/layers`, and `/api/signals/trace/{trace_id}` routes, memory consolidation resumes publishing `orion:signals:memory_consolidation`, and `OrionSignalV1` carries its `otel_*` fields again. Chat-turn tracing from PR #5393 stays unchanged.

## What this does not do

- It does not deploy, start, or restart any live container. Live behavior is `UNVERIFIED` until merge and deploy.
- It does not add long-term SQL or graph persistence for organ signals; the restored gateway keeps its 30-second in-memory window.
- It does not revert PR #5393 (`orion/observability/turn_span.py`, `collector-config.yaml`, or `thought-process.js`).
- It does not set `HUB_OTEL_GRAFANA_BASE_URL` (issue #5475).

## Summary

- Reverts PR #5466 (`e420fa9f94`) across 45 files, keeping the historical report `docs/superpowers/pr-reports/2026-12-18-retire-signal-gateway-pr.md`.
- Restores `orion-signal-gateway` and `orion-redis` in `services/orion-signal-gateway/docker-compose.yml` and restores the `orion-signals` roster and launcher scripts (`up.sh`, `down.sh`, `smoke.sh`).
- Restores Hub's `SignalsInspectCache`, Organ Signals tab (`organ-signals-graph-ui.js`, `index.html`, `app.js`), and `/api/signals/*` inspect routes.
- Restores `OrionSignalV1` `otel_*` fields, `orion/substrate/signal_bus_worker.py`, `orion/substrate/signal_bridge.py` provenance copy, and memory-consolidation's `orion:signals:memory_consolidation` publish.
- Regenerates `config/metrics/metric_definitions.lock.json` (768 definitions) via `scripts/check_definition_drift.py --update`.

## Outcome moved

Restores the live organ-signal gateway, Hub Organ Signals inspect surface, and organ-signal bus catalog entries removed by PR #5466.

## Current architecture

On `origin/main` (`2f077a502d`), `services/orion-signal-gateway/docker-compose.yml` runs only `otel-tempo`, `otel-collector`, and `otel-grafana` under roster id `orion-otel-stack`. Hub serves only `/api/signals/correlation/{id}` from the cognition-trace cache, and memory consolidation does not publish `orion:signals:memory_consolidation`.

## Architecture touched

- `services/orion-signal-gateway/` (compose, processor, README, tests)
- `services/orion-signals/` (roster, `up.sh`, `down.sh`, `smoke.sh`, `.env_example`, README, tests)
- `services/orion-hub/` (`SignalsInspectCache`, API routes, `main.py`, `settings.py`, `.env_example`, templates, `app.js`, `organ-signals-graph-ui.js`, tests)
- `services/orion-memory-consolidation/` (`worker.py`, `settings.py`, `.env_example`, README, evals, tests)
- `orion/signals/` (`models.py`, `registry.py`, `adapters/`) and `orion/substrate/` (`signal_bridge.py`, `signal_bus_worker.py`)
- `orion/bus/channels.yaml` and `config/metrics/metric_definitions.lock.json`
- `.github/workflows/orion-signal-gateway-tests.yml`

## Files changed

- 45 files reverted from PR #5466 (`e420fa9f94`), with `config/metrics/metric_definitions.lock.json` freshly re-locked against `origin/main` (`2f077a502d`), `config/integration/organs.yaml` registering `orion:signals:memory_consolidation` under `memory` (`6f61a6b`), Orion review fixes (`06c35aa` and Round 2 fallback fix in `api_routes.py`), plus this report `docs/superpowers/pr-reports/2026-12-19-restore-signal-gateway-pr.md`.

## Schema / bus / API changes

- Added: `OrionSignalV1.otel_trace_id`, `otel_span_id`, `otel_parent_span_id`; Hub `GET /api/signals/active`, `GET /api/signals/layers`, `GET /api/signals/trace/{trace_id}`; bus channel `orion:signals:memory_consolidation` (`memory-consolidation` -> `orion-signal-gateway`).
- Removed: `orion-otel-stack` roster id (replaced by `orion-signal-gateway`).
- Renamed: None.
- Behavior changed: `orion:signals` and `orion:signals:*` declared consumers restored in `orion/bus/channels.yaml`; `GET /api/signals/correlation/{id}` checks `SignalsInspectCache` before falling back to cognition traces.
- Compatibility notes: PR #5393's `otel_trace_id` on `BaseEnvelope.trace`, `cognition_traces.metadata.otel_trace_id`, and `collector-config.yaml` (no `service.name` upsert) are unchanged.

## Env/config changes

- Added keys: Restored `SIGNALS_INSPECT_*` and `TRACE_CACHE_*` keys in `services/orion-hub/.env_example`; `TURN_CHANGE_SUBSTRATE_THRESHOLD` and `CHANNEL_SIGNALS_PREFIX` in `services/orion-memory-consolidation/.env_example`; gateway keys in `services/orion-signals/.env_example`.
- Removed keys: None.
- Renamed keys: None.
- `.env_example` updated: Yes (`orion-hub`, `orion-memory-consolidation`, `orion-signals`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` exits 0 (live `.env` already had the 11 restored keys).
- skipped keys requiring operator action: None.

## Tests run

```text
DATABASE_URL="" PYTHONPATH=".:services/orion-signal-gateway" .venv/bin/python -m pytest services/orion-signal-gateway/app/tests services/orion-signal-gateway/tests services/orion-signals/tests orion/signals/adapters/tests tests/test_substrate_signal_bridge.py -q
-> 127 passed, 2 skipped

DATABASE_URL="" PYTHONPATH=".:services/orion-hub" .venv/bin/python -m pytest services/orion-hub/tests/test_signals_inspect_api.py services/orion-hub/tests/test_organ_signals_graph_hub_tab.py services/orion-hub/tests/test_organ_signals_correlation_mode.py services/orion-hub/tests/test_observability_api.py services/orion-hub/tests/test_chat_stance_debug_panel.py services/orion-hub/tests/test_correlation_id_propagation.py services/orion-hub/tests/test_hub_listeners_resubscribe.py services/orion-hub/tests/test_substrate_review_runtime_hub_debug.py -q
-> 72 passed, 1 skipped

DATABASE_URL="" PYTHONPATH=".:services/orion-memory-consolidation" .venv/bin/python -m pytest services/orion-memory-consolidation/tests/test_classify_turn_change.py -q
-> 27 passed

.venv/bin/python scripts/check_definition_drift.py --gate
-> 768 metric definitions (0 changed, 0 high severity), PASS

.venv/bin/python scripts/check_metric_lineage.py --gate
-> PASS

.venv/bin/python scripts/sync_local_env_from_example.py --check
-> exit 0 (ok for HEAD)

node --test services/orion-hub/static/js/thought-process.test.js
-> 14 passed
```

## Evals run

```text
No LLM evals touched; deterministic unit, contract, lineage, drift, and JS tests cover all restored seams.
```

## Docker/build/smoke checks

```text
docker build -f services/orion-signal-gateway/Dockerfile -t orion-signal-gateway-restore-check .
-> exit 0 (image built cleanly; temporary tag removed afterward)

docker compose config (services/orion-signal-gateway/docker-compose.yml and services/orion-hub/docker-compose.yml)
-> PASS
```

## Review findings fixed

- Finding: Code review subagent checked PR #5393 OTEL tracing, post-PR #5466 main commits, CI/compose/env/metric gates, and revert completeness.
  - Fix: None needed.
  - Evidence: No material findings; 44 of 45 files match pre-PR #5466 byte-for-byte, and `config/metrics/metric_definitions.lock.json` is freshly re-locked and passes `--gate`.

## Restart required

After merge and `git pull` on the primary checkout (or targeted deploy with Juniper's yes):

```bash
scripts/safe_docker_build.sh orion-signal-gateway up -d --build --no-deps orion-signal-gateway
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-memory-consolidation up -d --build
```

## Risks / concerns

- Severity: Low
- Concern: `tests/test_metric_lineage.py` has 2 pre-existing failures on `main` (`test_every_registry_resolves_nonempty` expecting `>= 240` vs 208 organ_signal nodes, and `test_prediction_error_blast_radius_includes_endogenous_curiosity`).
- Mitigation: Unrelated to this revert; `scripts/check_metric_lineage.py --gate` and `scripts/check_definition_drift.py --gate` both pass.

- Severity: Low
- Concern: Restoring `orion-signal-gateway` restores the 30-second in-memory signal window and Hub tab, not long-term SQL/graph signal history.
- Mitigation: Documented in `What this does not do`; lasting persistence would be a separate design if wanted.

## PR link

Pending Juniper's go-ahead to open a draft PR for branch `fix/restore-signal-gateway`.
