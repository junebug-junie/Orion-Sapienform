## Why this exists

The organ-signal gateway is still the thing core starts, and the collector, Tempo, and Grafana only come up inside that special case. The chat trace is already visible. The translator, the Organ Signals tab, and the launcher branch can go.

## The broader arc

PR #5032 decided to keep the collector, Tempo, and Grafana, and to retire the organ-signal gateway after one real chat is visible. The build spec is `docs/superpowers/specs/2026-12-18-retire-signals-keep-observability.md`. It follows the May 2026 Hub observability design, `docs/superpowers/specs/2026-05-03-hub-otel-traces-metrics-observability-design.md`. Searched `docs/superpowers/specs/` for the signal gateway, Tempo, and that May design. No epic issue turned up.

## What came before

PR #5032 recorded the proposal and named the wrong hops for a live Orion-mode chat. PR #5393 put two spans on the path that chat actually takes, Hub `chat.turn` and the harness governor `fcc.motor`, and a real turn showed up in Tempo. This patch is the retirement that proof was waiting on. It does not redo those spans.

## Related tickets

No earlier ticket turned up for this retirement. Searched open and closed issues for the signal gateway, the Organ Signals tab, and retiring that launcher. The hits were other signal systems. Three leftovers were filed from the review. Issue #5474 asks to stop the leftover gateway and bundled Redis containers without deleting the Tempo volume. Issue #5475 asks to set `HUB_OTEL_GRAFANA_BASE_URL` so a trace can open. Issue #5485 asks, after that stop, whether `orion:signals` stays in the catalog.

## What this changes

After the next deploy, core starts the collector, Tempo, and Grafana as roster id `orion-otel-stack` and does not start the gateway or its bundled Redis. The Organ Signals tab is gone. A `#signals` bookmark opens the Hub tab. `GET /api/signals/correlation/{id}` still returns a cognition-trace chain. Memory consolidation still writes the spark-meta appraisal and no longer publishes a turn-change organ signal. None of that is on the running system yet.

## What this does not do

It does not stop the live gateway container or the bundled Redis. Those stay until compose is run with `--remove-orphans`, or they are stopped by name. It does not delete the Tempo volume `orion-signal-gateway_tempo-data`. It does not set `HUB_OTEL_GRAFANA_BASE_URL`. It does not add spans, stop the tier-1 organs, or stop the bus. It does not rename the `orion-signal-gateway` directory. It does not deploy.

## Summary

- The compose file drops `orion-signal-gateway` and `orion-redis`. Collector, Tempo, and Grafana stay, with no profile and no restart policy that brings the gateway back.
- Roster id `orion-otel-stack` lists `otel-tempo`, `otel-collector`, and `otel-grafana`. `up.sh` and `down.sh` start and stop that list. The gateway special case is gone.
- Hub drops the Organ Signals tab, the graph script, `SignalsInspectCache`, and `GET /api/signals/layers`, `/api/signals/active`, and `/api/signals/trace/{trace_id}`.
- The correlation route uses the cognition-trace cache only. A missing or disabled cache is 503. A miss is 404.
- `OrionSignalV1` no longer has the three `otel_*` fields. The gateway package cannot stamp them. `signal_bus_worker.py` is deleted.
- `orion:signals` and `orion:signals:*` consumers are `*`. The producer line stays `orion-signal-gateway` so an old publisher is still a known channel. The `orion:signals:memory_consolidation` channel is deleted with the publish.

## Outcome moved

Core's job for this stack is the trace pipe, not the organ-signal translator. The Organ Signals tab and the turn-change organ-signal publish are gone from the tree. The live containers are unchanged until a pull Juniper approves.

## Current architecture

`orion-signals` is a launcher. Core started the bus and `orion-signal-gateway`. That compose file also started a private Redis, the collector, Tempo, and Grafana, but only inside a branch of `up.sh` that matched the gateway id. Hub's `SignalsInspectCache` listened to `orion:signals:*` and served the Organ Signals tab. Memory consolidation could publish `signal.memory_consolidation.turn_change` onto `orion:signals:memory_consolidation`. PR #5393 already has Hub and the governor exporting `chat.turn` and `fcc.motor` to the collector.

## Architecture touched

- Launcher roster, `up.sh`, `down.sh`, `smoke.sh`, and the signal-gateway compose file.
- Hub settings, startup, the signals routes, the Hub page, and `app.js`.
- `OrionSignalV1`, the signal bridge provenance, and the unused bus worker.
- The channel catalog entries for `orion:signals` and `orion:signals:*`.
- Memory consolidation's turn handler. The spark-meta patch stays.
- No new column, channel, or span.

## Files changed

- `services/orion-signal-gateway/docker-compose.yml`: delete the gateway and bundled Redis. Keep the three trace services and both volumes.
- `services/orion-signals/roster.v1.yaml`, `scripts/up.sh`, `scripts/down.sh`, `scripts/smoke.sh`, `.env_example`, `README.md`, `tests/test_roster.py`: one roster id starts and stops the three trace services. Smoke checks Tempo, Grafana, and the collector.
- `services/orion-hub/scripts/main.py`, `scripts/api_routes.py`, `app/settings.py`, `.env_example`, `templates/index.html`, `static/js/app.js`: drop the cache, the tab, and the three signal routes. Keep the correlation fallback.
- Deleted: `services/orion-hub/scripts/signals_inspect_cache.py`, `static/js/organ-signals-graph-ui.js`, `tests/test_signals_inspect_api.py`, `orion/substrate/signal_bus_worker.py`.
- `orion/signals/models.py`, `orion/substrate/signal_bridge.py`, `orion/signals/registry.py`: drop the otel fields, the provenance copy, and the memory-consolidation signals channel on the organ.
- `services/orion-signal-gateway/app/processor.py` and its tests: a local span still starts in tests, and the published payload has no otel ids.
- `services/orion-memory-consolidation/app/worker.py`, `app/settings.py`, `.env_example`, `README.md`: the turn-change organ-signal publish is gone. Appraisal stays.
- `orion/bus/channels.yaml`: consumers of the two signal channels are `*`. The memory-consolidation signal channel block is gone.
- `.github/workflows/orion-signal-gateway-tests.yml`: the Hub inspect job is gone. Adapter and processor tests stay.
- Hub and bridge tests assert the retired routes and the cognition-trace fallback.

## Schema / bus / API changes

- Added: nothing.
- Removed: `otel_trace_id`, `otel_span_id`, and `otel_parent_span_id` on `OrionSignalV1`. `GET /api/signals/layers`, `/api/signals/active`, and `/api/signals/trace/{trace_id}`. Channel `orion:signals:memory_consolidation`. The memory-consolidation publish of `signal.memory_consolidation.turn_change`.
- Renamed: nothing.
- Behavior changed: `GET /api/signals/correlation/{id}` reads the cognition-trace cache only and returns `source: cognition_trace_fallback`. It no longer 503s because the signal cache is missing. A `#signals` hash opens `#hub`.
- Compatibility notes: chat-turn ids stay on the envelope `trace` dict and on `cognition_traces.metadata.otel_trace_id`. The producer name `orion-signal-gateway` stays on the channel so an old process is still a known publisher. `build_turn_change_signal` stays for tests. The eval key `turn_change_signal_emitted` stays, and its comment says the publish is gone.

## Env/config changes

- Added keys: none.
- Removed keys: Hub `SIGNALS_INSPECT_ENABLED`, `SIGNALS_INSPECT_SUBSCRIBE_PATTERN`, `SIGNALS_INSPECT_WINDOW_SEC`, `SIGNALS_TRACE_CACHE_ENABLED`, `TRACE_CACHE_MAX_TRACES`, `TRACE_CACHE_TTL_SEC`, `TRACE_CACHE_MAX_SIGNALS_PER_TRACE`. Launcher `SIGNAL_GATEWAY_HTTP_PORT`, `SIGNALS_USE_BUNDLED_REDIS`. Memory consolidation `TURN_CHANGE_SUBSTRATE_THRESHOLD`, `CHANNEL_SIGNALS_PREFIX`. `TURN_CHANGE_CONFIDENCE_MARGIN` stays.
- Renamed keys: none.
- `.env_example` updated: `services/orion-hub/.env_example`, `services/orion-signals/.env_example`, `services/orion-memory-consolidation/.env_example`.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`, `--all-keys orion-signals`, and `--all-keys orion-memory-consolidation`, then `--check` exits 0. The ok line is recorded after this commit, against that HEAD.
- skipped keys requiring operator action: do not set live `HUB_OTEL_GRAFANA_BASE_URL`. Hub and memory-consolidation settings use `extra=ignore`, so a leftover live key does not crash startup.

## Tests run

```text
bash -n services/orion-signals/scripts/up.sh services/orion-signals/scripts/down.sh services/orion-signals/scripts/smoke.sh
bash_ok

PYTHONPATH=<worktree> pytest services/orion-signals/tests/test_roster.py
8 passed

PYTHONPATH=<worktree>:<worktree>/services/orion-memory-consolidation pytest services/orion-memory-consolidation/tests/test_classify_turn_change.py
27 passed

PYTHONPATH=<worktree>:<worktree>/services/orion-hub pytest services/orion-hub/tests/test_observability_api.py
8 passed

PYTHONPATH=<worktree>:<worktree>/services/orion-hub pytest \
  services/orion-hub/tests/test_organ_signals_graph_hub_tab.py \
  services/orion-hub/tests/test_organ_signals_correlation_mode.py \
  services/orion-hub/tests/test_chat_stance_debug_panel.py \
  services/orion-hub/tests/test_substrate_review_runtime_hub_debug.py \
  services/orion-hub/tests/test_hub_listeners_resubscribe.py \
  services/orion-hub/tests/test_correlation_id_propagation.py \
  tests/test_substrate_signal_bridge.py
66 passed, 1 skipped

PYTHONPATH=<worktree>:<worktree>/services/orion-signal-gateway pytest \
  services/orion-signal-gateway/app/tests \
  orion/signals/adapters/tests/test_biometrics_adapter.py
44 passed, 2 skipped
The 2 skips are async tests in test_intake_log_volume.py that have no asyncio mark. They were already skipped before this patch.

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_definition_drift.py --gate
definition drift gate: PASS
767 metric definitions (0 changed, 0 high severity)
```

## Evals run

```text
Not run. services/orion-memory-consolidation/evals/run_boundary_prompt_rescore_eval.py changed a comment only. The metric key turn_change_signal_emitted is unchanged.
```

## Docker/build/smoke checks

```text
No container was built, started, or stopped. bash -n on the three launcher scripts passed. Acceptance check 4 (down.sh, up.sh core, a new Hub span) waits on a later deploy.
```

## Review findings fixed

- Finding: `test_worker_emits_substrate_signal_above_threshold` still required `signal.memory_consolidation.turn_change` after the publish was removed. Two workflows run that file.
  - Fix: the test is now `test_worker_keeps_spark_meta_patch_without_organ_signal`. It requires the spark-meta patch, requires the organ-signal kind to be absent, and requires `append_turn`. The old failure test is `test_worker_does_not_append_when_spark_meta_publish_fails`: a failed spark-meta publish raises and does not append.
  - Evidence: 27 passed in `tests/test_classify_turn_change.py`.
- Finding: the correlation route's 503 and 404 branches had no test.
  - Fix: a missing id under the fake cache is 404. A missing cache and a disabled cache are 503, and the disabled cache is not read.
  - Evidence: 8 passed in `tests/test_observability_api.py`.
- Finding: the gateway directory README still described a running process, port 8879, bundled Redis, and parent otel ids the processor no longer copies. The channel comment said `*` keeps an old publisher known.
  - Fix: the README now says the container is gone and names the compose keys that remain. The channel comment says the producer line `orion-signal-gateway` is what keeps an old publisher on a known channel.
  - Evidence: the README and `orion/bus/channels.yaml`. The launcher README also has the `--remove-orphans` command and says not to pass `-v`.
- Finding: Orion's first review. The metric lock still listed the deleted `orion:signals:memory_consolidation` channel and the old consumers. The drift gate fails on that. The bridge docstring still said a process feeds the projection.
  - Fix: `scripts/check_definition_drift.py --update` records three high-severity lines: the memory-consolidation signal metric removed, and both `orion:signals` consumer lists narrowed to `*`. The bridge docstring no longer says the roster feeds it. The old analysis note no longer points at `signal_bus_worker.py` as a live rail.
  - Evidence: `python scripts/check_definition_drift.py --gate` passes, 767 definitions, 0 changed.
- Finding: `orion/signals/adapters/__init__.py` still called `ADAPTERS` the live registry.
  - Fix: the module says the roster does not start the process, `processor.py` still imports the list, and the package stays so the tests run.
  - Evidence: that docstring.

## Restart required

This pull request does not restart anything. After merge, a pull on the primary checkout plans a rebuild of `orion-hub`, `orion-memory-consolidation`, `orion-cortex-exec`, and `orion-substrate-runtime`, and `up -d --build` on `orion-signal-gateway`, because `orion/signals/models.py` and `orion/signals/registry.py` are imported through those images and the compose file changed. `channels.yaml` is not an automatic rebuild.

Hub's restart cuts a chat reply in flight. The caller is told at once. Send the message again. Memory consolidation, cortex-exec, and substrate-runtime restart for the image build and the container start. The signal-gateway compose up does not pass `--remove-orphans` or `-v`. The Tempo volume stays. The old gateway container `orion-signal-gateway-orion-signal-gateway-1` and bundled Redis `orion-signal-gateway-orion-redis-1` stay up until this, which needs a separate yes:

```bash
docker compose \
  --env-file services/orion-signal-gateway/.env \
  --env-file services/orion-signals/.env \
  -f services/orion-signal-gateway/docker-compose.yml \
  up -d --remove-orphans otel-tempo otel-collector otel-grafana
```

Do not pass `-v`. Do not `docker compose down` that file. Collector, Tempo, and Grafana have to stay. Do not set `HUB_OTEL_GRAFANA_BASE_URL` in the live Hub env without a yes.

```text
ORION_DEPLOY_ASK="Rebuild orion-hub, orion-memory-consolidation, orion-cortex-exec, and orion-substrate-runtime, and compose up orion-signal-gateway without --remove-orphans or -v. Hub restart cuts an in-flight chat. The gateway and bundled Redis containers stay until a separate yes. Tempo volume stays."
```

That variable is the ask for a later command. This patch does not run it.

## Risks / concerns

- Severity: medium. The live gateway and Redis containers keep running, with `restart: unless-stopped`, until someone removes the orphans or stops them by name. The old process can still publish organ signals. Mitigation: the README command above. Do not delete `orion-signal-gateway_tempo-data`.
- Severity: low. Before this patch the bundled Redis reported `DBSIZE 0` and no pubsub clients. That check is why the compose service can go. It was not re-run after the commit.
- Severity: low. Two patch-1 cognition rows have a Tempo span and an empty `metadata.otel_trace_id` (`15f45777` trace `78d181fa`, `6f7e110c` trace `d9a6fecd`). The session-roundup row matches (`99a0c40dc00c646e38880ad149f8c9b9`, correlation `79fe7da8-1995-534c-9e3a-ea58c2dd268c`). This retirement does not try to backfill them.
- Severity: low. The execution-steps Grafana link stays dark until `HUB_OTEL_GRAFANA_BASE_URL` is set. That live write is not in this patch.
- Severity: low. `orion-pageindex` failed a previous deploy and is out of scope.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5466
