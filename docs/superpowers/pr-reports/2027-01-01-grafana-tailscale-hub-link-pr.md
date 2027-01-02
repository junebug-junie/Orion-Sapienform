## Why this exists

A chat turn in Hub can store a Tempo id, but the Grafana link is easy to lose. Athena has no screen, so a link to `127.0.0.1` opens on the wrong machine. After Hub's five-minute cache drops the turn, the panel also loses the id, and Grafana's old 15-minute window misses a trace that Tempo still holds.

## The broader arc

This belongs to the Hub observability path in `docs/superpowers/specs/2026-05-03-hub-otel-traces-metrics-observability-design.md`: Hub links out to Grafana, and Tempo holds the spans. The December proposal `docs/superpowers/specs/2026-12-09-turn-trace-observability-proposal.md` and the spec `docs/superpowers/specs/2026-12-18-retire-signals-keep-observability.md` made one chat turn the first real client of that pipe. Searched `docs/superpowers/specs/` for otel, Tempo, Grafana, and the signal gateway. No epic issue turned up.

## What came before

PR #5032 proposed one trace per chat turn, then retiring the signal gateway. PR #5393 put that trace on a unified chat and let the execution-steps panel open Grafana when the Grafana base URL is set. PR #5466 retired the gateway and kept the collector, Tempo, and Grafana. PR #5507 restored the gateway and the Organ Signals tab. This pull request leaves that stack in place and makes the Hub Grafana link usable from a headless host after the cache expires.

## Related tickets

Closed issue #5475 asked to set Hub's Grafana base URL so a chat trace can open. That live value was later set, and the ticket closed on a localhost URL. This pull request follows it: the browser link has to be the Tailscale address, and the panel still needs the stored Tempo id after the cache drops the turn. Open issue #5509 is about memory-consolidation organ-signal trace ids, which this pull request does not change. Searched open and closed issues for Grafana, Tailscale, Hub Grafana, and cognition trace.

## What this changes

After the view is live and Hub is recreated with this code, Execution Steps can show Open in Grafana for a finished turn whose cache entry is gone. The link uses Athena's Tailscale address. When Hub knows the turn time, Grafana's Explore window follows that turn. Hub reads the correlation id, the Tempo id, and the turn time through `orion_scope.cognition_trace_otel`.

Live Hub today already returns a Tailscale Grafana URL, still with a 15-minute window. Hub was started at 2:52 PM Mountain on 2027-01-01. Turns from 2:37 PM, 2:28 PM, and 2:26 PM Mountain returned HTTP 404 `cognition_trace_not_cached`. Tempo still holds the 2:37 PM turn (`9c3b763936629147de5e2a7d3ddab690`). The running Hub image has no stored-id lookup, and the view is not live. Opening a finished turn from the panel after this patch is UNVERIFIED.

## What this does not do

It does not apply the view. It does not recreate Hub. It does not grant Hub SELECT on `public.cognition_traces`. It does not restore the execution-step list after the cache expires; a stored lookup returns the Tempo id, an empty step list, and `from_stored_lookup: true`. It does not ask Tempo whether the spans are still there. Organ-signal links still use the shared builder, so they look back 14 days when Hub has no turn time. It does not mark this pull request ready: ready-to-pull will refuse until the view is live. Orion approved this change happening to them in review 1/3, with questions: https://github.com/junebug-junie/Orion-Sapienform/pull/6144#issuecomment-8293334832

## Summary

- Hub's `.env_example` and settings default set `HUB_OTEL_GRAFANA_BASE_URL` to `http://100.92.216.81:3001`.
- On a cognition-trace cache miss, Hub looks up the stored Tempo id and still attaches the Grafana URL.
- The lookup reads `orion_scope.cognition_trace_otel`, which exposes `correlation_id`, `otel_trace_id`, and `timestamp`.
- A stored lookup answers with `from_stored_lookup: true`. A failed lookup answers 503 `cognition_trace_otel_lookup_failed`.
- When Hub knows the turn time, Grafana Explore follows that time. Otherwise the shared builder still uses `now-14d`.
- The Hub role SQL grants SELECT on that view and stays equal to `render_role_sql`.

## Outcome moved

A finished chat can still open its Tempo trace from Hub after the five-minute cache drops it, on a Tailscale Grafana URL a laptop can reach. That live path is not shown yet.

## Current architecture

Hub caches a cognition trace for 300 seconds. `GET /api/cognition/trace/{correlation_id}` attaches `grafana_explore_trace_url` when the Grafana base URL and a real Tempo id are present. Execution Steps prints Open in Grafana for an http(s) URL. Hub's login cannot SELECT `public.cognition_traces`. Live Hub currently builds Tailscale links with `now-15m`, and a cache miss is 404.

## Architecture touched

Hub settings, cognition-trace API, Grafana Explore URL builder, Hub Postgres reads, the Hub role file, and one new `orion_scope` view.

## Files changed

- `services/orion-hub/.env_example`: Tailscale Grafana URL, with a note that Athena is headless.
- `services/orion-hub/app/settings.py`: same default, so a missing env key does not drop the link.
- `services/orion-hub/scripts/cognition_trace_otel.py`: parameterized lookup of the stored Tempo id and turn time. A failed lookup raises.
- `services/orion-hub/scripts/api_routes.py`: cache miss falls back to that stored id, flags `from_stored_lookup`, and answers 503 when the lookup fails.
- `services/orion-hub/scripts/grafana_tempo_link.py`: Explore follows the turn time when Hub has it, else `now-14d`.
- `scripts/sql/2026-12-31_orion_scope_cognition_trace_otel.sql`: narrow view of id, Tempo id, and turn time, plus Hub SELECT grant.
- `config/integration/postgres_table_writers.yaml`: Hub reads the view.
- `scripts/sql/2026-12-11_create_role_orion_hub.sql`: regenerated Hub grants.
- `orion/sky_trail/relations.py`: `cognition_trace_otel` in `SCOPED_VIEWS`.
- `services/orion-hub/tests/test_observability_api.py`, `test_grafana_tempo_link.py`, `static/js/thought-process.test.js`: Tailscale URL, cache-miss fallback, 14-day range, narrow view.
- `services/orion-hub/README.md`, `services/orion-signal-gateway/README.md`: Tailscale Grafana note.

## Schema / bus / API changes

- Added: view `orion_scope.cognition_trace_otel` (`correlation_id`, `otel_trace_id`, `timestamp`).
- Removed: none.
- Renamed: none.
- Behavior changed: cognition-trace cache miss can return the stored Tempo id and Grafana URL instead of 404. A failed stored lookup is 503, not 404.
- Compatibility notes: until the view is live, the fallback lookup fails closed. After this code is live, that failure is 503 `cognition_trace_otel_lookup_failed`.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: `HUB_OTEL_GRAFANA_BASE_URL` is now `http://100.92.216.81:3001`.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: live Hub `.env` already has that Tailscale value. `--check` exited 0 for HEAD after the main merge.
- skipped keys requiring operator action: Hub must be recreated before a new settings default or Python change is live. A yes to the env value is not a yes to that recreate.

## Tests run

```text
python3 scripts/sync_local_env_from_example.py --check
  exit 0; ok for HEAD after the main merge

python scripts/check_settings_defaults.py orion-hub --example-drift
  OK

python scripts/check_postgres_table_writers.py --require-base
  ok

python scripts/check_integration_seam.py --require-base
  OK

pytest tests/test_d1_swing4_role_sql.py tests/test_check_postgres_table_writers.py tests/test_check_integration_seam.py
  92 passed (before the second main merge)

pytest tests/test_d1_swing4_role_sql.py orion/sky_trail/tests/test_coverage_and_relations.py
  17 passed (after the second main merge)

pytest orion/sky_trail/tests
  133 passed

pytest tests/test_sql_grant_scan.py
  100 passed

cd services/orion-hub && pytest tests/test_observability_api.py tests/test_grafana_tempo_link.py tests/test_cognition_trace_api.py
  19 passed after Orion review 1/3 fixes

node --test services/orion-hub/static/js/thought-process.test.js
  15 passed

pytest services/orion-hub/tests/test_check_async_routes_not_blocking.py::test_the_real_repo_is_clean
  1 passed from the repo root

cd services/orion-hub && pytest tests
  8176 passed, 1094 skipped, 2 failed on the pre-merge tree
  The async-route gate failed only because pytest was started from the Hub folder; it passed from the repo root.
  test_pdf_fills_fields_and_saves_nothing failed because the host venv has no pypdfium2. The live Hub image has that module. This branch does not touch energy bills.
```

## Evals run

```text
Hub has evals. None cover the Grafana link or the cognition-trace cache miss.
```

## Docker/build/smoke checks

```text
Live, read-only, 2027-01-01 about 3:00 PM Mountain:
  docker inspect orion-athena-hub: HUB_OTEL_GRAFANA_BASE_URL=http://100.92.216.81:3001
  GET /api/observability/grafana-tempo-trace/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
    grafana_explore_trace_url starts with http://100.92.216.81:3001/explore? and still uses now-15m
  GET /api/cognition/trace/db7bb78d-75ff-5ab2-9400-c9534ec96547
    HTTP 404 cognition_trace_not_cached
  Tempo GET /api/traces/9c3b763936629147de5e2a7d3ddab690
    HTTP 200, two span batches
  to_regclass('orion_scope.cognition_trace_otel') is false
  running Hub has no scripts/cognition_trace_otel.py

No Hub recreate. No view apply.
```

## Review findings fixed

- Finding: the new view had no `security_barrier`.
  - Fix: `WITH (security_barrier = true)`.
  - Evidence: `test_cognition_trace_otel_view_sql_exposes_only_the_id`.
- Finding: Explore `now-15m` misses a finished turn Tempo still holds.
  - Fix: range `now-14d`. Live Grafana on 2027-01-01: `now-15m` missed a 24-minute-old id; `now-14d` found a 13-day-old id.
  - Evidence: `test_grafana_tempo_link.py` and the cache-miss API test.
- Finding: `cognition_trace_otel` was missing from `SCOPED_VIEWS`.
  - Fix: added it in `orion/sky_trail/relations.py`.
  - Evidence: sky-trail coverage tests, 133 passed.
- Finding: settings default stayed empty while `.env_example` named the Tailscale URL, so `check_settings_defaults.py orion-hub --example-drift` failed.
  - Fix: settings default is the Tailscale URL. The env-example test asserts that default.
  - Evidence: the new assertion failed on the empty default, then passed; the drift check exits 0.
- Finding: the view comment said ready-to-pull refuses the merge, and the Hub README did not name the Tailscale URL.
  - Fix: the comment now says ready-to-pull refuses marking the pull request ready, and to apply the view before re-running Hub role SQL. The Hub README names the Tailscale URL and the view.
  - Evidence: the view SQL test still passes.

- Finding: Orion review 1/3. The `336h` comment was not in live `tempo.yaml`, a hardcoded 14-day window ages out, a stored lookup looked like an empty turn, and a failed lookup looked like a missing id.
  - Fix: comment cites live `/status/config` `block_retention: 336h0m0s`. Explore follows the turn time when Hub has it. Stored lookup sets `from_stored_lookup`. Failed lookup is 503 `cognition_trace_otel_lookup_failed`.
  - Evidence: live Tempo kept a 2026-12-19 01:56 UTC id and dropped a 01:45 UTC id. The new tests failed before the fix and passed after.

This session's earlier code review found no Critical or Important code defect. The lookup-error 404 is now a 503. Unit tests still stub the pool. The real view `EXPLAIN` stays UNVERIFIED until the view is applied.

## Restart required

```bash
# Needs Juniper's yes. Apply the view before marking the pull request ready:
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-31_orion_scope_cognition_trace_otel.sql
```

Hub recreate also needs a separate yes, after merge. Hub Python is in the image, so the stored-id lookup and the 14-day window stay off until that recreate. Name the service, what stops, and for how long, then run from the primary checkout with `ORION_DEPLOY_ASK`.

## Risks / concerns

- Severity: high for ready, low for draft. The view is not live. Ready-to-pull will refuse `gh pr ready` until it is applied.
- Severity: medium. Live Hub still 404s a finished turn. The panel cannot open Grafana for those turns until the view is live and Hub is recreated with this code.
- Severity: low. A stored lookup still returns `steps: []`. The panel now says the steps left Hub's cache. Tempo may already have dropped the spans: live Tempo on 2027-01-02 02:54 UTC no longer held 2026-12-18 ids. Hub does not check Tempo before handing out the link.
- Issues opened: none. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6144
