## Summary

- Fixes the durable-runs CI failure that #4265 left on main (the gpu2 judge acceptance cases).
- The acceptance test's stand-in for the pool client rebuilt each acquire without the new `route` field. So the pool capped the judge of a gpu2-held turn, the judge starved, and the turn ended without its verdict.
- The stand-in now builds every request with the real client's own builder, so `route`, `min_ctx_tokens`, `retryable` and any later field reach the test pool the same way (Orion round 1, Q1/Q2).
- The acceptance test now reads the route from what the pool received, and checks the pool kept the judge at system priority.
- Fixes #4357.

## Outcome moved

`services/orion-durable-runs/tests/test_durable_acceptance.py` passes again. The gpu2 cases now assert on the pool side: the judge's acquire arrived at the pool with `route=judge`, and its lease row stayed at `system` priority. With the route stripped in the fixture, both gpu2 cases fail (checked by hand).

## Current architecture

#4265 made the pool keep a held turn's judge call at system only when the gateway names a pool route of class judge. The real client (`orion/gpu_pool/client.py` `gpu_lease`) sends `route`. The test stand-in (`pool_fixture.py` `gateway_gpu_lease`) built its own `GpuLeaseRequestV1` and dropped it.

## Architecture touched

Test fixture, plus one refactor in `orion/gpu_pool/client.py`: `build_lease_request` is the one place an acquire/attach request is built. `gpu_lease` calls it. The wire payload is unchanged (parity test and the client tests pin it).

## Files changed

- `orion/gpu_pool/client.py`: `build_lease_request`; its docstring says why an attach under a hold drops `kind`, `retryable` and `route`.
- `orion/gpu_pool/tests/test_client_route_field.py`: an attach under a hold sends no route (Orion Q3).
- `services/orion-durable-runs/tests/pool_fixture.py`: builds through the client's builder; records `pool_request` in grants.
- `services/orion-durable-runs/tests/test_durable_acceptance.py`: pool-side route and priority assertions.
- `services/orion-durable-runs/tests/test_pool_fixture_parity.py`: new; fixture payload equals the real client's payload over the codec.
- `docs/superpowers/pr-reports/2026-12-02-gpu-priority-ceiling-pr.md`: one line on this CI finding.
- This report.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: none.
- Compatibility notes: none.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
services/orion-durable-runs tests/test_durable_acceptance.py (isolated throwaway Postgres)   4 passed
  without the fixture fix (CI on 603e75ea4, the #4265 merge head)                         2 failed (gpu2 cases)
services/orion-durable-runs tests (whole folder, same isolated Postgres)                   1374 passed, 3 skipped

Round 1 (Orion's review), after merging origin/main 8deda87c5:
services/orion-durable-runs tests (whole folder, throwaway postgres:16)                   1389 passed, 1 skipped
  mutation: fixture strips route                                                         2 failed (gpu2 cases)
orion/gpu_pool/tests                                                                     785 passed
services/orion-llm-gateway tests                                                         683 passed

Round 2 (Orion's review), after merging origin/main 0cdfea731:
services/orion-durable-runs tests/test_durable_acceptance.py (throwaway postgres:16)      6 passed
  mutation: TURN_CAP_EXEMPT_CLASSES emptied                                               4 failed (gpu2 + wrong-route)
  mutation: judge dropped from the fixture pool's routes                                  2 failed (gpu2 cases)
  mutation: pool trusts any route of a judge call (class check removed)                   2 failed (wrong-route cases)
services/orion-durable-runs tests (whole folder, throwaway postgres:16)                   1389 passed, 3 skipped
orion/gpu_pool/tests                                                                     785 passed
services/orion-llm-gateway tests                                                         683 passed
```

## Evals run

```text
None: test-fixture fix.
```

## Docker/build/smoke checks

```text
None: `gpu_lease`'s wire payload is unchanged (refactor only); no deploy needed.
```

## Review findings fixed

- Finding: CI on #4265's last commit failed the gpu2 acceptance cases.
  - Fix: the fixture passes `route`.
  - Evidence: the 4 acceptance cases pass locally with an isolated Postgres.

- Finding (Orion round 1, Q1): the acceptance test checked the gateway's kwargs, not what reached the pool.
  - Fix: the fixture records the request the pool received (`pool_request`); the gpu2 cases assert `route=judge` from the pool's own request list and `system` priority on the judge's lease row.
  - Evidence: stripping the route in the fixture fails both gpu2 cases.
- Finding (Orion round 1, Q1/Q2): the fixture was a hand copy of the client and also dropped `min_ctx_tokens` and `retryable`.
  - Fix: `build_lease_request` in the client, used by both; `test_pool_fixture_parity.py` compares wire payloads.
  - Evidence: 7 parity tests pass.
- Finding (Orion round 1, Q3): an attach under a hold drops the route without saying so.
  - Fix: kept on purpose (attach never reads the exemption); documented in `build_lease_request` and pinned by a client test.
  - Evidence: `test_an_attach_under_a_hold_drops_the_route_on_purpose`.
- Finding (code review, minor): the docstring said a child has no cap; the pool does cap it.
  - Fix: reworded: the child is recorded at the hold's priority, and attach never checks the exemption.
  - Evidence: `services/orion-gpu-pool/app/runtime.py` attach, `_log_cap(..., why="child")`.
- Finding (code review, minor): a future gpu_lease kwarg could be dropped by the fixture's filter without notice.
  - Fix: tests pin the dropped set to `{deadline_sec, heartbeat_sec}` and require every builder argument in a parity case.
  - Evidence: both pass.
- Finding (code review, nit): `pytest.raises(Exception)` too broad.
  - Fix: `LeaseUnavailable`.
  - Evidence: client tests pass.

- Finding (Orion round 2, Q1): no acceptance case covered a route that arrives but names the wrong class.
  - Fix: new placement `gpu2-wrong-route`: the judge names route `agent`. The pool records `cap_exempt_refused=agent`, keeps the judge at `background`, never grants it, and finalize falls back to its degraded reflection (no judge model call, repair text). The fixture pool loads `config/gpu_pool.yaml` itself; a test pins its digest and routes to the production file.
  - Evidence: 6 acceptance cases pass; dropping `judge` from the fixture pool's routes fails both gpu2 cases.
- Finding (Orion round 2, Q2): only the "route stripped" mutation had been run.
  - Fix: ran "exemption disabled" (`TURN_CAP_EXEMPT_CLASSES` emptied). The gpu2 case also asserts the pool's own mark (`cap_exempt_route=judge` on the admitted event).
  - Evidence: 4 cases fail under that mutation (gpu2 and wrong-route); a third mutation (pool trusts any route) fails the 2 wrong-route cases.
- Finding (Orion round 2, Q3): parity cases were per argument, not per production call.
  - Fix: the gateway cases are captured from the real `PoolLease.acquire` (plain acquire on route judge; attach under a hold). The gateway has no hold acquire; a run's hold goes through `acquire_hold` to the real pool with no stand-in. Two other `gpu_lease` shapes stay so every builder argument is pinned.
  - Evidence: `test_pool_fixture_parity.py` 5 passed.
- Finding (Orion round 2, Q4): the attach test read only the first payload.
  - Fix: asserts exactly one payload (`attach`) and that none carries `route`.
  - Evidence: client tests 7 passed.
- Finding (Orion round 2, Q5): the route is persisted only when the judge exemption fires or is refused.
  - Fix: not in this PR (pool runtime change plus deploy). Issue #4392 opened. Note added to issue #4294: its checks 2-2c read `gpu_pool_events` (about 30 days), only 2d reads logs.
  - Evidence: live, 9 of 9 judge admitted events since the 03:20Z deploy carry `cap_exempt_route=judge`, 0 refused.
- Finding (code review, minor): the config pin test compared only the digest, which cannot see an edit to the loaded routes.
  - Fix: also compares the routes table.
  - Evidence: parity tests pass.
- Finding (code review, minor): the call-site capture could reuse the previous call's kwargs if `PoolLease.acquire` failed early.
  - Fix: asserts each call added exactly one capture.
  - Evidence: parity tests pass.
- Finding (code review, nit): the gateway modules imported under `parity_gateway` stayed in `sys.modules`.
  - Fix: registered with monkeypatch so teardown removes them.
  - Evidence: none left after the session (checked with a session-finish hook).

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: main's durable-runs CI stays red until this merges.
- Mitigation: test-only change; merge it first.

- Issues: closes issue #4357 (durable-runs CI red on main). Opened issue #4392 (route persisted only for the judge exemption). Opened issue #4363 (session-threads CI red on main: the gh shim installer test assumes it never runs on main; not touched here).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4355

## Orion review round 3 (keep-up run, 2026-12-03)

- Merged origin/main (53674b7db). main had its own smaller fix for the same fixture (c39816ef5); kept this branch's version, which builds the request with the real client's builder. The parity tests pass (5 passed). The Postgres acceptance cases skip locally in this run and run in CI.
- Q1: re-dated the judge count. The earlier 9 was the window 03:20Z to 06:45Z. Live to 09:21Z: 19 judge admitted events, 18 marked `cap_exempt_route`, 0 refused. The unmarked one had no live hold for its turn, so the cap path never ran. Note added on issue #4294.
- Q2: pool and gateway each bake their own copy of `config/gpu_pool.yaml`; the gateway never reloads or logs a digest. Opened issue #4410.
- Q3: the `gpu2-wrong-route` case pins the pool's refusal only. The gateway derives route and class from one route spec (`services/orion-llm-gateway/tests/test_pool_lease_names_route.py`), so the live path to a wrong route is config skew (issue #4410).
- Q4/Q5: commented on issue #4392 (ship `detail.route` alone; needs Juniper's approval for a new PR) and on what a failed judge leaves in `harness_turn_trace`.
