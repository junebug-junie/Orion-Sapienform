## Summary

- Fixes the durable-runs CI failure that #4265 left on main (the gpu2 judge acceptance cases).
- The acceptance test's stand-in for the pool client rebuilt each acquire without the new `route` field. So the pool capped the judge of a gpu2-held turn, the judge starved, and the turn ended without its verdict.
- The stand-in now passes `route` on acquire, as the real client does. Test-only change.

## Outcome moved

`services/orion-durable-runs/tests/test_durable_acceptance.py` passes again. It is now the end-to-end proof that the real gateway's route reaches the pool and keeps the judge's exemption (#4265, Orion round 3, Q1).

## Current architecture

#4265 made the pool keep a held turn's judge call at system only when the gateway names a pool route of class judge. The real client (`orion/gpu_pool/client.py` `gpu_lease`) sends `route`. The test stand-in (`pool_fixture.py` `gateway_gpu_lease`) built its own `GpuLeaseRequestV1` and dropped it.

## Architecture touched

Test fixture only. No runtime code.

## Files changed

- `services/orion-durable-runs/tests/pool_fixture.py`: pass `route` on acquire.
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
```

## Evals run

```text
None: test-fixture fix.
```

## Docker/build/smoke checks

```text
None: no runtime change.
```

## Review findings fixed

- Finding: CI on #4265's last commit failed the gpu2 acceptance cases.
  - Fix: the fixture passes `route`.
  - Evidence: the 4 acceptance cases pass locally with an isolated Postgres.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: main's durable-runs CI stays red until this merges.
- Mitigation: test-only change; merge it first.

- Issues: none opened or closed.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4355
