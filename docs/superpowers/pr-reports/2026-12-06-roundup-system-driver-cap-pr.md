## Summary

- Raised durable-runs `MAX_CONCURRENT_SYSTEM_DRIVERS` from 1 to 3 so parallel session round-ups can ask the GPU pool at once.
- Live jam (2026-12-06): Hub submitted multiple `priority=system` round-ups, but only one system driver ran; waiting rounds stayed at `run.accepted` with no pool lease while lent chat and loaded agent-gpu2 sat free.
- Updated the system-vs-background driver ordering test to assert the new cap (N driven, N+1 pending).
- Documented the Hub ↔ durable-runs coupling in both READMEs.

## Outcome moved

PR review latency: concurrent round-ups can reach the pool and spread across `agent` / `agent-gpu2` / lent `chat` instead of serializing behind one system driver before any lease ask.

## Current architecture

Hub submits up to `HUB_SESSION_ROUNDUP_MAX_CONCURRENT` (default 3) `session_roundup.orion_turn` runs at `priority=system`. Durable-runs `reconcile` drives urgent, then system, then background. System was capped at 1 driver (meant for distill / day letter). The GPU pool already places agent-class holds on agent → agent-gpu2 → agent-deep → chat (when lent).

## Architecture touched

- `services/orion-durable-runs` admission driver concurrency
- Docs only in `services/orion-hub`

## Files changed

- `services/orion-durable-runs/app/admission_runtime.py`: cap 1 → 3 + comment
- `services/orion-durable-runs/tests/test_urgent_preemption.py`: regression for parallel system drivers
- `services/orion-durable-runs/README.md`: document new cap
- `services/orion-hub/README.md`: note the durable-runs coupling
- `docs/superpowers/pr-reports/2026-12-06-roundup-system-driver-cap-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: up to 3 system-priority durable runs may drive (and thus ask the pool) at once
- Compatibility notes: no payload change; more concurrent system holds may land on agent-class seats

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: n/a
- skipped keys requiring operator action: none

## Tests run

```text
docker run --rm -v $WORKTREE:/repo -w /repo/services/orion-durable-runs \
  -e PYTHONPATH=/repo/services/orion-durable-runs:/repo \
  orion-durable-runs-durable-runs \
  bash -c 'pip install -q pytest pytest-asyncio; python -m pytest \
    tests/test_urgent_preemption.py::test_a_system_run_is_driven_ahead_of_background_even_when_every_background_slot_is_busy -q'
→ 1 passed
```

## Evals run

```text
No eval harness for this admission concurrency seam.
```

## Docker/build/smoke checks

```text
Constant-only change in durable-runs; image rebuild + restart required for live effect (see Restart).
Compose config not changed.
```

## Review findings fixed

- Finding: Hub allows `HUB_SESSION_ROUNDUP_MAX_CONCURRENT` up to 8; durable-runs cap is a hardcoded 3.
  - Fix: documented in READMEs / PR; left as 3 matching the live Hub default (no env key this patch).
  - Evidence: review subagent CLEAN with that caveat; Hub `.env` still at 3.

## Restart required

```bash
# From the clean primary main checkout synced with origin/main, after merge:
cd /mnt/scripts/Orion-Sapienform
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks

- Three system drivers can hold three agent-class seats at once (pool already designed for that; heat still sheds system).
- If Hub concurrency is raised above 3 without raising this cap, the jam returns (documented).
- Issues opened: none
- Issues closed: none

## Status

DONE
