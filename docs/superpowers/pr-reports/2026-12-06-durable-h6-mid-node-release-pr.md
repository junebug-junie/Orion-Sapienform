## Summary

- Mid-node `background_max_hold` (H6) recall now cancels the in-flight turn and releases the hold inside clawback, instead of keeping the seat until `recall_grace_exceeded`.
- Same path as before-start non-urgent recalls: `HoldRecalled` → fresh acquire.
- Regression test pins cancel + `released=["recalled"]` + harness stop reason `durable_hold_recalled_max_hold`.
- Unblocks live proof for issue #4491 under an announced short system-cap window.

## Outcome moved

Durable-run sittings recalled by system H6 release inside `hold_clawback_grace_sec` on the same grant generation (path a of issue #4491), instead of aborting after ~600 s and silently swapping seat/model on re-grant.

## Current architecture

`AdmissionRuntime.execute` heartbeats while a node runs. Urgent preempt polls faster but keeps the call until the pool aborts. Other recalls (including H6) kept the normal heartbeat and left the seat held through the full clawback — live 2026-12-06 round-up lease `02a325f18c…` aborted at grace.

## Architecture touched

- Service: `orion-durable-runs` admission runtime mid-node hold loop
- Reason string: pool `BACKGROUND_MAX_HOLD` (`background_max_hold`) — same for system and background H6
- No schema/bus/env changes

## Files changed

- `services/orion-durable-runs/app/admission_runtime.py`: mid-node H6 → cancel + `_end_hold(..., "recalled")` + `HoldRecalled`
- `services/orion-durable-runs/app/admitted_graph.py`: comment that HoldRecalled may be mid-node
- `services/orion-durable-runs/tests/test_urgent_preemption.py`: regression test
- `scripts/smoke_system_h6_hold.py`: PROCEDURE step for #4491 durable proof
- `docs/superpowers/pr-reports/2026-12-06-durable-h6-mid-node-release-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: mid-node H6 recall releases promptly (client-side)
- Compatibility notes: owner_waiting / draining mid-node still finish the turn (unchanged)

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: `--check` ok (0 keys this branch)
- skipped keys requiring operator action: none

## Tests run

```text
.venv/bin/python -m pytest services/orion-durable-runs/tests/test_urgent_preemption.py -q
46 passed
```

## Evals run

```text
No durable-runs eval harness for this mid-node recall path; gate is the unit test above plus issue #4491 live gpu_pool_events proof after deploy.
```

## Docker/build/smoke checks

```text
Not built here. Restart durable-runs after merge to pick up admission_runtime.
Live short-cap window remains operator-announced (issue #4491); do not open until this is deployed and system durable sittings are clear.
```

## Review findings fixed

- Finding: none yet (first draft)
  - Fix:
  - Evidence:

## Restart required

```bash
# From clean primary main after merge (not a worktree):
scripts/safe_docker_build.sh orion-durable-runs up
# Exact compose restart: print for Juniper if wrapper refuses — do not sudo from agents.
```

## Risks / concerns

- Severity: medium
- Concern: cancelling a mid-round-up turn on H6 means that sitting retries (fresh acquire); under an armed short-cap the pool recovery carve-out (PR #4454) must admit it.
- Mitigation: announce window; the proof sitting itself must be live mid-node when the cap bites; restore 9000 / armed=false.
- Live proof: lease `56f758a52d9a4bed8f644e143905df22` (2026-12-06 09:58Z) released inside clawback under a **hot-patched** durable-runs container (core mid-node fix from `fef7eefda7`, not byte-identical to tip `fd2025dac6`). That container has since been recreated without the patch. Issue #4491 reopened as verify-live until a **deployed image** from this PR repeats recalled→released inside clawback.
- Issues: reopens #4491 (verify-live post-deploy); this PR does not `Fixes #4491` until that image proof lands.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4509
