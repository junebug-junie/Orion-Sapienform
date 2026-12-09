## Why this exists

After PR #4553 deployed, `dream.day` ran twice and both runs failed with a TypeError: the live persist wiring rejected `supersede_plan` / `supersede_links`. That left `memory_supersede_run` with 0 `source=dream_day` rows, so issue #4152 stayed unverified.

## The broader arc

Episode-memory supersede: every scheduled writer must leave a `memory_supersede_run` audit row (or an exemption). Spec search under `docs/superpowers/specs/` for supersede/dream-day landed mainly on the memory-episode redesign arc; this patch is the live wiring follow-up to that writer contract.

## What came before

PR #4553 wired `dream.day` supersede check + store kwargs, but the admission lambda still took only `(fields, result, route)`, so live persist blew up when the graph passed the plan.

## Related tickets

Dream-day episode memories skip the supersede audit path until a completed run writes `source=dream_day` — issue #4152.

## What this changes

After merge and durable-runs redeploy, a completed `dream.day` can hand its supersede plan into `persist_dream_day` without TypeError, so the audit row can be written even while `MEMORY_SUPERSEDE_APPLY` stays off.

## What this does not do

Does not flip `MEMORY_SUPERSEDE_APPLY`. Does not prove a live successful `dream.day` yet (that needs redeploy + a night window). Does not change fold/refuse logging from issue #4146. Does not backfill or auto-rewrite past nights that already burned their poll retries (`dream-day-2026-12-05`, `dream-day-2026-12-07` / `-a2`): those nights' `episode_memory` rows were never written, and this PR does not restore them. Recovery is a separate operator hand trigger (`POST /dream-day/run?day=…`) after durable-runs is redeployed, or they stay lost.

## Summary

- Forward `**kw` from `_dream_day_deps` persist into `persist_dream_day`.
- Add a unit test that calls the real admission wiring with supersede kwargs (the TypeError live hit).
- Strengthen the writer-source static check for the lambda signature.

## Outcome moved

`dream.day` persist no longer fails on supersede kwargs; path unblocked for `source=dream_day` audit rows after redeploy.

## Current architecture

`dream_day_graph` builds `persist_kw` with `supersede_plan` / optional `supersede_links` and calls `deps.persist(..., **persist_kw)`. `persist_dream_day` already accepts those keyword-only args and passes them to `persist_dream_memories`. Admission wired a 3-arg lambda that dropped them.

## Architecture touched

- Service: `orion-durable-runs` (`AdmissionRuntime._dream_day_deps`)
- Tests: durable-runs dream.day + episode supersede writer contract

## Files changed

- `services/orion-durable-runs/app/admission_runtime.py`: forward persist kwargs
- `services/orion-durable-runs/tests/test_dream_day.py`: wiring regression test
- `orion/memory/episode/tests/test_episode_memory_supersede_writers.py`: static lambda check

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: live persist accepts supersede kwargs (no longer TypeError)
- Compatibility notes: additive kwargs only

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: n/a
- skipped keys requiring operator action: none
- `MEMORY_SUPERSEDE_APPLY` intentionally unchanged (`false`)

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-durable-runs/tests/test_dream_day.py::test_admission_persist_forwards_supersede_kwargs \
  services/orion-durable-runs/tests/test_dream_day.py::test_supersede_check_runs_on_the_hold_and_its_plan_reaches_persist \
  orion/memory/episode/tests/test_episode_memory_supersede_writers.py -q
→ 5 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-durable-runs/tests/test_dream_day.py -q
→ 39 passed
```

## Evals run

```text
No dedicated eval harness for this wiring seam; unit + static contract tests cover the live TypeError.
```

## Docker/build/smoke checks

```text
Not run in this worktree. Live proof requires redeploy of durable-runs from clean primary main after merge.
```

## Review findings fixed

- Finding: none from a separate review subagent (orchestrator forbade extra subagents); self-checked against live TypeError and PR #4553 call sites.
  - Fix: n/a
  - Evidence: focused tests above

## Restart required

Yes — after merge, Juniper must redeploy `orion-durable-runs` from the clean primary `main` checkout synced with `origin/main` (not a worktree). Then wait for a completed `dream.day` and confirm `memory_supersede_run` gains a `source=dream_day` row. Do not flip `MEMORY_SUPERSEDE_APPLY`.

## Risks / concerns

- Severity: low for this patch; medium for issue #4152 until live re-verify
- Concern: live `source=dream_day` rows remain 0 until redeploy + night window
- Mitigation: issue comment links live evidence; keep issue #4152 open until verified
- Lost nights named: `2026-12-05` and `2026-12-07` have zero `episode_memory` for their dream-day run_ids; poll already spent `MAX_RUNS_PER_DAY` on `2026-12-07`. Not restored by this PR.
- Issue #4152 close bar: a live `memory_supersede_run` row with `source=dream_day` is enough. With `MEMORY_SUPERSEDE_APPLY=false`, expect `apply` refused and `applied=[]` — that is the intended audit proof, not a soft apply.
- Tonight (~08:20Z Denver window): if this is still unmerged/unredeployed, that night fails the same TypeError (up to two poll attempts) and is another miss unless hand-retried after the fix is live.
- Note: issue #4146 still has 2 fold rejects with kinds-only attempt rows; refuse-time health/logs still UNVERIFIED after restart (out of scope)

## Live failure evidence (issue #4152)

Post-deploy (after PR #4553): 2 failed `dream.day` runs (`dream-day-2026-12-07`, `dream-day-2026-12-07-a2`) with `TypeError: ... unexpected keyword argument 'supersede…'`; `memory_supersede_run` `source=dream_day` still 0 all-time. `episode_memory` also empty for `dream-day-2026-12-07` and `dream-day-2026-12-05` (nights around them hold rows).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4808
