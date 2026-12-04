## Summary

- AI Town train is gated by a **live topic-foundry census** (queued+running runs) at decision time, not Hub’s minutes-old Orion trigger snapshot.
- Enriching-only runs (`running`/`enriching`) do not block; only `queued` or `running`+training/missing stage hold the mill.
- After a busy skip, Hub schedules a **15-minute catch-up wait** so AI Town can still train the same UTC day without depending on Hub recreates.
- Fail closed on missing census, missing/unknown Orion status, and retryable Orion trigger failures.
- `SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_RUN_AT_STARTUP` stays **true** on purpose.
- Policy + client helpers tested; Orion round-1 review answers drove these edits.

## Outcome moved

Restart / new-UTC-day Hub ticks no longer double vector-host CPU by training Orion and AI Town in parallel. Watt note: Juniper’s ~11.1 W vector-host above-rest reading + `docker stats` ~800% CPU on `orion-athena-vector-host` during the parallel trains — **not** from Orion’s body-economy table; athena chassis was ~+82 W above rest the same window.

## Current architecture

One Hub asyncio loop ticks Orion train → Orion enrich → Orion ingest → AI Town train → AI Town enrich → AI Town ingest. Startup tick fires ~30s after boot; interval is 86400s. Topic-foundry dedups same-day trains by `spec_hash`, but both graphs still used to start in the same tick when the day window rolled.

## Architecture touched

- Service: `orion-hub` scheduler loop
- Policy seam: `scripts/topic_foundry_scheduler_policy.py`
- Config comments only (no key value change)

## Files changed

- `services/orion-hub/scripts/topic_foundry_scheduler_policy.py`: add `should_trigger_aitown_train`
- `services/orion-hub/scripts/main.py`: gate AI Town train through that policy
- `services/orion-hub/tests/test_topic_foundry_scheduler_policy.py`: policy + wiring pins
- `services/orion-hub/app/settings.py` / `.env_example`: document why `RUN_AT_STARTUP` stays on

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: AI Town `POST /runs/train` is skipped while Orion train is `queued`/`running`
- Compatibility notes: enrich/ingest unchanged; operators see `triggered=False reason=orion_train_active|orion_train_summary_missing` in Hub logs when gated

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: comments only
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --check`: ok for this HEAD
- skipped keys requiring operator action: none

## Tests run

```text
pytest services/orion-hub/tests/test_topic_foundry_scheduler_policy.py -q
17 passed
```

## Evals run

```text
No eval harness for this scheduler policy seam.
```

## Docker/build/smoke checks

```text
Not built in this patch. Live proof after Hub redeploy: when Orion’s startup
train is queued/running, Hub log should show
substrate_topic_foundry_aitown_scheduler_trigger_tick triggered=False reason=orion_train_active;
when Orion dedups to complete, AI Town’s trigger may still fire that tick.
```

## Review findings fixed

- Finding: blanket `deferred_off_startup_tick` starved AI Town under real Hub restart cadence
  - Fix: removed; no startup blanket skip
  - Evidence: policy no longer mentions `deferred_off_startup_tick`
- Finding (Orion R1): gate used a stale Orion snapshot; would skip the only AI Town train of a new-day sitting; restart-count mitigation unmeasured; fail-open statuses; enriching over-deferred; duplicate tests; Hub-side mutex is the wrong long-term shape
  - Fix: live `list_active_runs` census; stage-aware `run_holds_vector_host`; fail closed; 15 min catch-up wait; retryable Orion skip; richer skip logs; honest watt provenance in report; follow-ups for durable ledger + topic-foundry train mutex
  - Evidence: `test_topic_foundry_scheduler_policy.py` (27) + `test_list_active_runs_merges_queued_and_running`; reply on thread `721eb3f4db2e`

## Restart required

```bash
# From clean primary main checkout synced with origin/main after merge:
scripts/safe_docker_build.sh orion-hub up
# Exact compose/rebuild line is whatever the current Hub deploy path prints;
# do not deploy from this worktree.
```

## Risks / concerns

- Severity: low
- Concern: On a new UTC day, if Orion queues a fresh train, AI Town skips that tick and waits for a later tick (often the next Hub restart once Orion is `complete`, or the 86400s interval). No in-tick deferred AI Town retry yet.
- Mitigation: enrich/ingest still refresh completed AI Town runs; frequent Hub restarts usually re-enter with Orion already complete; operator can still trigger AI Town train manually via topic-foundry if needed.
- Issues opened: issue #4424 (topic-foundry train mutex), issue #4425 (durable AI Town skip ledger)
- Issues closed: none

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4420
