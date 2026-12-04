## Summary

- AI Town train is skipped while Orion’s train summary is `queued` or `running` (including same-day dedup hits on an already-running Orion run).
- Startup ticks are *not* blanket-skipped: with a 86400s interval and frequent Hub restarts, startup is often the only tick that fires. Same-day Orion dedup to `complete` still lets AI Town train (and usually dedup itself).
- Enrich + ingest for AI Town still run every tick; only the train trigger is gated.
- `SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_RUN_AT_STARTUP` stays **true** on purpose: flipping it off would recreate the 2026-08-28 “Hub must stay up 24h” trap. Docs/comments say so.
- Policy lives in `topic_foundry_scheduler_policy.py` with unit + wiring tests.

## Outcome moved

Restart / new-UTC-day Hub ticks no longer double vector-host CPU by training Orion and AI Town in parallel (live 2026-12-04: ~800% CPU / ~11 W above rest on vector-host while both trains ran).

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

- Finding: blanket `deferred_off_startup_tick` starved AI Town under real Hub restart cadence (86400s interval; startup often the only tick)
  - Fix: gate only on active Orion train / missing summary; allow AI Town when Orion is already complete on startup
  - Evidence: `test_aitown_train_is_allowed_on_startup_when_orion_already_complete`; wiring pin asserts no `is_startup_tick=` on the gate call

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
- Issues opened: none
- Issues closed: none

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4420
