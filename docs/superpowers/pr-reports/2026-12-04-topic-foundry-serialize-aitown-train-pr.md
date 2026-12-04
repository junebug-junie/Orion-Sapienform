## Summary

- Hub’s topic-foundry scheduler no longer queues an AI Town train on the Hub startup tick.
- AI Town train is also skipped while Orion’s train summary is `queued` or `running` (including same-day dedup hits on an already-running Orion run).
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
- Behavior changed: AI Town `POST /runs/train` is deferred off Hub startup and while Orion train is active
- Compatibility notes: enrich/ingest unchanged; operators still see `triggered=False reason=deferred_off_startup_tick|orion_train_active` in Hub logs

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
Not built in this patch. Live proof after Hub redeploy: Hub log should show
substrate_topic_foundry_aitown_scheduler_trigger_tick triggered=False reason=deferred_off_startup_tick
on the next Hub start, while Orion’s trigger tick still fires.
```

## Review findings fixed

- Finding: none yet (draft PR; Orion + human review pending)
  - Fix:
  - Evidence:

## Restart required

```bash
# From clean primary main checkout synced with origin/main after merge:
scripts/safe_docker_build.sh orion-hub up
# Exact compose/rebuild line is whatever the current Hub deploy path prints;
# do not deploy from this worktree.
```

## Risks / concerns

- Severity: low
- Concern: AI Town’s first train of a new UTC day may lag until the next interval tick after Orion’s train is no longer `queued`/`running` (or until a later Hub uptime window reaches the interval). Same-day Orion restarts still dedup.
- Mitigation: enrich/ingest still refresh completed AI Town runs; interval remains 86400s; operator can still trigger AI Town train manually via topic-foundry if needed.
- Issues opened: none
- Issues closed: none

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4420
