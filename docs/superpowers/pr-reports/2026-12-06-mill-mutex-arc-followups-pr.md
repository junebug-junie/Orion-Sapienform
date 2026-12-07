## Summary

- Age-bound the vector-host mill holder query (4 h): stranded rows stop blocking `POST /runs/train` without a live-process reaper that could kill an embedding train (issue #4479).
- Drift checks take an ephemeral mill hold and release it in `finally`; busy mill maps to HTTP 409 (issue #4480).
- AI Town catch-up budget widened to 18 attempts (last short wait 4.25 h) so a long mill hold does not drop the day (issue #4483).
- Refused trains write durable `topic_foundry_events` kind `mill.busy` (issue #4517).
- Hub ships `redis_durable_keys.yaml` for the no-TTL AI Town ledger keys (issue #4467) and the bus-core cutover runbook documents how those keys behave on standby restore (issue #4468).
- Issue #4426 (old verify-live for PR #4420) is superseded by the shipped mill mutex + this follow-up bundle; close with a comment on merge.

## Outcome moved

Mill mutex arc follow-ups closed in one PR: no permanent mill pin from aged residue, drift no longer races trains on the embedder, catch-up survives a full mill-age window, refuse is inspectable in Postgres, and Hub ledger durability is inventoried for cutover.

## Current architecture

PR #4455 already serializes foundry trains with an advisory lock + holder row and Hub records AI Town decisions in Redis. Remaining gaps: aged holders could pin forever until restart; drift embedded without the mill; catch-up maxed at ~2 h; refuse left only logs/Hub ledger; no checked-in inventory of Hub no-TTL keys.

## Architecture touched

- `services/orion-topic-foundry` — mill holder SQL age filter, drift hold, mill.busy event, settings/compose/env
- `services/orion-hub` — catch-up attempts, durable-keys inventory + test
- `services/orion-bus` — cutover runbook Hub no-TTL section

## Files changed

- `services/orion-topic-foundry/app/storage/repository.py`: age-bound `_MILL_HOLDER_SQL`; `delete_run` for ephemeral holds
- `services/orion-topic-foundry/app/services/drift.py`: mill hold + release; null enrichment coerce
- `services/orion-topic-foundry/app/routers/drift.py`: map `MillBusyError` → 409 `vector_host_busy`
- `services/orion-topic-foundry/app/routers/runs.py`: `create_event(kind="mill.busy")` on refuse
- `services/orion-topic-foundry/app/settings.py` / `.env_example` / `docker-compose.yml`: `TOPIC_FOUNDRY_MILL_HOLDER_MAX_AGE_SEC`
- `services/orion-topic-foundry/app/main.py`: comment that live reaper is deliberately absent
- `services/orion-topic-foundry/app/services/run_recovery.py`: startup-only recovery (no aged live reaper)
- `services/orion-topic-foundry/tests/test_mill_mutex.py` / `test_run_recovery.py`: age filter, mill.busy, drift hold release
- `services/orion-hub/scripts/topic_foundry_scheduler_policy.py`: `AITOWN_CATCHUP_MAX_ATTEMPTS = 18`; Hub mill age matches foundry (`MILL_HOLDER_MAX_AGE_SEC`)
- `services/orion-hub/redis_durable_keys.yaml` + inventory test
- `services/orion-bus/docs/2026-07-16-bus-core-standby-cutover-runbook.md`: Hub no-TTL keys
- `docs/superpowers/pr-reports/2026-12-06-mill-mutex-arc-followups-pr.md`: this report

## Schema / bus / API changes

- Added: none (reuses `topic_foundry_events` with kind `mill.busy`)
- Removed: none
- Renamed: none
- Behavior changed: mill holder ignores rows older than max age; drift 409 when mill busy; train refuse persists an event
- Compatibility notes: clients already handling `vector_host_busy` need no change; drift callers may newly see 409

## Env/config changes

- Added keys: `TOPIC_FOUNDRY_MILL_HOLDER_MAX_AGE_SEC` (default 14400)
- Removed keys: none (briefly considered `TOPIC_FOUNDRY_MILL_REAPER_INTERVAL_SEC`; not shipped — live reaper unsafe)
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes (primary checkout)
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-topic-foundry && pytest tests/test_mill_mutex.py tests/test_run_recovery.py -q
→ 49 passed

cd services/orion-hub && pytest tests/test_redis_durable_keys_inventory.py tests/test_topic_foundry_scheduler_policy.py -q
→ 32 passed
```

## Evals run

```text
No new eval harness for this seam; gate tests cover mill refuse, drift hold release, catch-up budget, and Redis inventory.
```

## Docker/build/smoke checks

```text
Compose env wiring updated for TOPIC_FOUNDRY_MILL_HOLDER_MAX_AGE_SEC.
Live deploy / HTTP smoke UNVERIFIED until after merge + athena rebuild of orion-topic-foundry + orion-hub.
```

## Review findings fixed

- Finding: periodic reaper calling `recover_stranded_runs` could mark a still-embedding train failed/complete
  - Fix: removed live reaper; #4479 is the holder age bound only; startup recovery unchanged
  - Evidence: `main.py` has no `_mill_reaper_loop`; `test_main_does_not_start_a_live_mill_reaper`
- Finding: drift mill hold release untested
  - Fix: `test_drift_mill_hold_is_released_on_success_and_error` asserts `delete_run` on skip and on exception
  - Evidence: 49 passed including that test
- Finding: `enrichment: null` in completed-run JSON broke hold `RunSpecSnapshot`
  - Fix: coerce null enrichment before snapshot build
  - Evidence: same drift hold test uses `enrichment: None`

## Restart required

```bash
# From clean primary main after merge:
scripts/safe_docker_build.sh orion-topic-foundry up -d --build --force-recreate
scripts/safe_docker_build.sh orion-hub up -d --build --force-recreate
```

## Risks / concerns

- Severity: low
- Concern: a live train longer than 4 h frees the mill for a second train while the first worker may still embed (age bound intentional; embed peak observed 1.73 h, full-span max 3.65 h). Dual-embed after the mutex is UNVERIFIED from full-span overlap (enrichment + pre-mutex history); a worker heartbeat is the real control.
- Mitigation: raise `TOPIC_FOUNDRY_MILL_HOLDER_MAX_AGE_SEC` if embed spans grow; do not add an unguarded reaper
- Issues opened / cited: #4349 (orion_readonly grant), #4535 (multi-model drift mill budget)
- Issues closed by this PR: #4479 #4480 #4483 #4517 #4467 #4468; #4426 closed as superseded (comment)

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4527
