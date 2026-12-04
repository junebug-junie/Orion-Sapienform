## Summary

- AI Town train is gated by a **live topic-foundry census** (`GET /runs?format=wrapped&status=queued|running`, reading `items`) at decision time.
- Enriching-only runs do not block; only `queued` or `running`+training/missing stage hold the mill.
- After a deferral, Hub schedules a **15-minute catch-up wait** (code constant `AITOWN_CATCHUP_DELAY_SEC`, not an env key), capped at 8 attempts, then falls back to the normal interval.
- Fail closed on missing/unrecognized census shape, missing/unknown Orion status, and retryable Orion trigger failures.
- `SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_RUN_AT_STARTUP` stays **true** on purpose.
- Durable skip ledger is **issue #4425 (after this PR)**; topic-foundry train mutex is **issue #4424 (after this PR)**.

## Outcome moved

Restart / new-UTC-day Hub ticks no longer double vector-host CPU by training Orion and AI Town in parallel. Watt note: Juniper’s ~11.1 W vector-host above-rest reading + `docker stats` ~800% CPU on `orion-athena-vector-host` during the parallel trains — **not** from Orion’s body-economy table; athena chassis was ~+82 W above rest the same window.

## Current architecture

One Hub asyncio loop ticks Orion train → Orion enrich → Orion ingest → AI Town train → AI Town enrich → AI Town ingest. Startup tick fires ~30s after boot; interval is 86400s. Topic-foundry dedups same-day trains by `spec_hash`.

## Architecture touched

- Service: `orion-hub` scheduler loop + `topic_foundry_client.py` census helpers
- Policy seam: `scripts/topic_foundry_scheduler_policy.py`
- Config comments only (no key value change)

## Files changed

- `services/orion-hub/scripts/topic_foundry_scheduler_policy.py`: gate + catch-up policy
- `services/orion-hub/scripts/topic_foundry_client.py`: `list_runs` / `list_active_runs` (wrapped `items`)
- `services/orion-hub/scripts/main.py`: census + catch-up wiring
- `services/orion-hub/tests/test_topic_foundry_scheduler_policy.py` / `test_topic_foundry_scheduler.py`
- `services/orion-hub/app/settings.py` / `.env_example`: comments only

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: AI Town `POST /runs/train` deferred while vector-host-busy census rows exist; catch-up wait after deferral
- Compatibility notes: enrich/ingest unchanged; Hub logs skip reason + census snapshot

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: comments only (`AITOWN_CATCHUP_DELAY_SEC` is a code constant, not an env key)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --check`: ok for this HEAD
- skipped keys requiring operator action: none

## Tests run

```text
pytest services/orion-hub/tests/test_topic_foundry_scheduler_policy.py \
       services/orion-hub/tests/test_topic_foundry_scheduler.py -q \
       -k 'list_active or list_runs or scheduler_policy or aitown or catchup or vector_host or run_holds or census or retryable or status_missing or enriching or malformed or wrong_key'
# (run at commit time; expect policy suite green including items-shape + unexpected_shape pins)
```

## Evals run

```text
No eval harness for this scheduler policy seam.
```

## Docker/build/smoke checks

```text
Live body confirmed 2026-12-04:
curl 'http://127.0.0.1:8615/runs?format=wrapped&status=queued&limit=5'
→ {"items":[],"limit":5,"offset":0,"total":0}
(same for status=running). Client now reads ``items``.
Not rebuilt/redeployed in this patch.
```

## Review findings fixed

- Finding: blanket `deferred_off_startup_tick` starved AI Town
  - Fix: removed
- Finding (Orion R1): stale snapshot / restart-count mitigation / fail-open / enriching over-defer / wrong long-term shape
  - Fix: live census intent + catch-up + fail closed + follow-ups #4424/#4425
- Finding (Orion R2): census read `runs` but wrapped API returns `items` → always-empty “idle”; catch-up too narrow / uncapped; report contradictions
  - Fix: read `items` (raise on unrecognized shape); arm catch-up for census/retryable/status skips; max 8 catch-ups; report/tests/comments corrected
  - Evidence: `test_list_runs_wrong_key_does_not_look_idle`, `test_list_runs_malformed_response_raises`, live curl body above
- Finding (Orion R3): empty idle page ≠ proof; dead `runs` fallback; `total` truncation; 5s timeout; durable proof vs #4425
  - Fix: items-only (unwrapped `runs` raises); page to `total` (raise on short page / overflow past 200/status); `ACTIVE_RUNS_TIMEOUT_SEC=15`; verify-live **issue #4426** for post-redeploy busy log (durable ledger stays on #4425 after)
  - Evidence: `test_list_runs_rejects_unwrapped_runs_key_when_wrapped_requested`, `test_list_runs_raises_on_short_page_when_total_says_more`; busy-mill path still **UNVERIFIED** until Juniper redeploys Hub

## Restart required

```bash
# From clean primary main checkout synced with origin/main after merge:
scripts/safe_docker_build.sh orion-hub up
```

## Risks / concerns

- Severity: low–medium until Hub redeploy (live Hub still has the empty-census bug until then)
- Concern: After 8 catch-ups (~2 h) against a pinned `running`/missing-stage run, AI Town falls back to the 86400s interval until run_recovery reaps or the next daily tick.
- Mitigation: stage-aware busy check; catch-up cap; issue #4424 for topic-foundry-side mutex; issue #4425 for durable skip ledger (ships **after** this PR).
- Issues opened: issue #4424, issue #4425, issue #4426 (verify-live busy census after Hub redeploy)
- Issues closed: none

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4420
