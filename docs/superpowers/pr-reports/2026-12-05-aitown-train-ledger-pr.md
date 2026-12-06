## Summary

- Hub now stores the last AI Town topic-foundry train decision in Redis, so a container recreate does not erase the answer.
- Every skip and every successful trigger call writes `orion:hub:topic_foundry:aitown:last_train_decision` (no expiry; the next write replaces it).
- A trigger that returns `triggered` true and a non-empty `run_id` also writes `orion:hub:topic_foundry:aitown:last_train_ok`.
- The payload is the same fields the scheduler already logs: time, triggered, run id, status, reason, Orion run id and status, the busy census, and the catch-up flags.
- A missing bus or a Redis error logs a warning and the scheduler keeps going.
- Read the keys with redis-cli. There is no new HTTP route.

## Outcome moved

An operator can answer "what was the last AI Town train, and what was the last skip" after Hub has been recreated. Before this, that answer lived only in container logs.

## Current architecture

One Hub loop ticks Orion train, enrich, and ingest, then AI Town train, enrich, and ingest. AI Town train is gated by a live topic-foundry census. Skips and triggers were log lines only (`substrate_topic_foundry_aitown_scheduler_trigger_tick`). Those lines die when the Hub container is recreated.

## Architecture touched

- Service: `orion-hub` scheduler loop
- New writer: `services/orion-hub/scripts/topic_foundry_aitown_ledger.py`
- Redis keys on the Hub bus client (`OrionBusAsync.redis`). Not a bus channel, not a schema, not Postgres.

## Files changed

- `services/orion-hub/scripts/topic_foundry_aitown_ledger.py`: writer and key names
- `services/orion-hub/scripts/main.py`: call the writer on AI Town skip and on a trigger call that returns
- `services/orion-hub/tests/test_topic_foundry_aitown_ledger.py`: fake Redis plus a source pin on both branches
- `docs/superpowers/specs/2026-12-05-aitown-train-ledger-design.md`: approved design for issue #4425
- `docs/superpowers/pr-reports/2026-12-05-aitown-train-ledger-pr.md`: this report

## Schema / bus / API changes

- Added: none (two Redis strings, not registered bus events)
- Removed: none
- Renamed: none
- Behavior changed: the scheduler writes the two keys described above. Trigger, enrich, and ingest behavior is unchanged.
- Compatibility notes: Hub's bus client is async. The writer calls `set(key, json)`. When that returns a coroutine, the scheduler awaits it. A sync client finishes inside the call. Do not send the async client through `asyncio.to_thread`.

Keys:

```text
orion:hub:topic_foundry:aitown:last_train_decision
orion:hub:topic_foundry:aitown:last_train_ok
```

```bash
redis-cli GET orion:hub:topic_foundry:aitown:last_train_decision
redis-cli GET orion:hub:topic_foundry:aitown:last_train_ok
```

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py`: not run; no env key changed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-hub/tests/test_topic_foundry_aitown_ledger.py \
  services/orion-hub/tests/test_topic_foundry_scheduler_policy.py \
  -q --tb=line -p no:cacheprovider

......................................                                   [100%]
38 passed in 0.21s
```

## Evals run

```text
No eval for this seam. The write is deterministic (same fields in, same JSON out).
Hub's eval harness covers other surfaces (reading, outreach, retro). A quality eval would not catch a missed SET.
```

## Docker/build/smoke checks

```text
Not rebuilt. The live Hub process does not have this code until Juniper redeploys from main.
UNVERIFIED live: the keys are not in Redis yet.
```

## Review findings fixed

- Finding (Orion R1): missing await pin; silent success; dead catchup on ok; mixed reason vocab; no write on trigger error; ok semantics
  - Fix: await pin; ledger_wrote log; catchup snapshot; reason_kind; trigger_error write; ok_means; scheduler_boot_ts
  - Evidence: ledger + wiring tests (38 passed)


- Finding: `OrionBusAsync.redis` is async (`aioredis`). `asyncio.to_thread` around `set` would create a coroutine off the loop and the key would never be stored.
  - Fix: sync `set` finishes in the call. When `set` returns an awaitable, the helper returns a finisher and the scheduler awaits it on the Hub loop.
  - Evidence: `test_async_set_writes_both_keys_when_awaited`, `test_async_set_raising_does_not_raise`
- Finding: a ledger exception inside the trigger `try` would be logged as a trigger error.
  - Fix: the success-path write sits in the `else` of that `try`, with its own warning.
  - Evidence: `services/orion-hub/scripts/main.py` AI Town train branch
- Finding: self-review only. This session is already a subagent, so a second review subagent was not spawned.
  - Fix: none beyond the two items above
  - Evidence: tests listed above

## Restart required

```bash
# From the clean primary main checkout, synced with origin/main, after merge:
scripts/safe_docker_build.sh orion-hub up
```

## Risks / concerns

- Severity: low until Hub is redeployed
- Concern: the running Hub still only has logs until redeploy. After R2: raise/error paths write `last_train_decision` (`trigger_error`); mill-busy 409 is preserved as `reason=vector_host_busy` / `reason_kind=gate` with `holding_run_id`. Decision key is written before ok; a failed ok key leaves a partial write log, not a silent drop of decision.
- Mitigation: skip, trigger, and trigger_error paths write; Redis failure cannot kill the loop; keys documented in the ledger module (issue #4467 for a broader inventory/read path).
- Catch-up bound: 900s × 8 ≈ 2 h then 86400s — intentional. Live foundry complete-run spans (started→completed) go to ~3.6 h max, so a long mill hold can exhaust catch-up (issue filed).
- Issues opened: issue #4466, issue #4467, issue #4468, issue #4483 (catch-up vs long mill hold); Orion R3 also filed a bug so PR #4455 does not reintroduce the catch-up pin
- Issues closed: issue #4425 when this merges (`Fixes #4425`)
- Orion R3: mill-busy path no longer zeros then assigns `aitown_catchup_attempt = 1`; it increments like the census path so `AITOWN_CATCHUP_MAX_ATTEMPTS` can fire. issue #4466 verify steps now include startup-tick reachability and `scheduler_boot_ts` read-back.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4452
