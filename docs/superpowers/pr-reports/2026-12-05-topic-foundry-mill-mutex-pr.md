## Summary

A second **topic-foundry** train request no longer starts while another foundry train still needs the embedder. Scope is foundry-versus-foundry, not a wall around the whole `:8320` vector host. Hub's census stays a courtesy check.

- `POST /runs/train` still returns the existing run when the same spec hash is already in flight or recently complete.
- After that, it takes a Postgres transaction lock, looks for a foundry run that still needs the embedder, and inserts only when none is there.
- A queued run holds the mill. A running run holds it when its stage is empty or `training`. A running enrich pass does not.
- If the mill is held, the route answers HTTP 409 with `reason=vector_host_busy` plus the holding run's id, status, and stage. It does not insert and it does not start training.
- `force` still skips only the "recently completed" window. It does not skip the mill.
- Other `:8320` callers (durable-runs embeds, recall backfill, dream calibration, evals) are unchanged.

Fixes #4424.

## Outcome moved

Two topic-foundry train requests can no longer both embed at once. The second foundry train gets a 409 while the first is queued or still training. An enrich-only run no longer blocks the next train. This is not a claim that the shared host is protected from every embed client.

## Current architecture

`POST /runs/train` looked up the model and the dataset, hashed the spec, and returned an existing run on a spec-hash hit. On a miss it inserted a queued run and started training in the same process. Nothing checked whether a different spec was already embedding on the one shared vector host. Hub PR #4420 only stops the AI Town tick from posting when its census already sees a busy mill.

## Architecture touched

- `orion-topic-foundry` train route and the run repository.
- No bus channel, schema registry, or env key.
- Hub is unchanged.

## Files changed

- `services/orion-topic-foundry/app/storage/repository.py`: shared insert helper; mill-holder query; `create_run_if_mill_free` takes the transaction lock, checks, then inserts.
- `services/orion-topic-foundry/app/routers/runs.py`: after a spec-hash hit, the train route uses the mill-aware insert and returns 409 when the mill is busy.
- `services/orion-topic-foundry/tests/test_mill_mutex.py`: query shape, 409 cases, enrich pass, and a second call that sees the first insert.
- `services/orion-topic-foundry/tests/test_repeat_work_dedup.py`: the train stub now pretends the mill is free, so the older dedup tests still create a run.
- `docs/superpowers/specs/2026-12-05-topic-foundry-mill-mutex-design.md`: the approved design.
- `docs/superpowers/pr-reports/2026-12-05-topic-foundry-mill-mutex-pr.md`: this report.

## Schema / bus / API changes

- Added: none. No new table or column.
- Removed: none.
- Renamed: none.
- Behavior changed: `POST /runs/train` can now answer 409. The body is `{"reason":"vector_host_busy","holding_run_id":"...","status":"...","stage":...}`. `stage` is null when the holding run has no stage.
- Compatibility notes: a same-spec request still gets the old 200 and the existing run id. Hub's train client turns any non-2xx into `TopicFoundryClientError`. AI Town already avoids the POST when its census says the mill is busy. Chat and Self Atlas can still POST and will see that error until the holding run leaves the mill.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed. No key changed.
- skipped keys requiring operator action: none.

## Tests run

```text
cd services/orion-topic-foundry
PYTHONPATH="<worktree>:<worktree>/services/orion-topic-foundry:<repo>/.orion path for joblib" \
  ../Orion-Sapienform/.venv/bin/pytest tests/test_mill_mutex.py tests/test_repeat_work_dedup.py -q

35 passed, 11 warnings in 5.96s
```

The host venv has no `joblib`. The run added the dev env's site-packages on `PYTHONPATH` so the train module could import. The 11 warnings are pre-existing pydantic and pytest-asyncio notices, not failures.

The unit 409 path uses a fake connection. Orion R3: two real psycopg2 connections raced `create_run_if_mill_free` against live athena `conjourney` (worktree code) — one insert, one refuse of that holder; rows deleted. Live HTTP 409 from the deployed container is still UNVERIFIED until Juniper redeploys (issue #4481).

## Evals run

```text
No eval run. The mill decision is deterministic. The gate tests cover it.
The service's older replay eval (evals/replay_repeat_work.py) measures
repeat training, not this lock.
```

## Docker/build/smoke checks

```text
No image build. No container restart. This worktree must not deploy.
```

## Review findings fixed

- Finding: the holder-query test only checked that words like `queued` and `training` appeared, so a broken AND/OR could still pass.
  - Fix: the test now asserts the full normalized SQL.
  - Evidence: `test_mill_holder_query_shape` passed with the exact string.

Reviewed in this session. No second reviewer was spawned.

## Restart required

After merge, from the clean primary checkout on `main` (not this worktree):

```bash
scripts/safe_docker_build.sh orion-topic-foundry up -d --build topic-foundry
```

## Risks / concerns

- Severity: low
- Concern: Hub's train client used to flatten the new 409 into a failed trigger. PR #4452 (merged) preserves `vector_host_busy`, arms catch-up with `+= 1` (not a pin at 1), and writes the AI Town Redis ledger. This PR keeps that Hub half after merging main.
- Mitigation: already on main via #4452; this branch no longer reintroduces `aitown_catchup_attempt = 1` (issue #4493).

- Severity: low
- Concern: the lock-plus-insert race is proven only with a fake connection, one call after another. The SQL is `pg_advisory_xact_lock` on the same connection as the read and the insert, and `pg_conn` commits that transaction before the function returns.
- Mitigation: live two-session / HTTP 409 check after deploy — issue #4481. Until then, live HTTP 409 is UNVERIFIED.

- Severity: low
- Concern: scope is foundry-versus-foundry. Other `:8320` traffic can still load the host.
- Mitigation: wording in this report and the design doc; not a host-wide fence.

- Issues opened: issue #4479 (stranded reaper), issue #4480 (drift), issue #4481 (verify-live HTTP 409 + Orion read grant), issue #4483 (catch-up vs long hold), issue #4493 (catch-up pin; fixed by merging #4452).
- Issues closed: this PR says `Fixes #4424`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4455
