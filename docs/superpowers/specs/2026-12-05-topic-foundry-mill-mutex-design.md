# Topic-foundry mill mutex (issue #4424)

Approved approach: **refuse** a second topic-foundry `POST /runs/train` while another foundry train still holds the embed stages.

## Arsonist summary

Foundry-versus-foundry only: one topic-foundry train embeds at a time. This does **not** fence other `:8320` callers (durable-runs personality/memory embeds, recall backfill, dream calibration, evals). Topic-foundry is the choke point for trains; Hub census stays a courtesy gate.

## Current architecture

`train_run_endpoint` dedups by `spec_hash`, then `create_run` + `enqueue_training`. No cross-spec mill check. Hub PR #4420 defers AI Town only.

## Proposed schema / API changes

- New repo helper: `fetch_vector_host_mill_holder()` — any row with `status=queued` or `status=running` and stage missing/`training`.
- After `spec_hash` dedup, before `create_run`: if holder exists → HTTP **409** with `detail={reason,holding_run_id,status,stage}`.
- Enriching-only runs do not hold.
- Same-connection advisory lock around check+create to shrink the double-admit race.
- No new env keys. `force` does **not** bypass the mill (same as in-flight `spec_hash` dedup).

## Files likely to touch

- `services/orion-topic-foundry/app/storage/repository.py`
- `services/orion-topic-foundry/app/routers/runs.py`
- `services/orion-topic-foundry/tests/test_mill_mutex.py` (new)
- PR report under `docs/superpowers/pr-reports/`

## Non-goals

- Internal queueing of deferred trains
- Removing Hub census (#4420)
- Redis lock as the sole gate
- Changing enrich/ingest paths

## Acceptance checks

- Two concurrent train requests: second gets 409 with `reason=vector_host_busy` when first is queued/running+training
- Enriching holder does not 409
- `spec_hash` dedup still wins when same hash is in flight
- Focused pytest green

## Recommended next patch

Implement refuse path + tests; draft PR `Fixes #4424`.
