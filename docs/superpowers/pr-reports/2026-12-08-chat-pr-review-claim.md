# PR report: Chat-driven PR review claim (Phase 1)

## Summary

- Hub chat can ask Orion to review a named PR (`review PR #N`).
- Soft 3-slot budget: `reading` + `held` count; when full, cancel (defer) the newest other held review so the ask fits.
- Over-allot is allowed when nothing held remains to cancel (fast-track).
- Claimed PR is force-started in a one-thread round-up (no 15-minute bucket wait).
- Unified Orion/Agent mode intercepts the phrase before FCC; cortex-orch workflow + bus path also wired.

## Outcome moved

Juniper can fast-track a critical PR review from Hub chat without waiting for the next round-up bucket, while keeping older queued reviews and only displacing the newest held claim when the soft allotment is full.

## Current architecture

PR reviews already ran through session threads and `SessionRoundupLoop`. Chat could not manage that queue. Unified Orion mode skipped workflow aliases.

## Architecture touched

- Pure claim math in `orion/session_threads/core.py`
- Hub `SessionRoundupLoop.claim_pr_review` + force-start + `deferred` status
- HTTP `POST /api/session-threads/claim-review`
- Workflow `pr_review_claim`, schema/channel, cortex-orch executor, Hub bus listener
- Unified chat early intercept (`pr_review_claim_chat.py`)

## Files changed

- `orion/session_threads/core.py`: claim plan, deferred status, slot math
- `services/orion-hub/scripts/session_roundup_loop.py`: claim + force-start + tick force due
- `services/orion-hub/scripts/session_thread_routes.py`: claim-review API
- `services/orion-hub/scripts/pr_review_claim_chat.py`: unified intercept helper
- `services/orion-hub/scripts/session_review_claim_request.py`: bus consumer
- `services/orion-hub/scripts/websocket_handler.py` / `api_routes.py`: early intercept
- `orion/cognition/workflows/registry.py` + cortex-orch `workflow_runtime.py`
- `orion/schemas/pr_review_claim_request.py` + registry + channels.yaml
- Tests + design spec

## Schema / bus / API changes

- Added: `PrReviewClaimRequestV1`, channel `orion:session_threads:review_claim:request`
- Added: `POST /api/session-threads/claim-review`
- Added: thread status `deferred`
- Removed: none
- Compatibility: deferred threads are skipped by held-status round-up selection; no migration required (status is free text)

## Env/config changes

- Added keys: none
- `.env_example` updated: no
- local `.env` synced: N/A

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-hub/tests/test_pr_review_claim_loop.py \
  services/orion-hub/tests/test_session_threads_core.py -k "review_claim or deferred or match_pr" \
  tests/test_pr_review_claim_workflow.py \
  tests/test_chat_workflow_registry.py -q
# 16 passed, 4 skipped (pg half without DSN), 130 deselected
```

## Evals run

```text
No eval harness for this seam.
```

## Docker/build/smoke checks

```text
Not run (unit/lifecycle coverage only). Live smoke after Hub deploy:
1. Fill claim slots (1 reading + 2 held, or 3 held).
2. Orion-mode chat: review PR #<N>
3. Confirm receipt, deferred newest held, claimed PR reading/forced.
4. GET /api/debug/session-threads → last_claim
```

## Review findings fixed

- Finding: full `_tick` on claim would start every due held thread (violating “older untouched”).
  - Fix: `_force_start_thread` submits one round for the claimed thread only.
  - Evidence: `test_claim_cancels_newest_held_and_forces_target`
- Finding: “review #4192” did not resolve (needed the word `pr`).
  - Fix: `_pr_review_claim_review_pr_intent` accepts `review` + `#N`.
  - Evidence: `test_match_pr_review_claim_requires_number`
- Finding: claim held the round-up lock across GitHub intake.
  - Fix: plan/defer under lock; GitHub ensure outside lock; force under lock again.
  - Evidence: `claim_pr_review` structure in `session_roundup_loop.py`

## Restart required

```bash
# From clean primary main after merge:
scripts/safe_docker_build.sh orion-hub up
# cortex-orch also needs rebuild for the workflow executor:
scripts/safe_docker_build.sh orion-cortex-orch up
```

## Risks

- Over-allot can run a fourth concurrent round-up (one agent GPU seat).
- Intake-from-GitHub on a missing thread needs Hub’s GitHub reader/token.
- Issues opened: none
- Issues closed: none

## Follow-ups

- Phase 2: prioritize / reorder deferred without cancel-newest
- Optional Hub listener integration test mirroring self-inquiry request tests

## Completion status

`DONE`
