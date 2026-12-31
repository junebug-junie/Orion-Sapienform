# AI Town train / skip ledger (issue #4425)

Approved approach: **Redis last-decision keys** written by Hub on skip and on successful AI Town train trigger.

## Arsonist summary

Operator can answer “last AI Town train / last skip” without grepping a dead Hub container.

## Current architecture

Skips and triggers only log `substrate_topic_foundry_aitown_scheduler_trigger_tick`. Logs die on recreate.

## Proposed schema / API changes

- Keys (no TTL — last value wins):
  - `orion:hub:topic_foundry:aitown:last_train_decision` — every skip or trigger attempt
  - `orion:hub:topic_foundry:aitown:last_train_ok` — only when `triggered=True` with a run_id
- JSON: `ts`, `triggered`, `run_id`, `status`, `reason`, `orion_run_id`, `orion_status`, `active_runs` (census snapshot), `catchup_pending`, `catchup_attempt`
- Write via existing Hub Redis (bus URL client already used elsewhere). Failures log-warn; never crash the scheduler.
- Optional thin `GET` on Hub for the two keys (operator convenience). Prefer reuse of an existing debug/status style route if one fits; otherwise skip HTTP and document `redis-cli GET`.

## Files likely to touch

- `services/orion-hub/scripts/topic_foundry_aitown_ledger.py` (new thin writer)
- `services/orion-hub/scripts/main.py` (call writer on skip + success)
- `services/orion-hub/tests/test_topic_foundry_aitown_ledger.py`
- PR report

## Non-goals

- Bus event + reducer cathedral
- Postgres history table
- Replacing Hub census or topic-foundry mill mutex (#4424)

## Acceptance checks

- Skip path writes `last_train_decision` with reason + census
- Success path writes both keys
- Redis write failure does not raise out of the scheduler tick
- Unit tests with fake Redis

## Recommended next patch

Implement writer + wire main.py; draft PR `Fixes #4425`.
