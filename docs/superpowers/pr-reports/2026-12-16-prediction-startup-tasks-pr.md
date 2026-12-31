## Why this exists

orion-prediction, the service that makes Orion's forecasts, has been down since the deploy of PR #5254 (2026-12-16, 17:16 UTC). It crashes every time it starts, so there are no new forecasts, bets or heat estimates.

## The broader arc

Epic issue #5159 gives Orion a lasting presence and a mind that thinks across the whole mesh. PR #5254 was its Stage C, and this repairs a fault that stage brought in.

## What came before

- PR #5254 (merged, deployed) added the sentinels to orion-prediction. One of its lines is the fault fixed here.

## Related tickets

- Build Stage C, the sentinels and explorers that look around in shadow: issue #5157. It stays open until the live proofs are posted.

## What this changes

orion-prediction can start again. If the sentinels cannot start, only they stay off, as was intended.

## What this does not do

- It gives no database permissions. Until those are in place the sentinels stay off.
- It does not touch orion-explorer, which did not start because its database login did not exist.
- It is not verified on the running system. That needs the merge and a restart.

## Summary

One changed line in the startup code, and a test that runs the real startup.

## What went wrong

PR #5254 added `_tasks += [...]` inside the startup function `lifespan` (`services/orion-prediction/app/main.py`). Assigning to a name inside a Python function makes that name local to the whole function. An earlier line in the same function then used `_tasks` before it had a value, and startup stopped with `UnboundLocalError`.

The missing database permission for the sentinels' tables showed up in the same log. It was not the cause: it is caught, and turns off the sentinels only.

No test ran the real startup, so 69 passing tests and a green CI did not show it.

## What changed

- `_tasks.extend([...])` instead of `_tasks += [...]`.
- A new test runs the real `lifespan` with a fake database and bus, once with the sentinels' tables readable and once with permission denied. The service must start both times.

## Checks

- With the old line put back, both cases of the new test fail. With the fix, `tests/test_scout_schedule.py` passes (18 passed).
- The full orion-prediction test suite was not run locally: 25 of its files fail to import in the local environment. CI runs it.
- UNVERIFIED: the live service starting. That needs the merge and a restart.

## To deploy

Restart orion-prediction only. It is already down, so nothing more stops. There is no migration and no new setting. The sentinels also need `scripts/sql/2026-12-16_grant_orion_prediction_scouts.sql`; without it the service runs and they stay off.

Part of issue #5157.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
