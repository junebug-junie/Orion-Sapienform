## Why this exists

Juniper's chat messages were saved with the time Orion's reply finished, not the time she sent them. A slow reply moved her message minutes to two hours later, often into another hour. The forecast of when she is reachable learned those wrong hours.

## The broader arc

The reachable forecast, which outreach timing is meant to use later (`docs/superpowers/specs/2026-11-10-juniper-reachable-forecast-design.md`, `docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md`). Its 28-day read is due about 2026-12-30.

## What came before

PR #4539 added the clean number that leaves out hours Orion's own messages touched. Its first live check showed the attention alarm firing, and that led here.

## Related tickets

- Chat messages carry the reply's end time, so the forecast learns the wrong hours: issue #5797. Fixes #5797 only after a live slow turn shows the send time, so this PR does not close it by itself.
- The 28-day read of the clean number: issue #4124. It should be read with corrected times beside the stored ones.

## What this changes

A saved message now carries the time it reached Hub, also when it waited behind another turn. The reply keeps the time it ended. The forecast grades an hour 150 minutes after it ends instead of 10.

## What this does not do

It does not rewrite old messages or stored forecasts. Her row is still saved only when the reply ends, so an hour's forecast cannot see a message whose reply is still running. A message that never got a reply is still not saved. A durable chat turn that retries gets the start of that attempt, because its brief has no send time; nothing submits durable chat turns today.

## Summary

- `LaneMessage.received_at` is set when the message comes off the socket and goes through `run_unified_turn(user_sent_at=...)` to the user row only.
- A caller that passes none gets the start of the turn. The older HTTP lane passes its request time.
- `SETTLE_GRACE` 10 → 150 min. An hour is settled once, and the row now lands late but dated early. At 10 min those hours would be graded silent for good.
- `run_reachable_replay_eval.py --send-times` grades old and corrected times side by side.

## Outcome moved

Replay to 2026-12-23 07:00Z. 447 of 461 messages have a known send time (first cockpit step); 14 keep the stored time. 68 of the 447 move to another hour. None would be saved after the new settle time.

| 60 days, model vs base rate (gap per day, chance it is better) | all hours | cold hours |
|---|---|---|
| replay on stored times | -0.163, >0.999 | -0.039, 0.995 |
| replay on send times | -0.144, >0.999 | -0.028, 0.942 |
| 1,007 rows the service stored, as settled | -0.176, >0.999 | -0.053, 0.998 |
| the same rows on true outcomes (39 flip) | -0.153, >0.999 | -0.023, 0.759 |

The forecast still beats the base rate over all hours. For cold hours, the ones outreach timing needs, the stored grade was too good: 0.998 becomes 0.759.

The attention alarm (`silent_tracker`): 7 silent of 20 message hours on stored times, 0 of 21 on send times. The late stamps caused it, not the attention tracker.

## Tests run

```text
services/orion-hub: tests touching the turn, socket and history code: 1881 passed, 40 skipped
services/orion-prediction: tests/test_reachable.py: 50 passed
```

## Evals run

```text
run_reachable_replay_eval.py --days 60 --until 2026-12-23T07:00:00+00:00 --send-times FILE   (table above)
run_reachable_replay_eval.py --days 1  --until 2026-12-23T07:00:00+00:00 --send-times FILE   (silent_tracker)
```

## Env/config changes

None. No schema, channel or migration change: `ChatHistoryMessageV1.timestamp` already existed.

## Review findings fixed

PENDING: the code review had not come back when this was written.

## Restart required

orion-hub and orion-prediction, together or prediction first. Hub first would grade slow turns' hours as silent until prediction follows. Needs Juniper's yes. NOT DEPLOYED.

## Risks / concerns

- Medium: grades mix old and new stamps until the old rows age out (120 days of training, 14 days for the attention alarm).
- Low: PR #5763 edits `turn_orchestrator.py` and `chat_history.py` too, so whichever merges second may conflict.
