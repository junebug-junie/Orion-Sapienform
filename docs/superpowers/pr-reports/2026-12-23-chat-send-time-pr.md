## Why this exists

Juniper's chat messages were saved with the time Orion's reply finished, not the time she sent them. A slow reply moved her message minutes to two hours later, often into another hour. The forecast of when she is reachable learned those wrong hours.

## The broader arc

The reachable forecast, which outreach timing is meant to use later (`docs/superpowers/specs/2026-11-10-juniper-reachable-forecast-design.md`, `docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md`). Its 28-day read is due about 2026-12-30.

## What came before

PR #4539 added the clean number that leaves out hours Orion's own messages touched. Its first live check showed the attention alarm firing, and that led here.

## Related tickets

- Chat messages carry the reply's end time, so the forecast learns the wrong hours: issue #5797. It stays open until a slow live turn shows the send time, so merging this does not close it.
- A durable chat turn that retries saves her message at the retry's start: issue #5805. It must be fixed before durable chat turns are switched on.
- The 28-day read of the clean number: issue #4124. It should be read with corrected times beside the stored ones.

## What this changes

A saved message now carries the time it reached Hub, also when it waited behind another turn. The reply keeps the time it ended. The forecast grades an hour 300 minutes after it ends instead of 10.

## What this does not do

It does not rewrite old messages or stored forecasts. Her row is still saved only when the reply ends, so an hour's forecast cannot see a message whose reply is still running. A message that never got a reply is still not saved. A durable chat turn that retries gets the start of that attempt, because its brief has no send time (issue #5805); nothing submits durable chat turns today. A reply that takes longer than 300 minutes, lane wait included, is still graded as a silent hour. Before this fix such a message counted, in the wrong hour; now it is missed. That is noticed (`late_rows`), not repaired: issue #5816.

## Summary

- `LaneMessage.received_at` is set when the message comes off the socket and goes through `run_unified_turn(user_sent_at=...)` to the user row only.
- Both HTTP lanes pass their request time. A caller that passes none gets the start of the turn; when the message is Juniper's, the log says `unified_turn_send_time_missing`.
- `SETTLE_GRACE` 10 → 300 min. An hour is settled once, and the row now lands late but dated early. At 10 min those hours would be graded silent for good. Hub lets one reply run 149 min, and a message can first wait behind another turn on its lane; 300 covers about two such replies.
- `run_reachable_replay_eval.py --send-times` grades old and corrected times side by side, on rows saved before or after this fix.

## Outcome moved

Replay to 2026-12-23 07:00Z. 448 of 461 messages have a known send time (first cockpit step); 13 keep the stored time. 68 of the 448 move to another hour. None would be saved after the new settle time.

| 60 days, model vs base rate (gap per day, chance it is better) | all hours | cold hours |
|---|---|---|
| replay on stored times | -0.163, >0.999 | -0.030, 0.985 |
| replay on send times | -0.144, >0.999 | -0.005, 0.562 |
| 1,007 rows the service stored, as settled | -0.176, >0.999 | -0.042, 0.993 |
| the same rows on true outcomes (39 flip) | -0.153, >0.999 | +0.001, 0.491 |

Every line uses the same cold hours: no message sent in the 3 h before, by the send times. The service picks them from its own stored times and shows -0.053, 0.998 today.

The forecast still beats the base rate over all hours. **For cold hours, the ones outreach timing needs, nothing shows that it does.** Averaged per day the gap is zero (standard error 0.049). Averaged per hour the model is still ahead (log loss 0.272 against 0.306), so this is "not shown", not "shown to be useless".

The attention alarm (`silent_tracker`): 7 silent of 20 message hours on stored times, 0 of 21 on send times. The late stamps caused it, not the attention tracker.

## Tests run

```text
On the final Hub code (8b444be50; later commits change only orion-prediction and docs):
  CI "Hub — full tests folder": passed
  services/orion-hub/tests/test_chat_send_time.py: 8 passed
  services/orion-hub, every test file that names a turn, the socket or the history rows: 1706 passed, 40 skipped
    an earlier run of the same set, beside another test run, had 4 failures in test_curiosity_gpu_lease.py;
    they did not come back in this run or when that file ran alone. Cause not found.
On the final orion-prediction code:
  services/orion-prediction/tests/test_reachable.py: 52 passed
```

Deleting the send time from the main socket lane, the older socket lane or the older HTTP lane makes that lane's test fail.

## Evals run

```text
run_reachable_replay_eval.py --days 60 --until 2026-12-23T07:00:00+00:00 --send-times FILE   (table above)
```

## Env/config changes

None. No schema, channel or migration change: `ChatHistoryMessageV1.timestamp` already existed.

## Review findings fixed

The code review skill was not available to the reviewing subagent, so it reviewed by hand and with mutations. No blockers.

- Finding: the main chat lane could drop the send time and every test stayed green.
  - Fix: the test also enters at `run_unified_turn`. The two older lanes got a test each.
  - Evidence: each of the three fails when its line is deleted.
- Finding: a 150 min wait was shorter than Hub allows (149 min for the reply alone, before any lane wait).
  - Fix: 300 min.
  - Evidence: `test_tick_issues_once_per_hour_only_early_and_settles_after_grace`.
- Finding: the replay picked cold hours separately for each arm, so the cold numbers compared different hours.
  - Fix: one set, by the send times, with the hour counts printed.
  - Evidence: the table above. This changed the answer: 0.759 became 0.491.
- Finding: the replay matched messages by save time, which would be wrong for rows saved after the deploy.
  - Fix: it matches by turn id and works on both.
  - Evidence: `test_send_time_replay_reads_a_row_saved_after_the_fix`.
- Finding: a retried durable chat turn takes the retry's start. Not live. Filed as issue #5805.

## Orion's second review

- Finding: `/api/chat` in Orion mode, used when the browser's socket is down, still took the turn's start.
  - Fix: it passes the request's time. A reply to a curiosity note goes the same way and is covered too.
  - Evidence: `test_the_http_unified_lane_passes_the_time_the_request_came_in`.
- Finding: a missing send time was silent.
  - Fix: a warning in the Hub log.
  - Evidence: `test_her_message_without_a_send_time_is_logged`.
- Finding: the send-times query did not say which row wins when a turn has several.
  - Fix: one entry per turn, at its first save, in a fixed order. Live over all history: 634 entries, 634 turns.
- Checked on `chat_message` itself, before the fix: 460 of 461 user rows in 60 days are stamped within 1 second of the reply that follows. That share should fall after the deploy.

Each of these code paths was broken on purpose (4 breaks): each one is caught.

## Orion's third review

- Finding: a row landing after the 300 minutes was lost with no sign of it, and settling again never sees it.
  - Fix: once an hour orion-prediction counts the settled hours of the last two days again, from `chat_message`, against the stored counts. A grown hour is logged (`reachable_late_rows`) and shown on `/health` under `reachable.last_pass.late_rows`. Grades are not rewritten.
  - Evidence: `test_a_row_that_lands_after_the_hour_was_graded_is_noticed`; four deliberate breaks, each caught.
- Finding: the test counts here were out of date. They are now from the final code.

## Restart required

orion-hub and orion-prediction, together or prediction first. Hub first would grade slow turns' hours as silent until prediction follows. Needs Juniper's yes. NOT DEPLOYED.

## Risks / concerns

- Medium: grades mix old and new stamps until the old rows age out (120 days of training, 14 days for the attention alarm).
- Low: `orion/substrate/causal_geometry_channels.py` reads the same time as "when she wrote". From the deploy on its readings line up with her sending, not with the reply's end, so a comparison across the deploy date mixes the two. No migration: the pairwise reading loads 21 days (7 plus a 14-day profile) and the whole-body reading 30, so they hold only send times 21 and 30 days after the deploy. Hourly whole-body rows already stored keep the old times.
- Low: PR #5763 edits `turn_orchestrator.py` and `chat_history.py` too, so whichever merges second may conflict.
