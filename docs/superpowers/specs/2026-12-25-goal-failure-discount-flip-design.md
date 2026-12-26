# Flip the goal failure discount out of shadow

**Date:** 2026-12-25
**Status:** APPROVED. Juniper took the defaults on 2026-12-25: flip now, prove the wire first, leave issue #4107 open until a live discount above 0 fires.
**Related:** [act consequence bets](2026-11-25-act-consequence-bets-design.md) Patch 2. Issue #4107. Issue #4172 and issue #4173 closed the same day: keep rule v1, keep the discount per target.
**Live numbers** were read on 2026-12-26 06:10Z. Run them again before quoting them.

## Arsonist summary

Orion's chat wants now get a verdict. Repeated failure is supposed to lower how hard attention chases the next chat want. That cut has been computed and ignored since PR #4106. The flip check is READY. Live history has never stored a discount above 0, because 3 fails in a row have never happened. This patch turns the ignore switch off. Day-one attention may still not move. The wire can be proved now. A real discount waits on those 3 fails.

## Current architecture

- `world:chat` episodes are graded by `services/orion-sql-writer/app/field_goal_verdict.py` from serving `say` acts (`config/goals/act_targets.yaml`).
- After 3 failed non-void verdicts in 14 days, `failure_discount_after` is stored on the episode (0.2 to 0.8). One `completed` clears it. It halves after 72 h with no verdict. Rules: `orion/attention/field_attention/goal_verdict.py`.
- `orion-attention-runtime` reads that state once a minute and stamps `failure_discount` on the announcement. It never changes `priority`.
- `orion/substrate/attention/goal_context.py` ignores the stamp while `GOAL_FAILURE_DISCOUNT_SHADOW` is True. Substrate-runtime is the live reader. Top-down attention is on.
- New verdicts record `discount_shadow` from the same constant. The trail says "shadow grade, my attention does not use it yet." Inner Sky paints a live fail amber only when that flag is false (and, since this patch, only when the row's stored discount is above 0).
- The constant lives in one place so a stale `.env` cannot mix shadow and live.

Live replay, 2026-12-26 06:10Z, `goal_episode_verdict_replay.py --days 30`:

```text
flip check: READY
live-written: completed 35, failed 14, share 0.71, graded 49, span 25.9 days
re-graded: completed 37, failed 14, share 0.73, graded 51, span 28.3 days
baseline: 53 settled, completed 37 vs 37.2 expected, z -0.07
would end discounted: 0
live shadow rows: 0
```

Stored `failure_discount_after` is 0 on every row. No live run of 3 fails in a row.

## Missing questions

None. Juniper chose flip now, keep rule v1, keep the discount per target, and keep issue #4107 open until a live discount above 0.

## Proposed schema / API changes

None. `FieldGoalProvenanceV1.failure_discount` already exists. The announcement `priority` stays the field's measurement. Only `GoalContext.priority` starts using `priority * (1 - failure_discount)`.

New verdicts after sql-writer rebuild stamp `discount_shadow: false`. Old verdicts stay as written. No backfill.

## Files likely to touch

- `orion/attention/field_attention/goal_verdict.py`: set `GOAL_FAILURE_DISCOUNT_SHADOW = False`, rewrite the shadow comment.
- `orion/substrate/attention/goal_context.py`: comment only.
- `services/orion-substrate-runtime/app/goal_context_listener.py`: log the held `GoalContext.priority` beside the announcement priority, so a live discount can be read.
- `services/orion-substrate-runtime/tests/test_goal_context_listener.py`: the held-priority log.
- `services/orion-attention-runtime/tests/test_goal_failure_discount.py`: pin False; default path applies the discount; monkeypatch True still ignores it.
- `services/orion-sql-writer/tests/test_field_goal_verdict_integration.py`: pin `discount_shadow` to the constant, now False.
- `orion/temporal_self/sources.py`: out of shadow, the trail line says which cut was set as of the verdict, or that none was.
- `orion/sky_trail/verdicts.py`: a failed want is amber only when it set a cut.
- `services/orion-attention-runtime/README.md`: say the discount is live.
- `docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md`: one dated note that shadow ended.
- This spec, and the pull request report.

## Non-goals

- Do not change the grader, the void cut, or `GOAL_VERDICT_RULE`.
- Do not reopen issue #4172 or issue #4173.
- Do not backfill old verdicts or old trail lines.
- Do not add the unbuilt env key `FIELD_GOAL_FAILURE_DISCOUNT_ENABLED`.
- Do not close issue #4107 in this pull request.
- Do not deploy. Merge, then the normal rebuild, needs Juniper's yes.

## Acceptance checks

Before merge:

1. The pin tests fail if the constant is True, and pass when it is False.
2. With the constant False, a goal with `failure_discount=0.5` stores `GoalContext.priority` 0.45 from announcement priority 0.9. With the constant monkeypatched True, the same goal stores 0.9.
3. A newly graded episode records `discount_shadow: false`.
4. The pull request quotes one live run of `goal_episode_verdict_replay.py` with `flip check: READY`.

After deploy, stage 1 (the wire):

5. A new `world:chat` verdict has `discount_shadow: false`. Its trail line has no shadow clause. A failed one with discount 0 says "no attention cut was set as of this verdict", and stays neutral on the Inner Sky.
6. While `failure_discount_after` is still 0, attention-runtime logs `field_goal_provenance_published ... failure_discount=None`. Substrate-runtime logs `goal_context held artifact_id=A announcement_priority=X held_artifact_id=A held_priority=X failure_discount=None discount_held_s=None`. Chat-want bias is unchanged. Read only lines where the two ids are equal: otherwise the held priority belongs to another goal.

After deploy, stage 2 (the first real discount), which may take a long time:

7. After 3 failed non-void verdicts in 14 days, a live announcement carries `failure_discount > 0` and the same `priority` as before.
8. Substrate-runtime logs `goal_context held ... announcement_priority=X held_artifact_id=A held_priority=Y failure_discount=D` with `Y = X * (1 - D)` (to 3 decimals) and the two ids equal. The producer log of announcement `priority`, and `goal_context updated ... priority=`, are not that proof. `top_down_bias_max` is a later inference, not the held priority itself.
9. Issue #4107 closes only after check 7 and 8, or if Juniper says the inert wire is enough.

## What the trail and the log each prove

- The trail line and the Inner Sky colour come from the verdict row: the flag and `failure_discount_after`. They say which cut was SET at the verdict.
- The `goal_context held` line comes from substrate-runtime. It says which cut is APPLIED. During a rollback the containers restart at different times, so only this line is proof of the applied cut.
- The trail line is written once, with the cut as it stood when the verdict was recorded. If an older want gets its verdict later, the episode row is worked out again, but the trail line is not. The latest `field_goal_episode` row then holds the newer stored cut. Live, no `world:chat` verdict has come out of order yet.
- The line says "as of this verdict" and "it fades", because the percentage is the stored cut. Attention holds the want with half of it once 72 h have passed since the want ended, a quarter after 144 h.
- `failure_discount_after` does not decay in the table. The 72 h halving is worked out when attention-runtime reads it. To watch the decay, read `failure_discount` on the announcement (`first_payload_json` of a new `field_goal_episode` row, or either log).

## Can the cut end the want itself?

Not directly. Attention-runtime picks the goal from field salience and the ids of the open loops. It does not read the bias or the winner, so a lower bias does not lower the number of announcements by that path. The 4 h limit in `goal_context.py` stays. The bias does change which loop wins, and the winner is read by other parts (Orion's attention schema, Prime's attention line). An effect that comes back through them is possible and not measured.

## Recommended next patch

This pull request: flip the constant, update the pins and the docs, quote the replay. After merge, ask to rebuild the services the pull names. Then run stage 1. Leave issue #4107 open for stage 2.

Rollback: set the constant back to True and rebuild the same services.

Proposal mode:

- Capability: a stored chat-goal discount can lower later chat-want attention bias.
- Data: existing `field_goal_episode` rows. No new table.
- Privacy: none.
- Trace: new verdicts with `discount_shadow: false`; later, the `goal_context held` line with lower `held_priority`.
- Danger: chat wants quieted by ordinary unanswered hours. Guards already in the rule: void cut 0.1, cap 0.8, clear on one success, 72 h half-life. The baseline still says the verdict tracks Juniper's reply habit (`z -0.07`).
- Rollback: constant True, rebuild.
