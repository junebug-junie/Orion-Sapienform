# Flip the goal failure discount out of shadow

## Why this exists

Orion's chat wants now get a pass or fail. Repeated failure was supposed to make attention chase the next chat want less hard. That cut has been computed and ignored since the verdicts first shipped. The wait for live grades is over, and the flip check passed.

## The broader arc

Act consequence bets, Patch 2 (`docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md`): acts serve goals, goals close, repeated failure discounts the goal. This pull request is the go-live of that discount. Design: `docs/superpowers/specs/2026-12-25-goal-failure-discount-flip-design.md`.

## What came before

PR #4106 shipped the verdicts and left the discount in shadow, so attention would not use a grade nobody had checked live. Issue #4172 and issue #4173 asked whether the grader or the per-target discount should change first. Juniper kept both defaults on 2026-12-25.

## Related tickets

- Goal episode verdicts land, then decide the shadow discount: issue #4107. This pull request is the flip. The issue stays open until a live discount above 0 fires, or Juniper says the inert wire is enough.
- Goal verdict ignores the expected reply rate: issue #4172. Closed. Keep the current rule.
- Goal failure discount lowers world:chat wants that no act measured: issue #4173. Closed. Keep the discount per target.

## What this changes

After deploy, a stored chat-goal discount can lower the attention bias of the next chat want. New verdicts no longer say the grade is unused. They say which cut was set as of the verdict, or that none was. A failed chat want shows amber on the Inner Sky only when it set a cut.

## What this does not do

It does not change how a want is graded. It does not rewrite old verdicts. It does not close issue #4107. Day-one chat-want bias should stay the same while the stored discount is still 0. Live history has never stored a discount above 0. The last two non-void chat verdicts are both failed, so one more fail in the 14-day window would store a discount. That live effect is not verified until it happens. Nothing is deployed by this pull request.

## Summary

- `GOAL_FAILURE_DISCOUNT_SHADOW` is False. One constant. No env key.
- Pin tests now expect the live path. Shadow can still be turned back on in a test.
- New verdicts record `discount_shadow: false`. Old rows stay as written.
- The trail line and the Inner Sky colour follow the stored discount, not the flag alone.
- The `goal_context held` log line names the goal it holds, and says when the discount is an old held value.
- Comments and the attention-runtime README match the live rule.

## Outcome moved

The ignore switch is off in code. Live attention has not moved: the running images still have the old constant, and the stored discount is still 0.

## Current architecture

The sql-writer grades `world:chat` episodes. After 3 failed non-void verdicts in 14 days it stores a discount. Attention-runtime stamps that discount on the goal announcement and never changes `priority`. Substrate-runtime's `goal_context` ignored the stamp while the constant was True.

## Architecture touched

- Shared constant and comments: `goal_verdict.py`, `goal_context.py`, `field_goal.py`, `channels.yaml`
- Sql-writer grader comment and verdict stamp (already read the constant)
- Attention-runtime tests and README
- Replay eval trail-line labels

## Files changed

- `docs/superpowers/specs/2026-12-25-goal-failure-discount-flip-design.md`: the approved flip design
- `docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md`: dated note that shadow ended
- `orion/attention/field_attention/goal_verdict.py`: constant False
- `orion/substrate/attention/goal_context.py`: comment
- `orion/schemas/field_goal.py`: comment
- `orion/bus/channels.yaml`: comment
- `services/orion-sql-writer/app/field_goal_verdict.py`: comment
- `services/orion-sql-writer/tests/test_field_goal_verdict_integration.py`: pin False
- `services/orion-sql-writer/evals/goal_episode_verdict_replay.py`: trail-line labels
- `services/orion-attention-runtime/tests/test_goal_failure_discount.py`: live path is the default
- `orion/temporal_self/sources.py` and its test: the trail line says which cut was set as of the verdict
- `orion/sky_trail/verdicts.py` and `services/orion-hub/tests/test_inner_sky_routes.py`: amber only with a cut
- `services/orion-attention-runtime/README.md`: discount is live in code
- `services/orion-substrate-runtime/app/goal_context_listener.py`: log held `GoalContext.priority`
- `services/orion-substrate-runtime/tests/test_goal_context_listener.py`: that log
- `.github/workflows/orion-attention-runtime-tests.yml`: run the listener test
- `docs/superpowers/pr-reports/2026-12-25-goal-failure-discount-flip-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: after deploy, `goal_context` applies `failure_discount` when it is present
- Compatibility notes: no new field. Readers already accept `failure_discount`.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=$PWD .venv/bin/python -m pytest -q \
  services/orion-attention-runtime/tests/test_goal_failure_discount.py \
  orion/attention/tests/test_goal_verdict.py \
  services/orion-sql-writer/evals/test_goal_episode_verdict_replay.py \
  orion/temporal_self/tests/test_goal_episode_source.py
61 passed

PYTHONPATH=$PWD .venv/bin/python -m pytest -q \
  orion/substrate/tests/test_goal_context_target_carry.py \
  orion/substrate/tests/test_goal_context_staleness.py \
  services/orion-hub/tests/test_inner_sky_routes.py -k "goal or failed or discount or inner_sky"
54 passed

Scratch Postgres on 127.0.0.1:55439:
ORION_SQL_WRITER_TEST_DATABASE_URI=... pytest -q services/orion-sql-writer/tests/test_field_goal_verdict_integration.py
5 passed
```

The pin test failed while the constant was still True, then passed after the flip.

```text
PYTHONPATH=$PWD:services/orion-substrate-runtime .venv/bin/python -m pytest -q \
  services/orion-substrate-runtime/tests/test_goal_context_listener.py
6 passed
```

The held-priority test failed when the log printed the announcement priority instead of the held one, then passed after the restore.

After Orion's second review, with `origin/main` merged:

```text
PYTHONPATH=$PWD pytest -q test_goal_failure_discount.py test_goal_verdict.py test_goal_episode_verdict_replay.py \
  orion/temporal_self orion/sky_trail test_goal_context_target_carry.py test_goal_context_staleness.py
749 passed
services/orion-substrate-runtime/tests/test_goal_context_listener.py: 6 passed
services/orion-hub/tests/test_inner_sky_routes.py: 44 passed
```

The Postgres test and the replay were not run again: the grader did not change.

After Orion's third review (`origin/main` had nothing new to merge):

```text
orion/temporal_self orion/sky_trail, goal verdict, flip replay eval and discount tests: 739 passed
services/orion-hub/tests/test_inner_sky_routes.py: 44 passed
```

## Evals run

```text
goal_episode_verdict_replay.py --days 30
2026-12-26 06:10Z, sql-writer DSN, read-only
flip check: READY
live-written: completed 35, failed 14, share 0.71, graded 49, span 25.9 days
re-graded: completed 37, failed 14, share 0.73, graded 51, span 28.3 days
baseline: 53 settled, completed 37 vs 37.2 expected, z -0.07
would end discounted: 0
live shadow rows: 0
failed verdicts holding a graded act below the void cut: 0 of 14
held discount: 0
```

## Docker/build/smoke checks

```text
UNVERIFIED. No image was built in this worktree.
Rebuild for this diff (10 services): see "Restart required".
```

## Review findings fixed

- Finding: stale comments still said goal_context ignores the discount in shadow.
  - Fix: updated `channels.yaml`, `field_goal.py`, the sql-writer grader docstring, and the attention test docstring.
  - Evidence: those files now say the discount is applied while the constant is off.
- Finding: README and test comments treated issue #4107 as already closed.
  - Fix: they now say the issue stays open until a live discount fires.
  - Evidence: `services/orion-attention-runtime/README.md`
- Finding: replay eval still called the shadow trail line "today".
  - Fix: the line now says "while the discount is in shadow".
  - Evidence: `goal_episode_verdict_replay.py`
- Finding: Orion review 1/3 asked how to prove the held goal uses the lower priority, and how to prove day-one bias is unchanged. The listener logged only the announcement priority.
  - Fix: substrate-runtime now logs `goal_context held` with announcement priority, held priority, and `failure_discount`. The spec names that line, and the producer line `field_goal_provenance_published ... failure_discount=`.
  - Evidence: `test_handle_bus_message_logs_held_priority_after_the_discount`

- Finding: Orion review 2, questions 1 and 8. The held line could show another goal's priority, and hid a discount that is an old held value.
  - Fix: the line adds `held_artifact_id` and `discount_held_s`.
  - Evidence: `test_handle_bus_message_logs_held_priority_after_the_discount` covers both cases.
- Finding: Orion review 2, questions 3 and 4. With the flag off and a discount of 0, the trail line dropped its caveat and the Inner Sky painted amber, though nothing was cut.
  - Fix: both read `failure_discount_after` too. The line says which cut was set, or that none was (exact words below, after review 3).
  - Evidence: `test_out_of_shadow_the_line_says_what_the_stored_discount_is`, `test_a_goal_failure_is_amber_only_when_it_set_a_live_cut`.
- Finding: Orion review 3, question 3. The trail line said "a 35% cut is set", but the stored cut is not decayed. After 72 h attention holds half of it.
  - Fix: the line says "a 35% attention cut was set as of this verdict, and it fades", or "no attention cut was set as of this verdict".
  - Evidence: `test_out_of_shadow_the_line_says_what_the_stored_discount_is`. It also checks the line in Orion's now, which cuts a label at 200 characters. The code review found that a first, longer wording lost its end there.
- Finding: Orion review 3, question 1. This report named 12 services. The rebuild names 10: 9 from the planner, plus orion-cortex-orch.
  - Fix: corrected under "Restart required", with what each one changes.
  - Evidence: `python3 scripts/rebuild_affected_services.py --plan --base <merge base>`

## Restart required

After merge, the normal rebuild. Ask Juniper first. The rebuild names 10 services. The planner's 9, in this start order:

```text
orion-attention-runtime
orion-cortex-exec
orion-explorer
orion-sql-writer
orion-durable-runs
orion-hub
orion-substrate-runtime
orion-thought
orion-mind
```

The tenth is orion-cortex-orch: the pull script adds it whenever orion-cortex-exec is rebuilt.

An earlier version of this report named 12. That was wrong: the planner skips a file whose change is only comments, so orion-bus-mirror, orion-spark-concept-induction and orion-world-pulse are not rebuilt.

Four services change behaviour: orion-sql-writer (the flag on new verdicts), orion-durable-runs (the trail words), orion-hub (the colour), orion-substrate-runtime (the cut and the held line). The other six do not change. Five import a changed module and do not use the changed part. The pull rebuilds them because it follows imports.

The services are rebuilt one after another, not all at once. The new orion-sql-writer starts before the new orion-durable-runs and orion-hub. That does not put the new flag in front of the old words: orion-durable-runs reads a verdict only when it is at least 300 s old (`TEMPORAL_SELF_READ_LAG_SEC`), and its rebuild starts about 1 s after orion-sql-writer is up. The colour reads the event that orion-durable-runs writes. It fails only if the orion-durable-runs or orion-hub rebuild fails and the old container stays up. Orion's own `dig sky` uses the same colour rule and gets it when the pull updates their sandbox. No deploy until she says yes to that one rebuild.

## Risks / concerns

- Severity: medium
- Concern: the verdict still tracks Juniper's reply habit (`z -0.07`). A fail often means she did not answer.
- Mitigation: void cut 0.1, cap 0.8, clear on one success, 72 h half-life. Rollback is the constant back to True.
- Severity: medium
- Concern: day-one trail and Inner Sky change even while the discount is 0. Chat-want bias should not.
- Mitigation: stage 1 checks the trail. Stage 2 waits for `failure_discount > 0`. Issue #4107 stays open.
- Severity: low
- Concern: the winner of attention is read by other parts (the attention schema, Prime's attention line). A lower chat bias changes that winner more often once a cut fires. Over 7 days, a goal's bias changed the winner in 103 of 273 self-model rows while `world:chat` was wanted.
- Mitigation: that is the purpose of the discount. Watch it in stage 2.
- Severity: low
- Concern: a trail line keeps the cut as it stood when its verdict was recorded. A verdict that comes out of order can leave it out of date.
- Mitigation: it has not happened live. The line is dated ("as of this verdict"). The latest `field_goal_episode` row holds the newer stored cut; the faded cut is `failure_discount` on the next announcement.
- Severity: low
- Concern: if the orion-durable-runs rebuild fails after orion-sql-writer's works, a new failed verdict gets the old words and no caveat, and that trail line stays.
- Mitigation: after the deploy, check that both services came up. If not, finish orion-durable-runs within 5 minutes or look for such a line.
- Issues opened: none. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5980
