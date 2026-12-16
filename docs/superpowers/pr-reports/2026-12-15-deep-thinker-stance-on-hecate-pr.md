# feat(turns): a deep thinker turn runs entirely on hecate

## Why this exists

Juniper wants to run a chat turn and a deep thinker turn at the same time, without one waiting for the other's machine. Today they collide. A deep thinker turn does its main work on hecate, but it plans before that, and checks and repairs its answer after that, on circe's chat GPU. That GPU does one job at a time. On 2026-12-15 two deep thinker turns died in the planning step after about four and a half minutes each, while hecate sat idle.

## The broader arc

Hecate's deep reasoning lane (`docs/runbooks/hecate-deep-thinking.md`): a slow, long-context model for hard work. This moves the rest of such a turn onto that machine.

## What came before

- PR #5127 made hecate accept Hub agent turns at all. Its live check found this problem.

## Related tickets

- Part of issue #5154 (a chat turn can wait minutes for the chat GPU while background work holds it). That issue stays open: ordinary chat turns can still hit it.

## What this changes

For a Hub turn in Agent mode with deep thinker picked:

- It plans (forms its stance) on hecate.
- Its final check runs on hecate, and the model thinks before it gives the verdict.
- If the check finds a problem, the repair runs on hecate too.
- It no longer shares a queue with chat turns. The harness governor ran both one at a time, so a chat turn waited for a whole deep thinker turn to finish.

Every other turn runs where it did before.

## What this does not do

- It does not let a chat turn interrupt background work on the chat GPU.
- It does not let one Hub browser tab run two turns. Each tab still handles one turn at a time, so running both at once needs two tabs.
- It does not add a fallback to circe. If hecate is off or resting, the turn stops at the planning step. Its main work would have been refused anyway.
- One small job still asks for the chat GPU at the start of a turn (`current_turn_signal_probe`). It gives up after 3 seconds and the turn goes on.

## Is hecate good enough to check answers?

We replayed 80 real answers twice each: once unchanged, and once with a false claim added.

| | Flash-Next (circe, today) | Hecate, thinking off | Hecate, thinking on (this PR) |
|---|---|---|---|
| False claims caught, of 80 | 69 | 55 | **74** |
| Unchanged answers flagged, of 80 | 34 | 24 | **34** |
| Typical time per check | 23 s | 10 s | 26 s |

- False claims: passes the rule set before the test (difference +6 points, 95% interval -3 to +16).
- Unchanged answers: **misses the rule.** Both models flagged 34, but the interval is -12 to +12 points and the limit was 10. 80 answers are too few to settle it.
- All 160 verdicts were readable. None needed the retry.
- Juniper saw these numbers on 2026-12-16 and accepted them without a larger test.

## Summary

- `turn_route_for_model_label` in `orion/llm/routes.py`: agent model, route `agent`; deep thinker model, route `deep.thinker.v1`; anything else, no override. Hub uses it for the stance. `orion/harness/finalize.py` uses it for the check and the repair.
- On hecate the check runs with thinking on, effort `low`, and at most 4,096 tokens for reasoning and verdict together.
- If that answer is cut off or unreadable, the check is asked once more with thinking off. Both tries together get at most 480 seconds. A call that failed outright is not retried.
- The repair keeps its current settings (thinking off, sized budget).

## Outcome moved

A deep thinker turn no longer needs the chat GPU to plan, check or repair. Each step is proven on hecate by itself through the running services. A whole Hub turn with this change is UNVERIFIED until Hub and the harness governor are deployed.

## Current architecture

Hub sent a route for the stance step only for agent-lane turns. For a deep thinker turn it sent none, and cortex-exec then used its default, `chat`. The harness governor sent the check and the repair of such a turn to `chat` by name.

## Architecture touched

Hub's turn orchestrator, the harness finalize chain, the governor's chat queue (a second lock for deep thinker turns) and the shared route list. Turns that hold a GPU reservation are unchanged. The `judge` class in `config/gpu_pool.yaml` still does not name hecate.

## Files changed

- `orion/llm/routes.py`: the helper
- `orion/hub/turn_orchestrator.py`: uses it for the stance
- `orion/harness/finalize.py`: uses it for the check and the repair; thinking settings and the retry
- `services/orion-harness-governor/app/bus_listener.py`, its README and `tests/test_lane_dispatch_channels.py`: the second lock
- `orion/harness/tests/test_finalize_thinking_judge.py` (new), `test_finalize_judge_placement.py`, `test_finalize_owner_lane.py`
- `services/orion-hub/tests/test_turn_orchestrator_ws_frames.py`, `services/orion-cortex-exec/tests/test_default_llm_route_for_step.py`
- `services/orion-cortex-exec/app/executor.py`: one docstring line
- `services/orion-hub/static/js/app.js`: the resting message
- `services/orion-durable-runs/tests/test_physiology_market_warm_cache.py`: an unrelated test that failed once in CI on timing. Its setup step no longer runs under the 0.2 s limit meant for the hung read

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `StanceReactRequestV1.llm_route`, and the check and repair requests to cortex-exec, can now carry `deep.thinker.v1`
- Compatibility notes: the fields already exist and the running services already accept this value

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
orion/harness, orion/llm, orion/cognition/prompts                          1272 passed
orion-harness-governor: all tests                                           153 passed, 1 failed
  test_start_passes_settings_into_pool_config: cannot read ~/.fcc/.env on this machine (permission denied)
orion-hub: turn orchestrator file                                            61 passed
orion-cortex-exec: test_default_llm_route_for_step.py                        14 passed
Earlier, for the stance part: wider orion-hub set                           241 passed
```

## Evals run

```text
judge_lane_compare_eval, 80 turns, two ways each, thinking low: numbers above.
  planted claims  69 -> 74   difference +0.062  interval [-0.031, 0.156]   rule met
  unchanged       34 -> 34   difference  0.000  interval [-0.119, 0.119]   rule NOT met (limit 0.10)
  unreadable      0 of 160                                                rule met
The eval script is on branch test/judge-on-hecate-eval, not in this PR.
Stance: two live requests read by hand, not compared side by side (issue #5186).
```

## Docker/build/smoke checks

```text
Two live stance requests with this route, 17:33 UTC (2cd557f3, b81ba31d). Both reached hecate's
lane with the route intact. Both were refused: shed:host_resting, because Juniper had put hecate to rest.

Retried once hecate was awake, 18:00 UTC, through the running orion-thought, cortex-exec and gateway:
  5ac59765  served_by=hecate-worker-agent-deep  200  8.1 s  339 tokens  finish=stop  disposition=proceed
  c48854df  served_by=hecate-worker-agent-deep  200  5.5 s  332 tokens  finish=stop  disposition=proceed
Both parsed as a full stance. Times are the model call alone. The Hub half is not deployed.

Final check and repair, made-up text, this branch's code through the running cortex-exec and gateway, 2026-12-16 05:08 UTC:
  bd005c1d  honest answer        aligned      9.6 s
  179c9956  planted false claim  misaligned   8.5 s
  841aee20  repair of that       1.8 s, removed only the false sentence
  2882b954  cap forced to 120    cut off, retried with thinking off, misaligned (2.8 s + 4.0 s)
All five calls: route deep.thinker.v1 in llm_call_usage.
```

## Review findings fixed

- Finding: chat and deep thinker turns still ran one at a time in the harness governor.
  - Fix: deep thinker turns have their own lock. Two of them still run one after the other.
  - Evidence: `test_a_deep_thinker_turn_and_a_chat_turn_run_at_the_same_time`
- Finding: a "context overflow" reply was retried with the same oversized prompt.
  - Fix: error text now counts as a failed call.
  - Evidence: `test_a_failed_call_is_not_retried`
- Finding: an error while building the request was hidden as a bad verdict, for every turn.
  - Fix: the request is built before the guarded part, as before.
  - Evidence: `test_a_request_that_cannot_be_built_raises`
- Finding: the retry could outlast Hub's wait.
  - Fix: both tries share one 480 s limit.
  - Evidence: `test_the_retry_only_gets_the_time_that_is_left`
- Finding: the final check and repair still use the chat route, so the wait can move to the end of the turn.
  - Fix: both now run on hecate for these turns.
  - Evidence: `test_a_deep_thinker_turn_is_judged_on_hecate`, `test_a_deep_thinker_turn_is_repaired_on_hecate`
- Finding: heat can refuse this route, and cannot refuse `chat`.
  - Fix: none needed. The main work uses the same route, so a hot cabinet already stopped these turns.
  - Evidence: `config/gpu_pool.yaml` routes
- Finding: the exec test pins old behaviour and does not guard this change.
  - Fix: none needed. The Hub test covers the new behaviour.
  - Evidence: `test_stance_runs_on_hecate_only_for_deep_thinker_turns`

- Finding (Orion): the resting message names the chat machine, which is wrong when hecate rests.
  - Fix: it now says a machine this turn needs.
  - Evidence: `restingTurnText` in `services/orion-hub/static/js/app.js`
- Finding (Orion): what happens with `judge`, or with hecate's model named in Orion mode?
  - Fix: both pinned by tests. `judge` cannot be picked; a named model takes the stance with it.
  - Evidence: `test_stance_runs_on_hecate_only_for_deep_thinker_turns`

## Restart required

After merge, from the clean primary `main` checkout, once Juniper says yes to each restart:

```bash
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

## Risks / concerns

- Severity: low
- Concern: hecate's model has answered only two stance requests, both about technical work. How it does on personal or emotional messages is not known.
- Mitigation: only deep thinker turns use it. Reverting this PR and rebuilding both services puts the steps back.
- Concern: personal messages on hecate's stance are UNVERIFIED (issue #5186).
- Concern: hecate's model now checks its own draft, so it may share the draft's blind spots. The replay did not measure that: those drafts came from other turns.
- Concern: the check's false-alarm rate on hecate is not settled (see the table). A false alarm costs a needless repair. Both models already flag 34 of 80 (issue #5224).
- Concern: a check can use up to 4,096 tokens on hecate's one slot, plus one retry. Two deep thinker turns at once still queue behind each other.
- Concern: if the check gets no seat, the draft goes to repair. If repair also gets no seat, the turn ends in an error and Hub shows the unchecked draft, cut at 2,000 characters (issue #5196).
  How often: rare. 16 runs in 7 days ended with a failed repair. All were Orion's own workflows, none an ordinary chat turn. In 14 the draft was only GPU error text; one real draft was over the limit. None is evidence of the wait in issue #5154: 12 read `hold_not_granted:released` (the turn's own GPU reservation had already ended) and 4 read `pool_unreachable`. A wait that ran out reads `deadline`. Query:
  `SELECT correlation_id, workflow, length(run_artifact->>'draft_text'), run_artifact->>'grounding_status' FROM harness_turn_trace WHERE created_at > now() - interval '7 days' AND run_artifact->>'grounding_status' LIKE 'orion_response_repair exec failed%';`
- Which model formed a stance: use `llm_call_usage.served_by` with `verb='stance_react'`. `route` is only what was asked for. `model` is blank when the call timed out with no reply.
- Limit of the records: `llm_call_usage` holds only calls that reached a model. A refused call is in `gpu_pool_events`: `event='unavailable'`, the lane in `work_class`, the cause in `reason`. `role` is empty because no GPU was given.
- Issues opened: issue #5196 (draft cut when repair fails), issue #5154, issue #5184 (stance ledger columns never filled), issue #5186 (side-by-side stance check). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5176
