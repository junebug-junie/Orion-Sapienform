# PR report: name in-repo HTTP model callers

## Why this exists

The model gateway still cannot tell which in-repo program sent many HTTP calls. Those rows stay on the shared door label `http:openai`. This change makes the in-repo callers send their own name.

## The broader arc

The cortex routing audit asked who calls a model without going through cortex, and how a new HTTP caller would show up. Issue #4260 asked the gateway to record which program sent an HTTP model call. The header exists. This slice wires the in-repo callers that still omitted it.

## What came before

PR #4618 added `X-Orion-Caller` on the OpenAI and Anthropic doors. PR #5968 made FCC send `fcc` and refused a name that matches a real service. Analysis scripts such as `answer_first_test.py` already sent a name. Operator evals through `orion/evals/leased_llm.py` still did not.

## Related tickets

The gateway did not record which program sent an HTTP model call: issue #4260. Caller names stay free, with colliding service names refused: issue #4641. AI Town's live Convex client still omits the header: issue #4616.

## What this changes

An in-repo eval or script that posts to the gateway HTTP door now sends `X-Orion-Caller`. After those callers run from this code, `llm_call_usage` can show names such as `http:openai/memory-supersede-eval` instead of the bare door label. Operator evals also send `X-Orion-Operator-Holder`, which still wins on operator routes. Live rows are UNVERIFIED until those callers run again.

## What this does not do

AI Town's live Convex client is still outside this repo. Unnamed `quick_background` traffic stays on `http:openai`. No allowlist. No second API key. Nothing is deployed. `config/integration/cortex_routing.yaml` is unchanged.

## Summary

- `orion/evals/leased_llm.py` stamps `X-Orion-Caller` and `X-Orion-Operator-Holder` on held and one-off operator calls.
- Model replay and the Graphiti trial send a caller name with the hold.
- Direct gateway scripts and evals that used to omit the header now send one.
- A static test lists those files, and CI runs it.

## Outcome moved

In-repo HTTP callers can show up under their own holder. Live proof is UNVERIFIED.

## Current architecture

The OpenAI and Anthropic doors store `http:openai/<name>` or `http:anthropic/<name>` when the client sends a valid `X-Orion-Caller`. A missing header keeps the door label. FCC already sends `fcc`. Several analysis scripts already send a name. Leased operator evals sent only the GPU lease header, so their rows stayed `http:openai`.

## Architecture touched

- Eval helper `orion/evals/leased_llm.py`
- Model replay hold headers
- Graphiti trial client headers
- Direct gateway scripts and evals listed in the static test
- CI static gates

## Files changed

- `orion/evals/leased_llm.py`: caller name from the operator holder; both headers on the request
- `orion/evals/tests/test_leased_llm.py`: asserts the headers
- `orion/evals/model_replay/pool_hold.py`: replay calls carry the same two headers
- `orion/evals/model_replay/tests/test_runner.py`: asserts the replay headers
- `services/orion-graphiti-adapter/scripts/graphiti_trial_clients.py`: HeaderBox always keeps `graphiti-trial`
- `services/orion-graphiti-adapter/tests/test_graphiti_trial.py`: hold set and release keep the caller name
- Direct callers: `scripts/memory_supersede_eval.py`, `scripts/memory_supersede_pass.py`, `scripts/core_page_dry_run.py`, `scripts/analysis/eval_personality_naming_grounding.py`, `orion/integration/evals/run_now_ablation_eval.py`, `orion/thought/evals/stance_task_boundary.py`, `services/orion-durable-runs/evals/run_dream_day_eval.py`, `services/orion-hub/evals/run_reading_*.py`, `services/orion-fcc/evals/compaction_replay.py`, `services/orion-ai-town/scripts/smoke_llm_rail.sh`
- `orion/memory/episode/tests/test_supersede_pass_script.py`: retry path still sends the name
- `tests/test_http_gateway_callers_send_caller.py`: inventory check
- `.github/workflows/orion-static-gates.yml`: runs that check

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: in-repo HTTP callers send `X-Orion-Caller`
- Compatibility notes: unnamed calls still keep the door label. Operator holder still wins on operator routes.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
orion/evals/tests/test_leased_llm.py                                 41 passed
orion/evals/model_replay/tests/test_runner.py::test_model_calls_go_to_the_gateway_under_the_tasks_hold  passed
orion/memory/episode/tests/test_supersede_pass_script.py             18 passed
tests/test_http_gateway_callers_send_caller.py                       1 passed
services/orion-graphiti-adapter/tests/test_graphiti_trial.py         61 passed, 6 skipped
scripts/check_leased_lane_callers.py                                 PASS
scripts/check_cortex_routing.py                                      ok

break-the-code: drop X-Orion-Caller from OperatorLane.headers();
  test_hold_is_background_operator_class_and_every_call_goes_to_the_gateway_with_the_hold failed; restore passed
```

## Evals run

```text
None. This is identity plumbing on operator scripts, not a quality eval.
```

## Docker/build/smoke checks

```text
Not run. Live holder rows UNVERIFIED. No deploy.
```

## Review findings fixed

- Finding: Graphiti hold-release test still expected empty headers.
  - Fix: assert the caller name remains after release.
  - Evidence: `services/orion-graphiti-adapter/tests/test_graphiti_trial.py` 61 passed, 6 skipped.
- Finding: the inventory test was not in CI.
  - Fix: add it to `orion-static-gates.yml`.
  - Evidence: the workflow step runs `tests/test_http_gateway_callers_send_caller.py`.
- Finding: model replay imported `CALLER_HEADER` and then wrote the literal.
  - Fix: use `CALLER_HEADER` in the returned dict.
  - Evidence: model-replay header test passed.

## Restart required

```text
No restart required. These callers are host scripts and evals. Live named rows stay UNVERIFIED until a caller runs from this code.
```

## Risks / concerns

- Severity: low
- Concern: live unnamed `http:openai` traffic is still mostly AI Town `quick_background`, plus any caller that has not been re-run from this branch. Issue #4260 stays open until live rows show the new names, and AI Town stays on issue #4616.
- Mitigation: do not treat this merge as live proof.

- Severity: low
- Concern: unnamed `agent`-route rows in the last 7 days had no correlation id. This patch names in-repo scripts; it does not identify an external client.
- Mitigation: leave those rows unnamed until a client sends a header.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6129
