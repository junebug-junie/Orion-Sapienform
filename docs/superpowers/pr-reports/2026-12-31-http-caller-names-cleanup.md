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

An in-repo eval or script that posts to the gateway HTTP door now sends `X-Orion-Caller`. After those callers run from this code, `llm_call_usage` can show names such as `http:openai/memory-supersede-eval` instead of the bare door label.

Held leased calls also now send `X-Orion-Operator-Holder`. On an operator route that header wins, so those rows store `operator:<eval>` rather than `http:openai/<name>`. `X-Orion-Caller` on that path does not change the stored holder. One-off `gateway_call` already sent the operator holder on main; adding the caller header there does not change stored holder either.

Live rows are UNVERIFIED until those callers run again from this code. Nothing is deployed.

## What this does not do

AI Town's live Convex client is still outside this repo. Unnamed `quick_background` traffic stays on `http:openai`. No allowlist. No second API key. Nothing is deployed. `config/integration/cortex_routing.yaml` is unchanged. Heat maps are unchanged. Issue #4260 stays open until a live named row exists after a deploy.

## Summary

- `orion/evals/leased_llm.py` stamps `X-Orion-Caller` and `X-Orion-Operator-Holder` on held and one-off operator calls.
- Model replay and the Graphiti trial send a caller name with the hold.
- Direct gateway scripts and evals that used to omit the header now send one.
- CI scans the leased-lane `GATEWAY_CALLERS` inventory, plus a short analysis list, and request-level tests already read the header off mocked calls.

## Outcome moved

In-repo HTTP callers can show up under their own holder. Live proof is UNVERIFIED.

## Current architecture

The OpenAI and Anthropic doors store `http:openai/<name>` or `http:anthropic/<name>` when the client sends a valid `X-Orion-Caller`. A missing header keeps the door label. `holder_for` in `services/orion-llm-gateway/app/passthrough_proxy.py` returns an accepted `X-Orion-Operator-Holder` first and never reads `X-Orion-Caller` on that path.

Held leased calls on main sent only the GPU lease header. Live `llm_call_usage` for the last 7 days still shows unnamed operator-route rows: `http:openai` on `operator_agent` (1,299), `operator_agent_deep` (778), `operator_chat` (256), `operator_metacog` (231), and `http:anthropic` on `operator_agent_deep` (2,540). One-off operator calls that already sent the operator holder store `operator:<name>` (`operator:expeditions-paper-trial`, 1,340 rows).

## Architecture touched

- Eval helper `orion/evals/leased_llm.py`
- Model replay hold headers
- Graphiti trial client headers
- Direct gateway scripts and evals listed by the leased-lane gate
- CI static gates

## Files changed

- `orion/evals/leased_llm.py`: caller name from the operator holder; both headers on the request
- `orion/evals/tests/test_leased_llm.py`: asserts the headers
- `orion/evals/model_replay/pool_hold.py`: replay calls carry the same two headers
- `orion/evals/model_replay/tests/test_runner.py`: asserts the replay headers
- `services/orion-graphiti-adapter/scripts/graphiti_trial_clients.py`: HeaderBox always keeps `graphiti-trial`
- `services/orion-graphiti-adapter/tests/test_graphiti_trial.py`: hold set and release keep the caller name
- Direct callers: `scripts/memory_supersede_eval.py`, `scripts/memory_supersede_pass.py`, `scripts/core_page_dry_run.py`, `scripts/analysis/eval_personality_naming_grounding.py`, `orion/integration/evals/run_now_ablation_eval.py`, `orion/thought/evals/stance_task_boundary.py`, `services/orion-durable-runs/evals/run_dream_day_eval.py`, `services/orion-hub/evals/run_reading_*.py`, `services/orion-fcc/evals/compaction_replay.py`, `services/orion-ai-town/scripts/smoke_llm_rail.sh`
- Helper callers of `call_gateway`: `orion/memory/pages/evals/juniper_facts.py` (`juniper-facts-eval`), `orion/memory/pages/evals/origin_qa.py` (`origin-qa-eval`)
- `orion/memory/episode/tests/test_supersede_pass_script.py`: retry path still sends the name
- `orion/memory/pages/tests/test_juniper_facts_eval.py`, `orion/memory/pages/tests/test_origin_qa_eval.py`: helper callers pass their own name
- `tests/test_http_gateway_callers_send_caller.py`: leased-lane inventory scan, helper callers, collision scan, `call_gateway` request header
- `services/orion-llm-gateway/tests/test_operator_holder_header.py`: accepted operator holder ignores a colliding caller name
- `.github/workflows/orion-static-gates.yml`: runs that check

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: in-repo HTTP callers send `X-Orion-Caller`. Held leased calls also send `X-Orion-Operator-Holder`.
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
tests/test_http_gateway_callers_send_caller.py                       5 passed
orion/memory/pages/tests/test_juniper_facts_eval.py                  passed
orion/memory/pages/tests/test_origin_qa_eval.py                      passed
services/orion-graphiti-adapter/tests/test_graphiti_trial.py         61 passed, 6 skipped
services/orion-llm-gateway/tests/test_operator_holder_header.py
  + tests/test_caller_holder_collision.py                            57 passed
scripts/check_leased_lane_callers.py                                 PASS
scripts/check_cortex_routing.py                                      ok

break-the-code: drop X-Orion-Caller from scripts/memory_supersede_eval.py;
  test_direct_http_gateway_callers_send_x_orion_caller failed; restore passed
```

## Evals run

```text
None. This is identity plumbing on operator scripts, not a quality eval.
```

## Docker/build/smoke checks

```text
Not run. Live holder rows UNVERIFIED. No deploy.
```

## Orion review 1/3

Orion approved the direction, not the completion. Answers:

1. Held leased calls on main stored the door label, not `operator:<name>`. This PR newly sends `X-Orion-Operator-Holder` on that path, so those rows become `operator:<eval>`. `X-Orion-Caller` is ignored whenever the operator holder is accepted, so the caller header itself does not change stored holder. One-off `gateway_call` already stored `operator:<name>`. The caller header stays on the leased lane as a fallback if the operator holder is not accepted.
2. No current operator holder collides. Repo holders and live `gpu_pool_events` holders all clean to free names. Direct names in this PR also survive. A hypothetical `operator:orion-hub` would clean to `orion-hub`, which the gateway refuses, but on an operator route the accepted operator holder is returned first and the caller is never read. The client was not changed.
3. The CI check now walks `GATEWAY_CALLERS` from `scripts/check_leased_lane_callers.py`, skips files that make no HTTP model call, and requires the header. It also lists helper callers of `call_gateway`. Request-level proof is the mock-transport tests in leased_llm, model replay, memory_supersede_pass, and `call_gateway`. A comment-only mention can still pass the source scan.
4. Yes: one row per named spelling is the intent. Both heat maps key on exact holder strings and already say any other named caller prints as its raw holder. This PR does not change those maps. Held leased rows will also leave the unnamed door groups and print as `operator:<eval>`.
5. Yes. Issue #4260 stays open until a live named row exists after a deploy. Live hops are UNVERIFIED.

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
- Finding: Orion asked for a request-level check plus a repo scan, not only a hand list.
  - Fix: scan `GATEWAY_CALLERS`, keep the mock-transport tests, and lock current operator holders against service-name collisions.
  - Evidence: `tests/test_http_gateway_callers_send_caller.py` 5 passed; dropping the header from `memory_supersede_eval.py` failed the scan.
- Finding: `juniper_facts` and `origin_qa` called the gateway through `call_gateway` and would have stored `core-page-dry-run`.
  - Fix: each eval now sends its own `X-Orion-Caller`.
  - Evidence: `test_gateway_ask_names_the_juniper_facts_eval` and `test_gateway_ask_names_the_origin_qa_eval` passed.

## Restart required

```text
No restart required. These callers are host scripts and evals. Live named rows stay UNVERIFIED until a caller runs from this code.
```

## Risks / concerns

- Severity: low
- Concern: live unnamed `http:openai` traffic is still mostly AI Town `quick_background`, plus operator-route door labels until leased callers run from this branch. Issue #4260 stays open until live rows show the new names, and AI Town stays on issue #4616.
- Mitigation: do not treat this merge as live proof.

- Severity: low
- Concern: unnamed `agent`-route rows in the last 7 days had no correlation id. This patch names in-repo scripts; it does not identify an external client.
- Mitigation: leave those rows unnamed until a client sends a header.

- Severity: low
- Concern: the source scan still looks for the header string. A file can mention it in a comment and pass.
- Mitigation: mock-transport tests read the header off the leased helper, model replay, memory_supersede_pass, and `call_gateway` requests.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6129
