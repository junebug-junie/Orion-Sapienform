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

**The name `operator:<eval>` is typed by the caller.** The gateway checks its shape and that the route is an operator route, and nothing else. `operator:orion-hub` would be accepted. The `holder` inside the lease header is typed by the same client, and the pool does not compare it with the hold. `llm_call_usage` has no lease id. The pool's own record does: each held call's `admitted` row in `gpu_pool_events` carries `hold_lease_id`, which leads to the hold and the name given when the seat was taken. This lists any call whose name differs from its hold's name:

```sql
select c.holder call_says, h.holder hold_says, count(*) from gpu_pool_events c join gpu_pool_events h on h.lease_id = c.detail->>'hold_lease_id' and h.event = 'admitted' where c.event = 'admitted' and c.holder like 'operator:%' and c.holder <> h.holder and c.generated_at > now() - interval '7 days' group by 1, 2
```

Four readers of GPU time and waits would have counted a named eval wrongly, because its calls now carry the same name as its hold. They now leave out a call whose holder is `operator:%` and that ran inside a hold: the physiology report's card holders and queue waits, the power attribution tool, and Mind Atlas. That gate is deliberate. Live, in 7 days to 2027-01-01 11:00Z, it matches 0 of 42,674 hold-child `admitted` rows, because those children are still named `http:*` or a bus holder. Nested calls that are not named `operator:%` still count beside their holds. This slice stops the new same-name duplication. It does not make every nested call count once.

Live rows are UNVERIFIED until those callers run again from this code. Nothing is deployed.

## What this does not do

AI Town's live Convex client is still outside this repo. Unnamed `quick_background` traffic stays on `http:openai`. No allowlist. No second API key. Nothing is deployed. `config/integration/cortex_routing.yaml` is unchanged. The heat map labels are unchanged, so `http:openai` still prints as "AI Town" (see Risks). Issue #4260 stays open until a live named row exists after a deploy.

## Summary

- `orion/evals/leased_llm.py` stamps `X-Orion-Caller` and `X-Orion-Operator-Holder` on held and one-off operator calls.
- Model replay and the Graphiti trial send a caller name with the hold.
- Direct gateway scripts and evals that used to omit the header now send one.
- CI scans the leased-lane `GATEWAY_CALLERS` inventory, plus a short analysis list, and request-level tests already read the header off mocked calls.
- Readers of `gpu_pool_events` leave out an `operator:%` call made inside a hold, so a named eval is counted once. Nested calls still named `http:*` are unchanged.
- Power attribution now counts a lease that is still open at the end of the window. It had the start and end times swapped for those.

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
- `services/orion-durable-runs/app/physiology_report.py`: card holders and queue waits leave out an eval's calls inside its own hold
- `orion/introspect/power_attribution.py`: the same, and the swapped start and end times of open leases
- `orion/mind_atlas/load.py`: the same for GPU seconds per organ
- `services/orion-durable-runs/tests/test_hold_calls_stay_out_of_background_readers.py`: runs all four queries on a real Postgres
- `services/orion-llm-gateway/tests/test_operator_holder_header.py`: accepted operator holder ignores a colliding caller name
- `.github/workflows/orion-static-gates.yml`: runs that check

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: in-repo HTTP callers send `X-Orion-Caller`. Held leased calls also send `X-Orion-Operator-Holder`. Four readers leave out an `operator:%` call made inside a hold.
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
tests/test_http_gateway_callers_send_caller.py                       7 passed
orion/memory/pages/tests/test_juniper_facts_eval.py
  + orion/memory/pages/tests/test_origin_qa_eval.py                  21 passed
services/orion-graphiti-adapter/tests/test_graphiti_trial.py         61 passed, 6 skipped
services/orion-llm-gateway/tests/test_operator_holder_header.py
  + tests/test_caller_holder_collision.py                            57 passed
scripts/check_leased_lane_callers.py                                 PASS
scripts/check_cortex_routing.py                                      ok

break-the-code: drop X-Orion-Caller from scripts/memory_supersede_eval.py;
  test_direct_http_gateway_callers_send_x_orion_caller failed; restore passed
```

Added after Orion's review 2/3:

```text
services/orion-durable-runs/tests/test_hold_calls_stay_out_of_background_readers.py
  + services/orion-durable-runs/tests/test_physiology_report.py        48 passed, on a throwaway Postgres 16
orion/introspect/tests + orion/physiology/tests                        passed
orion/mind_atlas                                                       22 passed
services/orion-hub/tests/test_power_attribution_introspect_listener.py 7 passed

break-the-code: without the new condition, card holders and power attribution say 110 s for a 60 s hold,
  Mind Atlas says 110 s, and the queue wait median falls from 2,820 s to 1,410 s. Each failed the test.
The whole orion-durable-runs suite was not completed here: with a test database set it ran past 10 minutes
  and was stopped. CI runs it.
```

Added after Orion's review 3/3:

```text
orion/introspect/tests/test_power_attribution.py
  + orion/physiology/tests/test_heat_archaeology.py                    36 passed
services/orion-hub/tests/test_power_attribution_introspect_listener.py 7 passed
orion/mind_atlas                                                       22 passed
services/orion-durable-runs/tests/test_hold_calls_stay_out_of_background_readers.py
  + tests/test_physiology_report.py                                    46 passed, 2 skipped (no local DSN)

break-the-code: with the old inline predicate, test_pool_busy_sql_uses_the_shared_hold_child_predicate failed;
  after calling not_a_hold_child_sql("s") it passed.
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

## Orion review 2/3

Orion approved the direction, on one condition: use the lease's own holder, or say plainly that the operator name is typed by the caller. The report now says it, under "What this changes". The lease header's holder is no safer, so it was not used. Answers are on session thread `dce3d51abca7`.

## Orion review 3/3

Orion approved the direction, not a finished thing. They do not approve reading "four readers count a named eval once" as "no reader double-counts a nested call". The report now says the `operator:%` gate is deliberate and live matches 0 rows. Answers are on session thread `dce3d51abca7`.

## Review findings fixed

- Finding: the report said unnamed `agent`-route rows had no correlation id, without naming the door (Orion, 2/3).
  - Fix: the risk line names the door and the counts.
- Finding: importing `CALLER_HEADER`, or a comment, passed the source scan (Orion, 2/3).
  - Fix: the scan reads the syntax tree and wants the header as a key of a headers mapping.
  - Evidence: `test_naming_the_header_without_sending_it_does_not_count`.
- Finding: a held eval would be counted twice, once as its hold and once as its calls (found while answering 2/3; the last two readers by code review).
  - Fix: card holders, queue waits, power attribution and Mind Atlas leave out an `operator:%` call made inside a hold. Nested `http:*` calls still count.
  - Evidence: `test_an_eval_that_names_its_calls_is_counted_once_on_postgres`.
- Finding: power attribution inlined its own hold-child test, with no `event = 'admitted'` filter (Orion, 3/3).
  - Fix: it now calls `not_a_hold_child_sql("s")`, still gated on `operator:%`.
  - Evidence: `test_pool_busy_sql_uses_the_shared_hold_child_predicate`.
- Finding: power attribution never counted a lease still open at the end of the window, and could subtract time (older bug, found by the same test).
  - Fix: both halves of the `union all` list start before end.
  - Evidence: the same test. Live, a 48 h window ending 2027-01-01 05:00Z gains 0.09 h for one open run.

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
Yes, and the pull does it. This branch changes code that runs in orion-durable-runs and orion-hub. Against main, the deploy planner lists:
orion-fcc, orion-graphiti-adapter, orion-harness-governor, orion-durable-runs, orion-hub.
orion-llm-gateway is not in the list and needs no restart to store the names.

Host scripts send their name as soon as they run from a checkout that has this code. The copies of run_reading_* and
run_dream_day_eval inside the Hub and durable-runs images stay unnamed until those images are rebuilt.
```

## Risks / concerns

- Severity: low
- Concern: unnamed `http:openai` traffic is not only AI Town, but both heat maps label it "AI Town". In 7 days to 2027-01-01 05:00Z, outside operator routes, 2,932 of 4,677 rows were on `quick_background`, the only route the town should use. The other 1,745 (37%) were not the town's route. Some of the 2,932 may not be the town either. Changing the label, or naming those callers, is a later slice. Operator-route rows keep the door label until leased callers run from this branch. Issue #4260 stays open until live rows show the new names, and AI Town's own header is issue #4616, which was closed as parked, not fixed.
- Mitigation: do not treat this merge as live proof.

- Severity: low
- Concern: on `http:openai`, 213 of 245 unnamed `agent`-route rows in the last 7 days had no correlation id. They date from 12-30 and 12-31, when the pool admitted 218 calls on that route inside holds named `operator:choice-graph-trial`. On `http:anthropic`, every unnamed `agent` row has one. No operator-route row has one, so after this change the typed name is the only trace those rows keep in `llm_call_usage`.
- Mitigation: use `hold_lease_id` in `gpu_pool_events` to check a name (query above). `agent` is not an operator route, so a held call there is named only by `X-Orion-Caller`.

- Severity: low
- Concern: a stored `operator:<eval>` name is the caller's word. The gateway could store the hold's own name only if the pool returned it on attach. That is a later slice.
- Mitigation: the query under "What this changes" shows any mismatch.

- Severity: low
- Concern: no named row from this code exists yet.
- Mitigation: the first proof should be cheap and write nothing to Orion's memory. Held: one short request through `python -m orion.evals.leased_llm chat --lane fast --holder operator:caller-name-proof`. Direct: `services/orion-ai-town/scripts/smoke_llm_rail.sh`, which stores `http:openai/ai-town-smoke` on `/v1/chat/completions`. The session runs both after the merge and pull. The pull is a deploy and needs Juniper's yes. Do not use `scripts/memory_supersede_pass.py` for this. Live proof stays UNVERIFIED. Issue #4260's exit is a named row on `http_openai` (`/v1/chat/completions`) or `http_anthropic` (`/v1/messages`). `/v1/embeddings` writes no `llm_call_usage` row.

- Severity: low
- Concern: the source scan sees a headers mapping with the name in it, not that the mapping reaches the gateway call.
- Mitigation: mock-transport tests read the header off the leased helper, model replay, memory_supersede_pass, and `call_gateway` requests.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6129
