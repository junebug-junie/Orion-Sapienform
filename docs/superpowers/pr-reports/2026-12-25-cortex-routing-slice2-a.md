# PR report: cortex routing slice 2A (recall, mind, vision)

## Why this exists

Some of Orion's model calls still skip the cortex rail, so the call has no verb trace. Juniper accepted the remaining defaults for this slice: keep lived-memory rewrite and the foveal probe off cortex, name mind's gateway verbs, and move vision council's main scene read onto cortex.

## The broader arc

Issue #4162: the cortex bypass list needs an order, an owner, and a date. This slice shrinks that list and writes two stay-off decisions. HTTP caller naming is a separate draft (slice 2B).

## What came before

PR #4140 added the routing registry and the CI gate. PR #4625 decided two non-cognition callers and moved topic foundry and memory classify onto cortex. This slice follows that same hop for vision council, and writes the recall and foveal decisions Juniper accepted on 2026-12-25.

## Related tickets

Fixes #3472: the council's records named a model that did not answer.

The bypass list still has unreviewed callers that need a decision or a move onto cortex: issue #4162. Cortex image pass-through is still unverified live, which is why the foveal probe stays off cortex: issue #4162.

## What this changes

Vision council's main scene interpretation becomes a traced cortex verb. Lived-memory rewrite and mind's gateway calls now name `llm_call_usage.verb`. Two stay-off decisions are written in the routing registry. The live system is not changed until merge and the normal rebuild. Live proof after that is UNVERIFIED.

## What this does not do

Mind is not migrated onto cortex. The foveal probe still calls the gateway with a camera-frame attachment. Issue #4162 stays open. HTTP caller headers are not in this pull request. Nothing is deployed.

## Summary

- Recall stays off cortex. The rewrite call now names verb `lived_memory_query_rewrite` or `lived_memory_query_rewrite_short`.
- Mind stays off cortex and `unreviewed`. Gateway calls now name `mind_<phase>` or `mind_<route>`.
- Vision council main interpretation moves onto cortex as `vision_council_interpret`. Cortex-exec now accepts `metacog_perception` as a caller override so the hop keeps perception priority.
- The foveal probe stays off cortex, with a written decision.
- Unreviewed count on this branch: 13. Issue #4162 stays open.

## Outcome moved

One high-volume perception caller becomes a traced verb. Two latency or image-path callers have a written stay-off decision. Mind and recall rows in `llm_call_usage` can carry a verb name.

## Current architecture

A file that asks a model for text either goes through cortex or has a row in `config/integration/cortex_routing.yaml`. Recall rewrite, mind, vision council main, and the foveal probe all called the gateway themselves. Cortex-exec refused system route `metacog_perception` as an override, because vision used to call the gateway directly.

## Architecture touched

- Routing registry: two decided rows, one deleted row.
- New verb `vision_council_interpret`.
- Cortex-exec: verbatim messages, background lane, `metacog_perception` override and verb default.
- Vision council: cortex request for main interpretation; foveal probe unchanged on the gateway.
- Recall and mind: `options.verb` on the existing gateway call.

## Files changed

- `config/integration/cortex_routing.yaml`: recall and foveal decided; vision main row deleted
- `services/orion-recall/app/lived_rewrite.py`: verb on the gateway request
- `services/orion-mind/app/llm_client.py`: verb from phase or route
- `services/orion-vision-council/app/main.py`: cortex hop
- `orion/cognition/verbs/vision_council_interpret.yaml` and prompt stub
- `orion/llm/routes.py`: cortex-exec may override with `metacog_perception`
- cortex-exec / cortex-orch lane and verbatim lists
- `orion/bus/channels.yaml`: vision-council as cortex request producer and result consumer
- vision council settings, `.env_example`, compose, README
- tests

## Schema / bus / API changes

- Added: verb `vision_council_interpret` on existing `orion:cortex:request`. Catalog lists `orion-vision-council` as producer, and as consumer of `orion:cortex:result*`.
- Removed: vision council main `llm.chat.request`.
- Renamed: none.
- Behavior changed: scene interpretation crosses orch and exec. Foveal probe still uses the gateway.
- Waits, each longer than the one below it: gateway 90 s (it stops the decode itself), exec step 95 s, orch 98 s, council 100 s.
- The council names `llm_lane: chat`. That keeps its own route at the gateway. It does not mean the chat GPU.
- "I was not sure" records cite the model that answered, or the route alone when no reply named one.
- In `llm_call_usage`, these calls change `holder` from `vision-council` to cortex-exec's name. Filter by `verb` or `route`.
- Compatibility notes: live `.env` needs `CHANNEL_CORTEX_REQUEST` and `CHANNEL_CORTEX_RESULT_PREFIX`. Defaults exist in settings.

## Env/config changes

- Added keys: `CHANNEL_CORTEX_REQUEST`, `CHANNEL_CORTEX_RESULT_PREFIX` on orion-vision-council
- Removed keys: `COUNCIL_MODEL` on orion-vision-council. The gateway never used it. The line left in the live `.env` does nothing.
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-vision-council`, and `--check` exits 0: yes after this commit
- skipped keys requiring operator action: none

## Tests run

```text
python3 scripts/check_cortex_routing.py
  ok (24 direct model callers, all registered)

python3 scripts/check_verb_physiology.py
  OK (119 verbs)

services/orion-recall/tests/test_lived_rewrite_verb.py
  2 passed; break-the-code (drop options.verb) failed both tests, then restore passed

services/orion-mind/tests/test_llm_client_verb.py
  4 passed

services/orion-vision-council/tests
  197 passed after merging origin/main
  break-the-code: without the failed-hop branch, test_a_failed_hop_is_named_and_does_not_end_a_shed_episode fails

services/orion-cortex-exec/tests/test_vision_council_reply_contract.py
  real verb YAML, plan runner and step executor, gateway faked; its output is the stored reply the council's tests read

services/orion-llm-gateway/tests/test_lane_priority_ceiling.py, test_lane_routes.py, test_lane_senders.py
  163 passed; the same options on the background lane do move to metacog_background

python3 scripts/check_definition_drift.py --gate
  PASS

services/orion-cortex-exec/tests/test_caller_messages_verbatim.py
services/orion-cortex-exec/tests/test_executor_llm_route_override.py
orion/llm/tests/test_routes.py
services/orion-cortex-orch/tests/test_execution_lanes.py
  passed

_resolve_llm_route_override({"options": {"llm_route": "metacog_perception"}})
  ('metacog_perception', 'metacog_perception')
```

## Evals run

```text
No eval harness change. Vision council has no new eval for this hop.
```

## Docker/build/smoke checks

```text
Not run. Live hop UNVERIFIED. No deploy.
```

## Review findings fixed

- Finding: cortex-exec dropped `metacog_perception`, so the vision hop would fall through to `quick`.
  - Fix: add `metacog_perception` to `CORTEX_OVERRIDE_SYSTEM_ROUTES`, default the verb to that route, and test the override.
  - Evidence: `_resolve_llm_route_override` returns `metacog_perception`; `orion/llm/tests/test_routes.py` and `test_executor_llm_route_override.py` passed.
- Finding: vision request test did not lock caller options.
  - Fix: assert structured-output keys, temperature, max_tokens, and gateway timeout.
  - Evidence: `test_llm_cortex_request.py` passed.
- Finding: recall and mind tests did not lock “still on the gateway”.
  - Fix: recall asserts channel and `llm.chat.request`; mind `_bus_chat` asserts the same kind.
  - Evidence: those tests passed.

- Finding (code review, blocker): the gateway moved the call from `metacog_perception` to `metacog_background`, because exec put it on the background lane. The heat reflex sheds that route.
  - Fix: the council sends `llm_lane: chat`, which keeps the caller's route.
  - Evidence: `test_orions_sight_keeps_perception_priority_through_cortex` in the gateway's tests.
- Finding (Orion, question 2): the council's wait was 2 s longer than the gateway's, and orch waited 900 s.
  - Fix: the waits nest, 90, 95, 98, 100 s.
  - Evidence: `test_each_wait_outlives_the_one_below_it`.
- Finding (Orion, question 3, issue #3472): records named `llama-3-8b` while Qwen3.5 9B answered.
  - Fix: records cite the served model; `COUNCIL_MODEL` is removed.
  - Evidence: `test_a_window_cites_the_model_that_answered_it`.
- Finding (Orion, question 5): a hop that failed in orch or exec ended an open shed episode, as if the pool had said yes.
  - Fix: the probe is released, the episode stays open, and the log names the failure.
  - Evidence: `test_a_failed_hop_is_named_and_does_not_end_a_shed_episode`.
- Finding (Orion, question 7): the council's tests used hand-made replies.
  - Fix: exec's real reply is stored, and CI fails if exec's output changes.
  - Evidence: `test_vision_council_reply_contract.py`, now a step in `cortex-exec-concurrency-tests.yml`.

## Pass mark after the rebuild

Measured over the first full UTC day after the rebuild. The baseline is 2026-12-18 to 2026-12-25, served calls on route `metacog_perception`.

| Measure | Baseline | Pass |
|---|---|---|
| Calls whose verb is `vision_council_interpret` | 0 | at least 95% |
| That verb on any other route | none | 0 |
| `vision_events` rows naming a model, per call | 1.39 to 2.10 | at least 1.39 |
| p95 model time | 30.8 to 49.4 s | at most 49.4 s |
| Calls per day | 480 to 961 | at least 480 |

A miss on the first three rows means the hop is wrong: rebuild orion-vision-council from the commit before this merge.

```bash
python3 scripts/orion_sql_read.py "select recorded_at::date d, route, verb, count(*), percentile_cont(0.95) within group (order by duration_ms) p95 from llm_call_usage where (route='metacog_perception' or verb='vision_council_interpret') and outcome='served' and recorded_at>now()-interval '3 days' group by 1,2,3 order by 1"
python3 scripts/orion_sql_read.py "select created_at::date d, count(*) from vision_events where evidence_refs::text like '%model:%' and created_at>now()-interval '3 days' group by 1 order by 1"
```

## Restart required

```bash
# After Juniper merges. Not run in this session.
# Rebuild orion-cortex-exec and orion-cortex-orch first, orion-vision-council last:
# the council's new verb does not exist until exec and orch have it.
```

If no restart is required:

```text
No restart in this session. After merge, those three services need the normal rebuild. Live hop UNVERIFIED until then.
```

## Risks / concerns

- Severity: medium
- Concern: the live vision hop is UNVERIFIED. Two extra bus hops add latency. `metacog_perception` must survive exec and the gateway's lane routing, which tests on both sides now pin.
- Mitigation: keep the foveal probe on the gateway; do not deploy from this session.
- Severity: medium
- Concern: orch asks the state service for a snapshot before every verb, and the live wait for it is 60 s (`STATE_TIMEOUT_SEC`). If that service hangs, the council gives up at 100 s while the gateway may still be decoding, and that answer is lost.
- Mitigation: none here. It affects every cortex verb. The council logs the timeout, and the next window tries again.
- Severity: low
- Concern: every cortex verb leaves a cognition trace, and a metacognitive trace labelled `reasoning` that holds its final text. This hop adds about 500 to 1,000 of each per day, holding scene JSON.
- Mitigation: none here. Topic foundry's verb already does the same at a similar volume.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5966
