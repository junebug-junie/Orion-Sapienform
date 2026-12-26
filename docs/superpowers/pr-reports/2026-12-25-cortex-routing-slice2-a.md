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
  200 passed after merging origin/main again
  break-the-code: without the no-reply log line, the no_reply case of the failed-hop test fails
  break-the-code: without the failed-hop branch, test_a_failed_hop_is_named_and_does_not_end_a_shed_episode fails

services/orion-cortex-exec/tests/test_vision_council_reply_contract.py
  real verb YAML, plan runner and step executor, gateway faked; its output is the stored reply the council's tests read

services/orion-cortex-orch/tests/test_vision_council_orch_refusals.py
  2 passed; orch's real handler, only the bus faked: an orch without the verb, and an exec that never answers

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
- Finding (Orion, round 2, questions 1 and 2): the pass mark left out the time the hop adds, and "names a model" passed whatever the name was. Its count also took in camera captions, which another model writes.
  - Fix: whole-path and added-time rows, and an equality check per `correlation_id`.
  - Evidence: the baselines and queries below.
- Finding (Orion, round 2, question 3): a failed hop was only a log line. A council wait that ran out did not even name its window.
  - Fix: a standing check on `bus_tract`, which already records it, and the log line now carries the `correlation_id`.
  - Evidence: `test_a_failed_hop_is_named_and_does_not_end_a_shed_episode`, case `no_reply`.
- Finding (Orion, round 2, question 6): two failure shapes were untested.
  - Fix: orch's real replies for a missing verb and a silent exec are stored and read by the council's tests. CI refuses to rewrite the stored replies.
  - Evidence: `test_vision_council_orch_refusals.py`.
- Finding (code review): the standing check missed answers that came back after the council gave up, and the text wrongly said an old exec sends a stub prompt.
  - Fix: a `late_or_no_reply` column; the sentence is corrected.
  - Evidence: the query runs against topic foundry's same hop.

## Pass mark after the rebuild

Measured over the first full UTC day after the rebuild. The baseline is 2026-12-18 to 2026-12-25.

| Measure | Read from | Baseline | Pass |
|---|---|---|---|
| Calls whose verb is `vision_council_interpret` | `llm_call_usage.verb` | 0 | at least 95% |
| That verb on any other route | `llm_call_usage.route` | none | 0 |
| Council rows whose cited model is the one that served the same `correlation_id` | `vision_events.evidence_refs` against `llm_call_usage.model` | 100% every day (12-19 to 12-25) | 100% |
| Council rows naming a model, per call (captions left out) | the same two | 0.89 to 0.96 | at least 0.89 |
| Window published to scene rows published, median | `bus_tract.steps[].offset_ms` | 15.5 to 19.3 s | at most 19.3 s |
| The same, p95 | the same | 33.8 to 44.4 s, and 79.8 s on 12-25 | at most 79.8 s |
| Time the hop itself adds, p95 | `bus_tract.steps[].offset_ms` | none here; topic foundry's same hop: 0.43 to 0.65 s | at most 1 s |
| Asks that never reached the gateway | `bus_tract.steps` | none here; topic foundry: 0 of 3,091 | at most 1% |
| p95 model time | `llm_call_usage.duration_ms` | 30.8 to 49.4 s | at most 49.4 s |
| Calls per day | `llm_call_usage` | 480 to 961 | at least 480 |

The added-time row is the sharp one for latency. The two whole-path rows also move with the GPU queue. They start when the window is published, not when the camera caught the frame.
A miss on any of the first four rows, or on the never-reached row, means the hop is wrong: rebuild orion-vision-council from the commit before this merge.

```bash
# verb, route, model time, calls
python3 scripts/orion_sql_read.py "select recorded_at::date d, route, verb, count(*), percentile_cont(0.95) within group (order by duration_ms) p95 from llm_call_usage where (route='metacog_perception' or verb='vision_council_interpret') and outcome='served' and recorded_at>now()-interval '3 days' group by 1,2,3 order by 1"
# the cited model is the model that served
python3 scripts/orion_sql_read.py "with c as (select correlation_id, array_agg(distinct model) models from llm_call_usage where route='metacog_perception' and outcome='served' and recorded_at>now()-interval '8 days' group by 1) select v.created_at::date d, count(*) cited, count(*) filter (where substr(r,7)=any(c.models)) correct from vision_events v cross join lateral jsonb_array_elements_text(v.evidence_refs) r left join c using (correlation_id) where v.event_type<>'camera_caption' and v.created_at>now()-interval '7 days' and r like 'model:%' group by 1 order by 1"
# window published to scene rows published
python3 scripts/orion_sql_read.py "with t as (select segment_started_at::date d, (select min((s->>'offset_ms')::int) from jsonb_array_elements(steps) s where s->>'channel'='orion:vision:windows') w, (select min((s->>'offset_ms')::int) from jsonb_array_elements(steps) s where s->>'organ'='vision-council' and s->>'channel'='orion:vision:events') ev from bus_tract where segment_started_at>now()-interval '8 days' and steps @> '[{\"organ\":\"vision-council\",\"channel\":\"orion:vision:events\"},{\"organ\":\"llm-gateway\",\"channel\":\"orion:llm:call:usage\"}]') select d, count(*) n, percentile_cont(array[0.5,0.95]) within group (order by ev-w) window_to_rows_ms from t group by 1 order by 1"
# what the hop itself adds
python3 scripts/orion_sql_read.py "with t as (select segment_started_at::date d, (select min((s->>'offset_ms')::int) from jsonb_array_elements(steps) s where s->>'channel'='orion:cortex:request') a, (select min((s->>'offset_ms')::int) from jsonb_array_elements(steps) s where s->>'organ'='cortex-exec' and s->>'channel'='orion:exec:request:LLMGatewayService') b, (select min((s->>'offset_ms')::int) from jsonb_array_elements(steps) s where s->>'organ'='llm-gateway' and s->>'channel' like 'orion:exec:result:LLMGatewayService%') c, (select min((s->>'offset_ms')::int) from jsonb_array_elements(steps) s where s->>'organ'='cortex-orch' and s->>'channel' like 'orion:cortex:result%') e from bus_tract where segment_started_at>now()-interval '3 days' and steps @> '[{\"organ\":\"vision-council\",\"channel\":\"orion:cortex:request\"}]') select d, count(*) n, percentile_cont(array[0.5,0.95]) within group (order by (b-a)+(e-c)) added_ms from t group by 1 order by 1"
```

## Standing check: windows that went unread

Not only for the first day. An unread window leaves a `bus_tract` row under the window's own `correlation_id`, kept 180 days. An orch that refuses, or does not answer, shows as `never_reached_gateway`. An answer that came after the council stopped waiting shows as `late_or_no_reply`. A reply cut short, or one that did not parse, came in time, so it is not counted here: it is only in the council's log. A failure exec saw also leaves its reason in `cognition_traces`.
An old exec does not fail: it runs orch's plan on another route. That shows as the verb on another route (first query above).

```bash
python3 scripts/orion_sql_read.py "with t as (select segment_started_at::date d, steps, (select min((s->>'offset_ms')::int) from jsonb_array_elements(steps) s where s->>'channel'='orion:cortex:request') a, (select min((s->>'offset_ms')::int) from jsonb_array_elements(steps) s where s->>'organ'='cortex-orch' and s->>'channel' like 'orion:cortex:result%') e from bus_tract where segment_started_at>now()-interval '3 days' and steps @> '[{\"organ\":\"vision-council\",\"channel\":\"orion:cortex:request\"}]') select d, count(*) asked, count(*) filter (where not steps @> '[{\"organ\":\"cortex-exec\",\"channel\":\"orion:exec:request:LLMGatewayService\"}]') never_reached_gateway, count(*) filter (where not steps @> '[{\"organ\":\"llm-gateway\",\"channel\":\"orion:llm:call:usage\"}]') no_model_call, count(*) filter (where coalesce(e-a,999999)>100000) late_or_no_reply from t group by 1 order by 1"
python3 scripts/orion_sql_read.py "select timestamp::date d, coalesce(s->>'error','') reason, count(*) from cognition_traces, json_array_elements(steps) s where verb='vision_council_interpret' and metadata->>'status'<>'success' and timestamp>now()-interval '3 days' group by 1,2 order by 1,3 desc"
```

Before this change, windows that asked the gateway and got no model call: 0 to 26 a day from 12-18 to 12-23, 55 of 839 on 12-24, 182 of 1,141 on 12-25. Topic foundry's failures in the same days are 559 of 586 `pool_unreachable`, which is issue #3916. That the council's have the same cause is likely, not proven.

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
- Concern: orch asks the state service for a snapshot before every verb, and the live wait for it is 60 s (`STATE_TIMEOUT_SEC`). If that service hangs, the call does not fail: orch goes on to exec after the 60 s. The council then gives up at 100 s while the gateway may still be decoding, and that answer is lost. The longest state wait in topic foundry's 3,091 calls over 3 days was 1.2 s.
- Mitigation: none here. It affects every cortex verb. The council logs the timeout, and the next window tries again.
- Severity: low
- Concern: every cortex verb leaves a cognition trace, and a metacognitive trace labelled `reasoning` that holds its final text. This hop adds about 500 to 1,000 of each per day, holding scene JSON. The tables are `cognition_traces` and `orion_metacognitive_trace` (and the vector collection `orion_metacog_store`), not `orion_metacog`.
- Mitigation: none here. Topic foundry's verb already does the same at a similar volume.
- Severity: low
- Concern: a window that fails leaves its camera asking again on every new window, with no backoff when orch or exec is the cause. If orch refuses at once, that is up to every window (1,262 to 2,105 a day), not 850.
- Mitigation: none here. No GPU time is spent, and each camera has one call open at a time.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5966
