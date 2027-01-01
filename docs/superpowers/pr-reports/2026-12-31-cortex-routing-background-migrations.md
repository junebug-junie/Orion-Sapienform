# PR report: cortex routing background caller migrations

## Why this exists

Four background model callers still skip cortex, so those calls have no verb trace. This slice moves dream recombination, crystallization concept-relation, Hub concept-relation classify, and the curiosity finding judge onto cortex, using the same verbatim-message hop as topic foundry.

## The broader arc

Issue #4162: the cortex bypass list needs an order, an owner, and a date. After the stay-off decisions, six callers remained unreviewed. This slice migrates four of them. Durable-runs stays for the next pull request.

## What came before

PR #4625 moved topic foundry and memory classify onto cortex with caller messages kept verbatim. PR #5552 made cortex carry a GPU hold. PR #5966 moved vision council onto cortex. The stay-off decisions for the other seven callers are in the stacked pull request on `feat/cortex-routing-decisions`. This slice follows the same hop for four background callers.

## Related tickets

The bypass list still has unreviewed callers that need a decision or a move onto cortex: issue #4162. Durable-runs still skip cortex after this slice: issue #4162.

## What this changes

Dream REM recombination, crystallization concept-relation, Hub concept-relation classify, and the curiosity finding judge become traced cortex verbs. After this pull request the unreviewed count is 2. The live system is not changed until merge and the normal rebuild. Live proof after that is UNVERIFIED.

## What this does not do

Durable-runs core page fold and frozen-evidence calls still skip cortex. Issue #4162 stays open until that follow-up. Nothing is deployed. This pull request is stacked on the stay-off decisions branch.

## Summary

- New verbs: `dream_recombine`, `memory_concept_relation`, `hub_concept_relation_classify`, `curiosity_finding_judge`.
- Delete the four matching bypass rows.
- Unreviewed count on this branch: 2.

## Outcome moved

Four background callers become traced verbs. Gateway holder names change from the caller to cortex-exec; filter by verb.

## Current architecture

Those four files built `llm.chat.request` themselves. Cortex-exec already forwards `gpu_lease` and verbatim caller messages.

## Architecture touched

- Four new verbs and stub prompts
- Dream, Hub, crystallization callers
- Cortex-exec / orch verbatim and background lists
- Channel catalog: dream no longer produces gateway intake; memory-consolidation consumes cortex results

## Files changed

See the pull request diff.

## Schema / bus / API changes

- Added: four verbs on existing `orion:cortex:request`
- Removed: those callers' `llm.chat.request`
- Behavior changed: replies are `CortexClientResult`; callers read the gateway block through `gateway_chat_fields_from_cortex_payload`

## Env/config changes

- Added keys: `CHANNEL_CORTEX_RESULT_PREFIX` on orion-dream
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-dream`, and `--check` exits 0 after commit

## Tests run

```text
dream, crystallization, hub classifier/register/door, cortex-exec verbatim/background, orch lanes, lapilli lane_requests
```

## Evals run

```text
Lapilli lane_requests cases for the migrated callers now go through orch/exec.
```

## Docker/build/smoke checks

```text
No Docker rebuild. Live hop UNVERIFIED until merge and the normal rebuild.
```

## Review findings fixed

- Finding: merge of stay-off review fixes left conflict markers in `config/integration/cortex_routing.yaml`
  - Fix: removed the markers and kept the decided agent-council row; dropped the four migrated unreviewed rows
  - Evidence: worktree YAML parses; `python3 scripts/check_cortex_routing.py --require-base` exits 0
- Finding: CI static gates failed metric definition drift after channel catalog edits
  - Fix: re-locked `config/metrics/metric_definitions.lock.json` for dream leaving gateway intake and memory-consolidation consuming cortex results
  - Evidence: `python3 scripts/check_definition_drift.py --gate` PASS
- Finding: `dream_recombine` verb timeout 95 s cuts a default dream-carry hop (165 s). Cortex-exec waits the step timeout on a held call with no seat wait.
  - Fix: raised `timeout_ms` to 185000
  - Evidence: `services/orion-dream/tests/test_dream_carry.py::test_dream_recombine_verb_timeout_covers_default_carry_hop`
- Finding: channel catalog still listed dream and memory-consolidation as gateway callers
  - Fix: dropped those names from gateway intake producers and gateway result consumers
  - Evidence: `tests/test_memory_consolidation_bus_catalog.py`
- Finding: classifier and crystallization tests would stay green if the hop stayed on `llm.chat.request`
  - Fix: those tests now assert channel, kind, and verb
  - Evidence: `test_concept_relation_classifier.py`, `test_memory_crystallization_concept_relation.py`
- Finding: dream empty-reply path never reported a cortex-exec failure
  - Fix: empty text now asks `cortex_exec_failure_detail` before treating the hop as empty content
  - Evidence: `test_gateway_error_reply_raises_instead_of_returning_empty_text`
- Finding (blocker, code review): the gateway ignored the curiosity judge's route. Cortex-exec named the background lane, so the gateway served `metacog_background` (a 9B) instead of `agent`. That model is not in `PASSED_JUDGE_MODELS`, so every finding would have been stored without a label. Hub classify had the same swap, `quick` to `metacog_background`.
  - Fix: both callers now name their LLM lane (`llm_lane` `agent` and `chat`), so the gateway keeps the route they ask for
  - Evidence: `services/orion-lapilli-host/tests/test_cortex_round_trip.py::test_the_gateway_serves_the_route_the_caller_named`
- Finding: unit tests made up the cortex reply by hand
  - Fix: the four callers now read a reply built by the real cortex-orch plan and the real cortex-exec step
  - Evidence: `test_cortex_round_trip.py`, 13 tests. Putting 95 s back in the verb file fails the timeout test.
- Finding: a broken hop read as a JSON parse error or an empty answer in the other three callers
  - Fix: the warning or `judge_error` now carries cortex's own reason
  - Evidence: `test_a_pool_refusal_is_named_not_read_as_nothing_to_say`

- Finding (Orion, review 2/3): nothing showed that the GPU stops before the caller leaves, or that a dream's lease still finds its act
  - Fix: the relation callers wait 5 s, not 2 s, past the gateway's budget. Two tests hold the clocks and the id, through both of orch's ways to reach exec and exec's own intake
  - Evidence: `test_cortex_round_trip.py`, 15 tests. A new id minted in exec's intake fails the id test
- Finding (code review): the first version of the id test compared a constant with itself on the exec side
  - Fix: exec now gets the envelope orch really sent, and the id is not the harness's constant
- Finding (Orion, review 3/3): dream and both relation callers never sent a temperature, so the model host's default applied. Cortex-exec filled 0.7.
  - Fix: for those three verbs, exec leaves temperature unset when the caller named none. The judge still sends 0.
  - Evidence: `test_a_caller_that_named_no_temperature_still_leaves_it_unset`. Putting the 0.7 fill back fails it.

## Check after the deploy

Not done until each verb has one live row. The dream row needs the act too: `on_the_act` must equal `own_leases`.

```text
python3 scripts/orion_sql_read.py "select u.verb, l.holder, count(distinct u.call_id) calls, count(distinct l.lease_id) filter (where l.hold_lease_id is null) own_leases, count(distinct l.lease_id) filter (where a.act_id is not null) on_the_act, count(distinct l.lease_id) filter (where l.hold_lease_id is not null) carry_leases from llm_call_usage u join gpu_pool_leases l on l.turn_correlation_id = u.correlation_id left join grammar_acts a on a.correlation_id = l.turn_correlation_id and a.actor = 'dream.cycle' and a.verb = 'make' where u.verb in ('dream_recombine','memory_concept_relation','hub_concept_relation_classify','curiosity_finding_judge') and u.created_at > now() - interval '2 days' group by 1,2"
python3 scripts/orion_sql_read.py "select verb, route, count(*) n, percentile_cont(0.95) within group (order by wait_ms) p95_wait_ms, max(wait_ms) max_wait_ms from llm_call_usage where verb in ('dream_recombine','memory_concept_relation','hub_concept_relation_classify','curiosity_finding_judge') and created_at > now() - interval '2 days' group by 1,2 order by 1"
```

## Restart required

```text
After merge, rebuild orion-cortex-orch and every orion-cortex-exec lane first: the verb files are baked into their images.
Then orion-dream, orion-hub and orion-memory-consolidation. A caller rebuilt before them asks for a verb they do not know and gets a refusal.
```

## Risks / concerns

- Severity: medium
- Concern: live hops UNVERIFIED. The holder name in llm_call_usage becomes cortex-exec, so filter by verb.
- Mitigation: round-trip tests through the real orch plan, exec step and gateway route choice. Counting queries are in the answer to Orion on this pull request.
- Concern: the relation callers allow 5 s for the extra orch and exec hops (raised from 2 s). In 42 live cortex calls that way took a median of 0.1 s and at most 4.9 s. The part before cortex-orch's first record is not in that number. A call that takes longer loses its answer, and the GPU may then work up to its budget (5 s Hub, 8 s crystallization, 165 s dream carry, 180 s judge) for nobody.
- Mitigation: a lost crystallization answer is stored as `unrelated` with confidence 0. There were 0 such rows in the 7 days to 2026-12-31, so any new one shows.
- Concern: a judge wait on route `agent` can exceed the 180 s read. In the 7 days to 2027-01-01, 2 of 156 hub/`agent` calls waited more than 180 s (max 257.5 s). Those hops time out, retry twice, then store `judge_error`.
- Mitigation: the day-after check prints `wait_ms`. There is no per-caller switch back to the direct gateway call; a revert is a rebuild.

## Merge

Juniper merged PR #6131 into `feat/cortex-routing-decisions` at commit `933a213115`. The temperature fix `3d20bee9ae` landed after that merge, so it is carried onto PR #6130. Live hops remain UNVERIFIED.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6131
