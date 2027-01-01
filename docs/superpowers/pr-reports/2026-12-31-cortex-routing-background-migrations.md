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

## Restart required

```text
After merge, rebuild orion-cortex-orch and every orion-cortex-exec lane first: the verb files are baked into their images.
Then orion-dream, orion-hub and orion-memory-consolidation. A caller rebuilt before them asks for a verb they do not know and gets a refusal.
```

## Risks / concerns

- Severity: medium
- Concern: live hops UNVERIFIED. The holder name in llm_call_usage becomes cortex-exec, so filter by verb.
- Mitigation: round-trip tests through the real orch plan, exec step and gateway route choice. Counting queries are in the answer to Orion on this pull request.
- Concern: the two relation callers allow 2 s for the extra orch and exec hops. If that is too little, answers are lost.
- Mitigation: a lost crystallization answer is stored as `unrelated` with confidence 0. There were 0 such rows in the 7 days to 2026-12-31, so any new one shows.
- Concern: dream and both relation callers never sent a temperature, so the model server's default applied. Cortex-exec sends 0.7 when a caller names none.
- Mitigation: none yet. The judge is not affected: it sends 0.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6131
