# PR report: cortex routing stay-off decisions

## Why this exists

Thirteen model callers still have no written decision: they skip cortex, and nobody has said whether that is allowed. This slice writes Juniper's stay-off decisions for seven of those callers and names a verb on each gateway call so the usage row is not blank.

## The broader arc

Issue #4162: the cortex bypass list needs an order, an owner, and a date. The unreviewed count has to reach 0. This pull request started as the stay-off half. Juniper merged PR #6131 into this branch, so the four background migrations now ride here too. Durable-runs stays on PR #6132.

## What came before

PR #4140 added the routing registry and the CI gate. PR #4625 moved topic foundry and memory classify onto cortex. PR #5552 made cortex carry a caller's GPU hold and seat wait. PR #5966 decided recall and the foveal probe, named mind's verbs, and moved vision council onto cortex. This slice writes the next stay-off decisions Juniper asked to close on 2026-12-31.

## Related tickets

The bypass list still has unreviewed callers that need a decision or a move onto cortex: issue #4162. Cortex image pass-through is still unverified live, which is why the affect VL read and retro watch stay off cortex: issue #4162.

## What this changes

Seven callers that skip cortex now have a written stay-off decision. Each of those gateway calls names a verb, except mind, which already named `mind_*` verbs. After PR #6131 merged into this branch, dream, crystallization concept-relation, Hub concept-relation classify, and the curiosity finding judge also run as cortex verbs. After this pull request the unreviewed count is 2. The live system is not changed until merge and the normal rebuild. Live proof after that is UNVERIFIED.

## What this does not do

Durable-runs core page fold and frozen-evidence calls still skip cortex. Those two stay `unreviewed` until PR #6132. Issue #4162 stays open. Nothing is deployed. This pull request does not grant Orion a SELECT on Juniper's affect history.

## Summary

- Mark decided, with named verbs: mind, auto-depth router, memory-card annotation, retro planner, retro watch, affect VL, agent council.
- After PR #6131 merged here: four background callers run as cortex verbs.
- Unreviewed count on this branch: 2. Issue #4162 stays open.

## Outcome moved

Seven stay-off callers have a reviewed reason. Gateway rows for those calls can carry a verb name.

## Current architecture

A file that asks a model for text either goes through cortex or has a row in `config/integration/cortex_routing.yaml`. Thirteen rows were still `unreviewed`. Mind already named verbs. The other stay-off callers sent blank verb rows.

## Architecture touched

- Routing registry: seven decided rows.
- Gateway `options.verb` on the stay-off callers that lacked one.

## Files changed

- `config/integration/cortex_routing.yaml`: seven decided rows
- `services/orion-cortex-orch/app/decision_router.py`: verb `auto_depth_select`
- `services/orion-cortex-orch/app/memory_extractor.py`: verb `memory_card_annotate`
- `services/orion-hub/scripts/retro_planner.py`: verbs `retro_goal` and `retro_goal_v2`
- `services/orion-hub/scripts/retro_watch.py`: verb `retro_watch_look`
- `services/orion-juniper-affective-state/app/vision_backend.py`: verb `juniper_affect_vision`
- `services/orion-agent-council/app/llm_client.py`: verb `agent_council_generate`
- tests for each named verb
- this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: stay-off gateway requests now carry `options.verb`
- Compatibility notes: cortex path unchanged

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-cortex-orch && PYTHONPATH=<worktree> .venv/bin/python -m pytest tests/test_stay_off_gateway_verbs.py tests/test_memory_extractor.py tests/test_auto_router.py -q
# 56 passed (after UUID fix on the new tests)

cd services/orion-hub && PYTHONPATH=<worktree> .venv/bin/python -m pytest tests/test_retro_stay_off_verbs.py tests/retro/test_experience.py -q
# 91 passed

cd services/orion-juniper-affective-state && PYTHONPATH=<worktree> .venv/bin/python -m pytest tests/test_vision_backend_verb.py tests/test_vision_backend.py -q
# 31 passed

cd services/orion-agent-council && PYTHONPATH=<worktree>:<service> .venv/bin/python -m pytest tests/test_llm_client_verb.py -q
# 1 passed

cd services/orion-mind && PYTHONPATH=<worktree> .venv/bin/python -m pytest tests/test_llm_client_verb.py -q
# 4 passed

python scripts/check_cortex_routing.py
# ok; 7 new decided entries printed
python scripts/check_verb_physiology.py
# OK (127 verbs)
python scripts/check_integration_seam.py
# OK
```

## Evals run

```text
No eval harness change. Stay-off callers keep the same gateway request shape plus options.verb.
```

## Docker/build/smoke checks

```text
No Docker rebuild. Live hop UNVERIFIED until merge and the normal rebuild.
```

## Review findings fixed

- Finding: memory-extractor stay-off reason claimed cortex would recurse orch into itself
  - Fix: rewrote the reason around the chat-history Hunter, 6 s timeout, and named verb
  - Evidence: `config/integration/cortex_routing.yaml` memory_extractor row; `main.py` Hunter on `orion:chat:history:turn`
- Finding: mind stay-off reason named only cortex-orch starts
  - Fix: reason now names Prime, replica, and consent loops too
  - Evidence: `services/orion-mind/app/main.py` constructs `MindLLMClient` for those loops
- Finding: decided agent-council row sat under an unreviewed comment
  - Fix: moved the council row into a decided section
  - Evidence: routing yaml
- Finding: hub test count in the report was 93
  - Fix: report now says 91
  - Evidence: pytest run of the two hub files

- Finding (Orion, review 2): the affect and council rows rested on "0 calls", which a reader would misread
  - Fix: the affect row says where the service runs and that the cause of no rows is not known; the council row names the path that still reaches it
  - Evidence: `curl http://circe:32799/health` returned ok on 2027-01-01; `_build_plan_for_mode` with mode council returns a `CouncilService` step; `DecisionRouter.route` with mode auto and "please debate this" returns mode council
- Finding (Orion, review 2): nothing durable said how to tell a gateway label from a cortex verb
  - Fix: a note in the registry header: count by holder and verb together
  - Evidence: `services/orion-llm-gateway/app/main.py` sets `holder` from the request's source and `verb` from `options.verb`

- Finding (code review of the new header note): it named two cortex-exec side calls without a verb YAML; there are three
  - Fix: added `journal_pageindex`
  - Evidence: `services/orion-cortex-exec/tests/test_gateway_verb_passthrough.py` pins all three names
- Finding (Orion, review 3): the affect row flattened two claims into one "unknown"
  - Fix: the row now separates "no eligible ask in the readable 24 h window" from "whether any read reached the model since 2026-10-29"
  - Evidence: Hub logs, Redis `EXISTS orion:juniper_affect:latest` = 0, live `AFFECT_CHAT_TURN_SCOPE=voice`
- Finding (Orion, review 3): a post-deploy blank verb row could be logged as a failure even when the caller cannot fire
  - Fix: the check below names which holder/verb pairs should stay empty and why
  - Evidence: `AUTO_ROUTER_LLM_ENABLED=false`; council is reached only if a caller sends mode council by hand; affect is not asked on typed turns

## Restart required

```text
No restart required until merge. After merge, rebuild the touched services in the normal deploy.
```

## Risks / concerns

- Severity: low
- Concern: live `llm_call_usage.verb` for these callers is UNVERIFIED until rebuild
- Mitigation: unit tests assert the request carries the verb

- Severity: low
- Concern: the affect service on circe is up, but `llm_call_usage` has no row from it since 2026-10-29. In the 24 h to 2027-01-01 there was no eligible ask in Hub's readable logs. Whether any read reached the model since 2026-10-29 is not proven: `orion_readonly` cannot read `juniper_multimodal_affect_log`. `pg_stat_user_tables` shows about 40 live rows, so reads happened at some point.
- Mitigation: none in this pull request. A later follow-up can ask Juniper whether Orion should get a redacting view of counts and dates only. A durable SELECT on the full affect history is hers to decide, and this routing PR does not ask for it.

## Check after the deploy

Live proof is UNVERIFIED until rebuild. Count by holder and verb together.

Should be able to go non-blank when that caller runs:
- `cortex-orch` / `memory_card_annotate`
- `orion-hub-retro` / `retro_goal` or `retro_goal_v2`
- `orion-hub-retro-watch` / `retro_watch_look`

May stay empty, and that is not a failure:
- `cortex-orch` / `auto_depth_select` while `AUTO_ROUTER_LLM_ENABLED` is false
- `agent-council` / `agent_council_generate` while nobody sends a council request by hand
- `juniper-affective-state` / `juniper_affect_vision` on typed turns, and whenever Hub does not ask for a read

Today those seven verb names return 0 rows in `llm_call_usage`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6130
