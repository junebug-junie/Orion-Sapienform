# PR report: cortex routing slice 2A (recall, mind, vision)

## Why this exists

Some of Orion's model calls still skip the cortex rail, so the call has no verb trace. Juniper accepted the remaining defaults for this slice: keep lived-memory rewrite and the foveal probe off cortex, name mind's gateway verbs, and move vision council's main scene read onto cortex.

## The broader arc

Issue #4162: the cortex bypass list needs an order, an owner, and a date. This slice shrinks that list and writes two stay-off decisions. HTTP caller naming is a separate draft (slice 2B).

## What came before

PR #4140 added the routing registry and the CI gate. PR #4625 decided two non-cognition callers and moved topic foundry and memory classify onto cortex. This slice follows that same hop for vision council, and writes the recall and foveal decisions Juniper accepted on 2026-12-25.

## Related tickets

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
- Compatibility notes: live `.env` needs `CHANNEL_CORTEX_REQUEST` and `CHANNEL_CORTEX_RESULT_PREFIX`. Defaults exist in settings.

## Env/config changes

- Added keys: `CHANNEL_CORTEX_REQUEST`, `CHANNEL_CORTEX_RESULT_PREFIX` on orion-vision-council
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-vision-council`, and `--check` exits 0: yes after this commit
- skipped keys requiring operator action: none

## Tests run

```text
python3 scripts/check_cortex_routing.py
  ok (24 direct model callers, all registered)

python3 scripts/check_verb_physiology.py
  OK (114 verbs)

services/orion-recall/tests/test_lived_rewrite_verb.py
  2 passed; break-the-code (drop options.verb) failed both tests, then restore passed

services/orion-mind/tests/test_llm_client_verb.py
  4 passed

services/orion-vision-council/tests
  190 passed after rebase onto origin/main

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

## Restart required

```bash
# After Juniper merges. Not run in this session.
# Rebuild orion-vision-council, orion-cortex-exec, orion-cortex-orch.
```

If no restart is required:

```text
No restart in this session. After merge, those three services need the normal rebuild. Live hop UNVERIFIED until then.
```

## Risks / concerns

- Severity: medium
- Concern: the live vision hop is UNVERIFIED. Two extra bus hops add latency. `metacog_perception` must survive exec, which the unit tests now pin.
- Mitigation: keep the foveal probe on the gateway; do not deploy from this session.

## PR link

(draft; filled after open)
