# PR report: cortex routing durable-runs migration

## Why this exists

Durable-runs still asked the model gateway itself for core page folds and frozen-evidence judgments, so those calls had no verb trace. Cortex now carries a caller's GPU hold, so these two files can hop through cortex without dropping the hold.

## The broader arc

Issue #4162: the cortex bypass list needs an order, an owner, and a date. This is the last slice. After it, the unreviewed count is 0.

## What came before

PR #5552 made cortex carry `gpu_lease` and `gateway_pool_wait_sec`. Durable-runs already sent other verbs through cortex with the run hold. The stay-off decisions and the four background migrations are the two stacked pull requests this one sits on.

## Related tickets

The bypass list needed every unreviewed caller decided or moved onto cortex: issue #4162.

## What this changes

Core page fold and frozen-evidence durable-run calls become traced cortex verbs. The frozen-evidence call still carries the run's GPU hold. After this pull request the unreviewed count is 0. The live system is not changed until merge and the normal rebuild. Live proof after that is UNVERIFIED.

## What this does not do

Nothing is deployed. Live cortex hops for these verbs are UNVERIFIED. This pull request is stacked on the background-migrations branch.

## Summary

- New verbs `core_page_fold` and `durable_frozen_evidence`.
- Delete the last two unreviewed bypass rows.
- Unreviewed count: 0. `Fixes #4162`.

## Outcome moved

The cortex bypass registry has no unreviewed callers.

## Current architecture

`core_page_fold.py` and `runner.py` built `llm.chat.request`. Durable-runs already had `_cortex_orch_rpc` for other verbs.

## Architecture touched

- Two new verbs
- Durable-runs callers
- Cortex-exec / orch verbatim and background lists
- Channel catalog: durable-runs no longer produces gateway intake

## Files changed

See the pull request diff.

## Schema / bus / API changes

- Added: verbs `core_page_fold`, `durable_frozen_evidence`
- Removed: durable-runs direct gateway requests
- Behavior changed: frozen-evidence replies are read from the cortex gateway block; `gpu_lease` still rides the request

## Env/config changes

- none

## Tests run

```text
durable-runs focused tests, cortex-exec verbatim/background, orch lanes, lapilli lane_requests, routing gates
```

## Evals run

```text
Lapilli frozen_evidence_judge now goes through orch/exec.
```

## Docker/build/smoke checks

```text
No Docker rebuild. Live hop UNVERIFIED until merge and the normal rebuild.
```

## Review findings fixed

- Finding: stacked merge from the background-migration branch reintroduced the two durable-runs unreviewed rows
  - Fix: kept those rows deleted so the unreviewed count stays 0
  - Evidence: `config/integration/cortex_routing.yaml` has no `status: unreviewed`
- Finding: CI definition drift after durable-runs left gateway intake
  - Fix: re-locked `config/metrics/metric_definitions.lock.json`
  - Evidence: `python3 scripts/check_definition_drift.py --gate` PASS
- Finding: verb timeout 605 s sat under the 900 s settings ceiling
  - Fix: raised `core_page_fold` and `durable_frozen_evidence` to 930000 ms
  - Evidence: verb YAML
- Finding: gateway result catalog still named durable-runs
  - Fix: dropped `orion-durable-runs` from that consumer list
  - Evidence: `orion/bus/channels.yaml`
- Finding: distill finish-reason test did not assert the GPU hold
  - Fix: the test now asserts `gpu_lease` on the cortex request
  - Evidence: `test_runner_memory_distill_finish_reason.py`
- Finding: Orion asked for a test where the gateway block is missing but `final_text` is present
  - Fix: fold and frozen-evidence callers refuse a reply with no gateway block
  - Evidence: `test_a_reply_without_the_gateway_block_is_refused_even_with_final_text`, `test_final_text_without_the_gateway_reply_is_not_an_answer`

## Restart required

```text
No restart required until merge.
```

## Risks / concerns

- Severity: medium
- Concern: live hold pass-through on these two verbs is UNVERIFIED
- Mitigation: unit tests assert gpu_lease on the frozen-evidence cortex request; core page fold still takes its own gateway lease as before

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6132
