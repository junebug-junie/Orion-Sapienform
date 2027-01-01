# PR report: cortex routing durable-runs migration

## Why this exists

Durable-runs still asked the model gateway itself for core page folds and frozen-evidence judgments, so those calls had no verb trace. Cortex now carries a caller's GPU hold, so these two files can hop through cortex without dropping the hold.

## The broader arc

Issue #4162: the cortex bypass list needs an order, an owner, and a date. This is the last slice. After it, the unreviewed count is 0.

## What came before

PR #5552 made cortex carry `gpu_lease` and `gateway_pool_wait_sec`. Durable-runs already sent other verbs through cortex with the run hold. This pull request sits on PR #6130. Juniper already merged PR #6131 into that branch.

## Related tickets

The bypass list needed every unreviewed caller decided or moved onto cortex: issue #4162.

## What this changes

Core page fold and frozen-evidence durable-run calls become traced cortex verbs. The frozen-evidence call still carries the run's GPU hold. After this pull request the unreviewed count is 0. The live system is not changed until merge and the normal rebuild. Live proof after that is UNVERIFIED.

## What this does not do

Nothing is deployed. Live cortex hops for these verbs are UNVERIFIED. Deploying this does not give the fold a better GPU seat, and it does not raise an alarm when a core page goes stale. This pull request is stacked on PR #6130.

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
services/orion-durable-runs/tests: 2102 passed, 749 skipped (the Postgres tests need a database)
services/orion-lapilli-host/tests: 245 passed, 8 skipped
orion/llm, route view, judge placement, payload extract, bus catalog: 83 passed
services/orion-llm-gateway/tests (lane, route, judge, lease): 307 passed
cortex-exec verbatim, background routing, route override; orch lanes; Hub request builder: passed
check_cortex_routing, check_verb_physiology, check_integration_seam, check_definition_drift --gate: OK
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

- Finding: cortex-exec dropped the fold's route, so Orion's core pages would have been written by the small model on `quick`
  - Fix: `memory_distill` is now a route cortex-exec accepts from a caller (`orion/llm/routes.py`); Hub and orion-actions still refuse it
  - Evidence: `services/orion-lapilli-host/tests/test_core_page_fold_route.py` runs the real orch, exec and gateway code, and fails without the fix
- Finding: with no GPU hold, the gateway would also have moved the fold to `metacog_background`
  - Fix: the fold sends `llm_lane: chat`, which keeps the named route, as `runner.verb_payload` already does
  - Evidence: the same test fails without it
- Finding: a failed fold stored `llm_failed` with no reason (issue #4843)
  - Fix: the attempt and tick rows now store one code: `no_gpu_seat`, `llm_timeout`, `answer_cut_at_max_tokens`, `no_gateway_reply` or `llm_error`
  - Evidence: `test_a_failed_call_stores_why_and_keeps_the_old_page`
- Finding: the fold accepted a page cut at max_tokens, and refused a good page that opens on words such as "read timeout"
  - Fix: a cut page is refused; the page text is kept and the cite check judges it
  - Evidence: `test_a_page_cut_at_max_tokens_is_refused`, `test_a_page_that_opens_on_an_error_it_remembers_is_kept`
- Finding (Orion, review 2/3): a refused frozen-evidence reply might freeze nothing and still look like success
  - Fix: `_call_frozen_evidence_llm` raises. Distill retries, then marks the run `failed`. A cut answer can split the episode; one message that cannot split fails the attempt. Resonance does the same retry-then-fail. Nothing is frozen from a refused reply.
  - Evidence: `runner.py` `_call_frozen_evidence_llm`; `episode_distill_graph.py` `distill_attempt`; `test_frozen_evidence_cut_answer.py`

## Merge order

1. PR #6130 (`feat/cortex-routing-decisions`, into main). PR #6131 is already merged into that branch.
2. PR #6132 (this one), last. Its base is `feat/cortex-routing-decisions`. Merging this pull request first would only update that branch. Main would not get these verbs until PR #6130 merges.

Issue #4162 closes, and the unreviewed count is 0 on main, only when both remaining pull requests reach main.

## Restart required

```text
No restart until merge. The new verbs and the route list are read by cortex-orch and cortex-exec too, so
orion-cortex-orch, orion-cortex-exec and orion-durable-runs must all be rebuilt. The normal pull plans this.
Until cortex-orch and cortex-exec run the new code, these calls fail or lose their route.
```

## Risks / concerns

- Severity: medium
- Concern: live hold pass-through on these two verbs is UNVERIFIED
- Mitigation: unit tests assert gpu_lease on the frozen-evidence cortex request; core page fold still takes its own gateway lease as before. The same path already carries holds live for other durable-run verbs. After the deploy, post the `gpu_pool_leases` rows for one distill run on the pull request
- Severity: medium
- Concern: no alarm when a core page goes stale. The old page stays, and only the `memory_page_fold_attempt` and `memory_page_fold_tick` rows and a Hub tab note say so. On 2026-12-30 all nine fold attempts failed; each waited 300 s for a GPU seat and got none. This is older than this pull request. Deploying this pull request does not restore the fold's seat and does not alert anyone.
- Mitigation: the rows now name the reason. Issue #4843 is the open fold-failure ticket. This pull request does not add a cron check or a Hub Pending Attention card. That alarm is not owned here.
- Severity: medium
- Concern: the fold still asks for route `memory_distill` (live `CORE_PAGE_FOLD_ROUTE=memory_distill`). The pool gives that route priority `system`. The move changes who is named as the caller. It does not give the fold a better seat. If the seat is gone, the fold still fails the same way, and the row now names `no_gpu_seat`.
- Mitigation: `llm_lane: chat` keeps the named route. Live seat odds after deploy are UNVERIFIED.
- Severity: low
- Concern: these calls now show holder `cortex-exec` instead of `orion-durable-runs` in `gpu_pool_leases`, so a report grouped by holder (`orion/physiology/heat_archaeology.py`) shows a step on the deploy day
- Mitigation: join `cognition_traces` on `correlation_id` = `turn_correlation_id` to get the verb

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6132
