## Summary

- Region summaries now ask cortex for one short sentence, on verb `graph_compression_summarize`.
- The request kind is `cortex.orch.request`. `reply_to` sits on the envelope and is never empty.
- The call uses the background lane and skips the chat stance build, so a cache sentence does not wait behind chat.
- The old direct gateway call is gone, and so is its entry in `config/integration/cortex_routing.yaml`.
- A failed or empty reply still stores the structural sentence. The tick does not die.

## Outcome moved

A summary request can be accepted and answered. Before, the gateway refused the envelope (`unsupported_kind`) and the reply had nowhere to go, so every summary timed out and fell back to structural text. Live rows are still UNVERIFIED until this is deployed and a region is actually queued.

## Current architecture

`RegionSummarizer` published kind `chat.request.v1` on the gateway channel and put the reply channel inside the payload. The gateway only accepts `llm.chat.request` or `legacy.message`. It answered the refusal on the envelope `reply_to`, which was empty. The caller waited, timed out, and stored a structural sentence. `compression_artifacts` has no rows live.

## Architecture touched

- `orion-graph-compression` summarizer and worker
- cortex verb `graph_compression_summarize` (new yaml and prompt)
- family `graph.compression` (exempt from temporal experience: the text is a cache row)
- `orion:cortex:request` producer and `orion:cortex:result*` consumer
- cortex-exec skip list so this verb does not build a chat stance
- cortex routing registry: the summarizer bypass entry is deleted

## Files changed

- `services/orion-graph-compression/app/summarizer.py`: cortex request instead of the refused gateway envelope
- `services/orion-graph-compression/app/worker.py`: pass the cortex channel and wait longer than the model step
- `services/orion-graph-compression/app/settings.py`: cortex channel, reply prefix, 120s timeout
- `orion/cognition/verbs/graph_compression_summarize.yaml`: the verb
- `orion/cognition/prompts/graph_compression_summarize.j2`: the instruction
- `config/physiology/families.yaml`: family `graph.compression`
- `config/integration/organs.yaml`: exemption, cache rows are not a temporal experience
- `config/integration/cortex_routing.yaml`: delete the broken bypass entry
- `orion/bus/channels.yaml`: graph-compression produces the cortex request and consumes the reply
- `services/orion-cortex-exec/app/executor.py`: skip the chat stance build for this verb
- tests, README, compose, `.env_example`, and the routing-gate comment

## Schema / bus / API changes

- Added: verb `graph_compression_summarize`; family `graph.compression`; graph-compression listed on `orion:cortex:request` and `orion:cortex:result*`
- Removed: direct gateway call from the summarizer; its cortex-routing bypass entry
- Renamed: none
- Behavior changed: a successful reply is stored as `summary_kind = llm`. Timeout and empty text stay `structural`.
- Compatibility notes: `LLM_GATEWAY_BUS_CHANNEL` is no longer read. A leftover in a local `.env` is inert.

## Env/config changes

- Added keys: `CORTEX_REQUEST_CHANNEL`, `CORTEX_RESULT_PREFIX`, `COMPRESSION_LLM_TIMEOUT_SEC` (120)
- Removed keys: `LLM_GATEWAY_BUS_CHANNEL` (no longer read; the sync script does not delete it from the live `.env`)
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes (`--all-keys`, then `--force-keys COMPRESSION_LLM_TIMEOUT_SEC`). `--check` recorded ok for this HEAD.
- skipped keys requiring operator action: none. Pre-existing divergence `GRAPH_COMPRESSION_EPISODIC_FALKOR_ENABLED` (local true, example false) was not touched.

## Tests run

```text
pytest services/orion-graph-compression/tests -q
56 passed

pytest services/orion-cortex-exec/tests/test_turn_latency_l1_l3.py -q -k skip_helper
6 passed, 19 deselected

python3 scripts/check_cortex_routing.py --require-base
ok (23 direct model callers, all registered)

python3 scripts/check_verb_physiology.py
ok (100 verbs)

python3 scripts/check_integration_seam.py
ok; one new exemption printed for review: exempt_families.graph.compression

python3 scripts/check_priority_one_scale.py
ok

python3 scripts/check_bus_reply_channels.py
17 prefixes resolved, 0 uncovered

python3 scripts/sync_local_env_from_example.py --check
ok for this HEAD
```

## Evals run

```text
orion-graph-compression has no eval harness. The regression is the unit test that the published envelope is a cortex verb with a non-empty reply_to. No model was called.
```

## Docker/build/smoke checks

```text
Not deployed. Live up is only from the clean primary checkout on origin/main, after merge.
```

## Review findings fixed

- Finding: mode `brain` sends the call to the chat lane and builds a chat stance, so a busy chat lane still times out into a structural sentence.
  - Fix: `execution_lane=background` and `skip_brain_reply_context=true` on the request. The verb is also in `BRAIN_REPLY_CONTEXT_SKIP_VERBS`. Caller timeout is 120s, longer than the 80s model step.
  - Evidence: `test_summarizer.py` asserts both options. `test_turn_latency_l1_l3.py` includes `graph_compression_summarize` in the skip-helper cases (6 passed).
- Finding: the routing-gate comment still named graph-compression as the live `chat.request.v1` caller.
  - Fix: the comment now says that was the kind it sent before issue #4139.
  - Evidence: `scripts/check_cortex_routing.py` comment; the gate still passes.
- Finding: the new verb files had to be in the same commit as the caller.
  - Fix: they are in commit `7e3b354110`.
  - Evidence: that commit includes the yaml, the prompt, and `test_summarizer.py`.
- Finding: Orion on PR #4624. `llm_route: quick` is an explicit override, so cortex-exec will not demote it to `quick_background`. With the gateway's lane routing on, `execution_lane: background` also sets `llm_lane: background`, and that lane drops the caller's route and admits `metacog_background` (metacog class, not fast).
  - Fix: stamp `llm_route: quick_background` and `llm_lane: chat`. The chat lane keeps a route that is in the pool table. `execution_lane` stays `background`, so the verb still runs on the background cortex worker.
  - Evidence: `resolve_llm_lane_route` keeps `quick_background` on `llm_lane=chat` and rewrites both `quick` and `quick_background` to `metacog_background` on `llm_lane=background`. `test_summarizer.py` asserts the two stamps. 58 graph-compression tests passed.
- Finding: a tick that asked cortex and stored only structural rows had no line that said so. `region_written` omitted `summary_kind`. The materialized event carries `summary_kind`, and nothing consumes that channel as an alarm.
  - Fix: `region_written` includes `summary_kind`. A tick logs `compression_summary_kinds`, and warns `compression_summaries_all_structural` when every attempted call came back structural. Budget zero does not warn.
  - Evidence: `test_worker_degraded.py`.
- Finding: `orion:graph:compression:stale` listed `orion-graph-compression` as its own producer. The service only consumes it.
  - Fix: `producer_services` is empty. The missing publisher stays issue #4623.
  - Evidence: `stale_listener.py` subscribes. No Python publisher of `CompressionStalenessMarkV1`.

## Restart required

From the clean primary checkout on `origin/main`, after merge. All three images copy `orion/` at build time. Rebuilding only graph-compression leaves the verb unknown, and every summary stays structural.

```bash
scripts/safe_docker_build.sh orion-cortex-orch up -d --build
scripts/safe_docker_build.sh orion-cortex-exec up -d --build cortex-exec-background
scripts/safe_docker_build.sh orion-graph-compression up -d --build
```

## Risks / concerns

- Severity: medium
- Concern: live path is UNVERIFIED. `compression_artifacts` is empty because nothing publishes `orion:graph:compression:stale`, so a tick may still write no row after this deploy. Filed as issue #4623.
- Concern: recalled summaries have no temporal organ. Filed as issue #4642. Needs Juniper. This PR does not emit a temporal event.
- Mitigation: after deploy, queue one stale region and check `select summary_kind, count(*) from compression_artifacts group by 1` for `llm`. Do not close issue #4139 until that row exists. Juniper merges.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4624
