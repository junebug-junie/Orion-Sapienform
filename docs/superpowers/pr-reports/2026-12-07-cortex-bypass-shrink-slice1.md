# PR report: cortex bypass shrink, slice 1

## Summary

- Juniper said yes. The social-room Claude companion and the Graphiti trial script are `decided`: they stay off cortex.
- Topic foundry's model client and memory-consolidation classify now send a cortex request instead of calling the model gateway themselves.
- Each call is one verb (`topic_foundry_extract`, `memory_turn_classify`). The caller still writes the messages. Classify still reads token logprobs. Topic foundry still backs off when the GPU pool is shedding.
- Recall, mind, durable runs, and vision stay `unreviewed` on issue #4162.
- Unreviewed count: 21 to 17. The issue stays open.

## Outcome moved

Two background callers (about 4,800 gateway calls a week in the 2026-12-01 census) become traced verbs. Two files that are not Orion's cognition have a written decision. The routing gate still passes, and it prints the two new decisions for a reviewer.

## Current architecture

A file that asks a model for text either goes through cortex or has a row in `config/integration/cortex_routing.yaml`. Topic foundry and classify had their own gateway clients. The room companion runs `claude -p` as Claude. The Graphiti script is an operator trial on the gateway's HTTP door. Cortex-exec wraps a verb's prompt around the caller messages and stamps a 45-second floor on the gateway timeout unless the caller names its own.

## Architecture touched

- Routing registry: two rows decided, two rows deleted because those files no longer call a model directly.
- Two new cortex verbs, same families those services already pay for (`topic_foundry.run`, `memory.consolidation`).
- Cortex-exec: a flag so those verbs send the caller's messages unchanged, and so a caller timeout and logprob flags reach the gateway.
- Callers: topic foundry and memory classify. The boundary rescore eval uses the same classify function so it does not keep a private copy of the old call.

## Files changed

- `config/integration/cortex_routing.yaml`: decisions and deletions
- `services/orion-cortex-exec/app/executor.py`: verbatim messages, caller timeout, logprob and spark-skip flags
- `orion/cognition/verbs/memory_turn_classify.yaml`, `orion/cognition/verbs/topic_foundry_extract.yaml`: the two verbs
- `services/orion-memory-consolidation/app/classify.py`: cortex request, logprobs read from the step
- `services/orion-topic-foundry/app/services/llm_client.py`: cortex request, shed backoff still reads the gateway block
- `orion/cognition/cortex_payload_extract.py`: shared read of that gateway block
- tests and the short audit note

## Schema / bus / API changes

- Added: verbs `memory_turn_classify` and `topic_foundry_extract` on the existing cortex request channel. No new channel.
- Removed: the direct `llm.chat.request` from those two files.
- Renamed: none.
- Behavior changed: the model call now passes through cortex-orch and cortex-exec. Recall is off. Identity injection is off. The caller's messages are the model messages.
- Compatibility notes: an old cortex-exec image does not know the flag or the verbs. Ship orch, exec, and both callers together.

## Env/config changes

- Added keys: `TOPIC_FOUNDRY_CORTEX_REQUEST_CHANNEL`, `TOPIC_FOUNDRY_CORTEX_RESULT_PREFIX` (defaults `orion:cortex:request` and `orion:cortex:result`).
- Removed keys: none. `TOPIC_FOUNDRY_LLM_INTAKE_CHANNEL` and `TOPIC_FOUNDRY_LLM_REPLY_PREFIX` stay in the example so a live env does not drop them. The client does not read them.
- Renamed keys: none.
- `.env_example` updated: yes, topic foundry.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes, `--all-keys orion-topic-foundry` added the two keys. `--check` after this commit.
- skipped keys requiring operator action: none from this change. The sync reported older divergences it did not touch (for example `TOPIC_FOUNDRY_DRIFT_DAEMON`).

## Tests run

```text
python3 scripts/check_cortex_routing.py
  ok (22 direct model callers, all registered). Prints the two new decided rows.

.venv python scripts/check_verb_physiology.py
  OK (101 verbs)

.venv pytest services/orion-memory-consolidation/tests/test_classify_turn_change.py
  services/orion-memory-consolidation/tests/test_classify_route_fallback.py
  services/orion-memory-consolidation/evals/test_boundary_prompt_rescore_eval.py
  36 passed

.venv pytest services/orion-cortex-exec/tests/test_caller_messages_verbatim.py
  5 passed (the new file). Run alone: a mixed session with memory-consolidation
  steals the app package name. That is how these suites already work.

PYTHONPATH=services/orion-topic-foundry pytest
  tests/test_llm_client_cortex_request.py tests/test_llm_client_shed_backoff.py
  7 passed

.venv pytest tests/test_check_cortex_routing.py orion/cognition/tests/test_cortex_payload_extract.py
  57 passed
```

## Evals run

```text
No live eval. The boundary rescore eval now calls the same classify function.
It was not run against the live bus. The episode-distill eval still calls the
gateway itself; it is not the classify path.
```

## Docker/build/smoke checks

```text
Not run. Live up is only from clean main. The verbs are not on the running
cortex images until those images are rebuilt.
```

## Review findings fixed

- Finding: a cortex hop replaces the caller's system message and adds a guardrail, which would move classify logprobs and topic JSON.
  - Fix: `caller_messages_verbatim` sends the caller messages unchanged. Both new verbs are also on the identity-injection skip list.
  - Evidence: `test_verbatim_hop_sends_caller_messages_logprobs_and_timeout` and `test_request_json_sends_a_verbatim_cortex_verb`.
- Finding: classify scores need the gateway logprobs, which `final_text` does not carry.
  - Fix: read `steps[].result.LLMGatewayService.raw`.
  - Evidence: `test_gateway_fields_come_from_the_step_not_final_text` and the classify turn tests.
- Finding: the 8-second classify timeout used to be ignored by the gateway's 45-second floor inside exec.
  - Fix: a caller-set `gateway_read_timeout_sec` wins.
  - Evidence: `test_caller_timeout_wins_over_the_45s_floor`.
- Finding: `test_introspect_spark_uses_quick_route` fails with route `quick_background`.
  - Fix: none. It fails the same way on the executor from main. Not this change.
- Finding (Orion, round 1): temperature, max_tokens, and return_json sat in `options`, and exec read them only from the top of the context. Topic foundry's 0 and 0.2 became 0.7, classify's 24 became 512, and `return_json` never reached the gateway. The new test had put those keys at the top, so it passed anyway.
  - Fix: a verbatim hop reads those three from `options`. The test now builds the context the way orch delivers it. Other verbs still use their own token caps.
  - Evidence: `test_foundry_shaped_options_keep_temperature_json_and_token_cap` and `test_verbatim_hop_sends_caller_messages_logprobs_and_timeout`.
- Finding (Orion, round 1): `mode=brain` sent both verbs to the chat exec lane at high priority.
  - Fix: both callers set `execution_lane=background`. The two verb names are also on the background lists in orch and exec, so a forgotten option still stays off the chat lane.
  - Evidence: `test_classify_and_foundry_are_background_even_in_brain_mode` and `test_new_verbs_stamp_background_even_on_a_chat_container`.
- Finding (Orion, round 1): an error-shaped `final_text` with no gateway block could be parsed as a topic or scored as a classify answer.
  - Fix: the shared extractor drops error-shaped text and a failed exec result. Foundry records `cortex_fail:…`. Classify raises, then stores degraded.
  - Evidence: `test_error_shaped_final_text_is_not_a_gateway_answer` and `test_unknown_verb_is_a_named_failure_not_an_empty_topic`.

## Restart required

Ship these together, from clean main, after the PR merges. Orch and exec must be up before the callers, or the callers ask for verbs the running image does not have.

```bash
scripts/safe_docker_build.sh orion-cortex-orch up -d --build
scripts/safe_docker_build.sh orion-cortex-exec up -d --build
scripts/safe_docker_build.sh orion-memory-consolidation up -d --build
scripts/safe_docker_build.sh orion-topic-foundry up -d --build
```

## Risks / concerns

- Severity: medium
- Concern: classify still gives up after 8 seconds. The call now also waits on orch and exec. Whether 8 seconds is still enough is UNVERIFIED live. If it is not, more turns will be marked degraded.
- Mitigation: the gateway itself is still told to stop at 8 seconds, so it will not keep generating. Orion's 7-day baseline on `metacog_background` is already 237/3,643 calls (6.5%) over 8 seconds before this hop. A jump means the share of turns with `memory_classify_status=degraded` more than doubles that, past about 13%, on the same window after deploy. The warning `memory_classify_attempt_failed` is a container log on `orion-<node>-memory-consolidation`. The stored number is `chat_history_log.spark_meta`. Filed as issue #4645. The foundry stop-on-give-up check is issue #4646. The `llm_call_usage.verb` check is issue #4647. Text-only 0.85 scores are issue #4648. The general options hoist is issue #4649.

- Severity: low
- Concern: classify still does not name a temperature. Exec stamps 0.7 when the caller leaves it unset. Foundry's own 0 and 0.2 now pass through.
- Mitigation: logprob scores should be checked on a few live turns after deploy. Do not treat a small score shift as a routing bug until that look.

- Severity: medium
- Concern: partial deploy breaks both callers (unknown verb).
- Mitigation: the restart block above is one set. An old orch image answers with a failed result whose error names the missing verb. Classify stores degraded. Foundry returns no JSON and records `cortex_fail:…`. Neither treats that text as an answer.

- Severity: medium
- Concern: merge order. This branch and three open PRs edit the same files. PR #4624 (graph-compression summaries) edits `cortex_routing.yaml`, `families.yaml`, and `executor.py`. PR #4620 (gateway verb on usage) edits `executor.py`. PR #4618 (HTTP caller names) edits `cortex_routing.yaml` and the audit note.
- Mitigation: rebase this branch onto whichever of those three lands first. The registry edits are in different rows.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4625
