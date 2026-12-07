## Summary

- Added `gateway_call_verb()` and applied it on every cortex-exec → LLM gateway bus hop that was still unnamed in `llm_call_usage` (issue #4163).
- Verb-step `LLMGatewayService` hops now set `options.verb` after lane metadata so it cannot be overwritten; MetacogDraft, journal page-index select, repair-pressure probes, and current-turn signal probes each carry a stable label.
- Regression tests assert `options.verb` on the main executor path and side calls; README documents the post-deploy SQL check from the issue.

Fixes #4163

## Outcome moved

`llm_call_usage` rows with `holder=cortex-exec` and empty `verb` on `metacog_background`, `agent` (repair probes), and `quick_turn` should drop to near zero within a week after deploy.

## Current architecture

Most verb-step gateway calls already forwarded `options.verb`, but cortex-exec side hops (MetacogDraft on `metacog_background`, repair-pressure logprob probes on `quick_turn`/`agent`, current-turn disclosure read, journal page-index LLM select) omitted it. The gateway recorded them with route only (~4.4k/week unnamed, 2026-12-02 audit).

## Architecture touched

- `services/orion-cortex-exec/app/executor.py`: `gateway_call_verb()`; verb on MetacogDraft, journal page-index, and `LLMGatewayService` hops.
- `services/orion-cortex-exec/app/pre_turn_appraisal.py`: `repair_pressure_probe` on probe options.
- `services/orion-cortex-exec/app/current_turn_llm_signals.py`: `current_turn_signal_probe` on probe options.
- Tests under `services/orion-cortex-exec/tests/`.

## Files changed

- `services/orion-cortex-exec/app/executor.py`: shared verb label helper and pass-through on all executor gateway payloads.
- `services/orion-cortex-exec/app/pre_turn_appraisal.py`: probe verb for the token ledger.
- `services/orion-cortex-exec/app/current_turn_llm_signals.py`: probe verb for the token ledger.
- `services/orion-cortex-exec/README.md`: tracing contract and post-deploy SQL (#4163).
- `services/orion-cortex-exec/tests/test_gateway_verb_passthrough.py`: regression for helper, blank-verb fallback, journal page-index.
- `services/orion-cortex-exec/tests/test_*.py`: assertions on existing harness/metacog/probe tests.

## Schema / bus / API changes

- None. `ChatRequestPayload.options.verb` was already the contract; callers now populate it consistently.

## Env/config changes

- None.

## Tests run

```bash
# In orion-athena-cortex-exec container (after copying worktree files):
python -m pytest tests/test_gateway_verb_passthrough.py tests/test_metacog_route_profile.py \
  tests/test_harness_finalize_route.py tests/test_system_only_llm_messages.py -q
# 20 passed
```

Async tests in `test_pre_turn_appraisal_rpc.py` / `test_current_turn_llm_signals.py` need `pytest-asyncio` in the runtime image (not installed on the live cortex-exec container used here); they were updated but not re-run in that environment.

## Review findings fixed

- N/A (focused change; no separate review subagent run this session).

## Risks

- Live verification of SQL counts is **UNVERIFIED** until cortex-exec is redeployed and the issue query is re-run after seven days.
- Issues: closes **#4163**.

## Deploy / restart

From clean primary `main` after merge (Juniper deploy):

```bash
scripts/safe_docker_build.sh cortex-exec up -d --build
```

Post-deploy check:

```sql
select route, count(*) from llm_call_usage
where recorded_at > now() - interval '7 days'
  and holder = 'cortex-exec'
  and coalesce(verb, '') = ''
group by 1;
```

## Status

DONE_WITH_CONCERNS