## Summary

- Cortex-exec's own model hops now put a name on `options.verb`. The gateway copies that field into `llm_call_usage.verb`.
- The metacog draft uses the verb name (`log_orion_metacognition`). A hop with no verb uses the step name.
- The repair-pressure probe is `repair_pressure_probe`. A held turn still rides route `agent`. An open turn still rides `quick_turn`.
- The current-turn signal read is `current_turn_signal_probe` on route `chat`.
- The journal page pick is `journal_pageindex`.
- The ordinary verb step already sent a verb. That name now sits after the lane options, so lane metadata cannot cover it.

Fixes #4163

## Outcome moved

Empty `verb` on `holder='cortex-exec'` should fall toward zero on the routes in issue #4163. In the week to 2026-12-02 those were metacog 2,108, agent 1,646, quick_turn 124, and chat 52. The draft hop is often stored as `metacog_background` after the lane fix. That route gets a verb too.

## Current architecture

Cortex-exec is the sanctioned caller of the model gateway. The gateway writes one ledger row per call. `verb` comes only from `ChatRequestPayload.options.verb`. A missing name is stored as null.

The ordinary verb step already set that field. Four side hops did not: the metacog draft, the repair probe, the current-turn signal probe, and the journal page pick.

Cortex-exec stays a zone in the routing gate. This patch does not move those calls onto another rail. It names them.

## Architecture touched

- Service: `orion-cortex-exec`
- Seam: bus `llm.chat.request` options, read by `orion-llm-gateway` into `llm_call_usage.verb`
- No channel, schema, or env change

## Files changed

- `services/orion-cortex-exec/app/executor.py`: `gateway_call_verb` names the draft hop, the journal page pick, and the ordinary verb step
- `services/orion-cortex-exec/app/pre_turn_appraisal.py`: repair probe sends `options.verb`
- `services/orion-cortex-exec/app/current_turn_llm_signals.py`: current-turn probe sends `options.verb`
- `services/orion-cortex-exec/README.md`: where each name comes from, and the SQL to check after deploy
- `services/orion-cortex-exec/tests/test_gateway_verb_passthrough.py`: helper, blank verb on the metacog route, journal page pick
- `services/orion-cortex-exec/tests/test_system_only_llm_messages.py`: metacog route keeps the verb
- `services/orion-cortex-exec/tests/test_metacog_route_profile.py`: same
- `services/orion-cortex-exec/tests/test_metacog_two_pass_draft.py`: draft hop is `log_orion_metacognition`
- `services/orion-cortex-exec/tests/test_harness_finalize_route.py`: agent route keeps the verb
- `services/orion-cortex-exec/tests/test_pre_turn_appraisal_rpc.py`: agent and quick_turn probes name themselves
- `services/orion-cortex-exec/tests/test_current_turn_llm_signals.py`: chat probe names itself

## Schema / bus / API changes

- Added: nothing
- Removed: nothing
- Renamed: nothing
- Behavior changed: those gateway requests now include `options.verb`. The ledger column was already there.
- Compatibility notes: extra option key. A name longer than 128 characters is cut to 128, which is the column limit.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-cortex-exec/tests/test_gateway_verb_passthrough.py \
  services/orion-cortex-exec/tests/test_system_only_llm_messages.py \
  services/orion-cortex-exec/tests/test_harness_finalize_route.py \
  services/orion-cortex-exec/tests/test_metacog_route_profile.py \
  services/orion-cortex-exec/tests/test_metacog_two_pass_draft.py \
  services/orion-cortex-exec/tests/test_pre_turn_appraisal_rpc.py \
  services/orion-cortex-exec/tests/test_current_turn_llm_signals.py::test_probe_request_pins_temperature_and_token_budget \
  -q --tb=short -p no:cacheprovider
```

45 passed.

## Evals run

```text
No eval. The change is a name on a request, not a quality score.
The live check is the SQL below, after deploy. UNVERIFIED until then.
```

## Docker/build/smoke checks

```text
Not run. This worktree must not deploy. The ledger changes only after cortex-exec is rebuilt from main.
```

## Review findings fixed

- Finding: lane options were spread after `verb` on the ordinary step, so a later lane key named `verb` would wipe the name. The side hops never set the key at all.
  - Fix: `gateway_call_verb` is written after the lane spread. Each side hop sets `options.verb`.
  - Evidence: the tests assert the name on routes `metacog`, `agent`, `quick_turn`, and `chat`.

Reviewed in this session. No second reviewer was run.

## Restart required

From the clean primary checkout on `main`, after this merges:

```bash
scripts/safe_docker_build.sh orion-cortex-exec up -d --build
```

## Risks / concerns

- Severity: low
- Concern: the ledger check is UNVERIFIED until that restart. Old rows stay unnamed. The SQL counts a rolling week, so the empty counts fall as new calls replace them.
- Mitigation: the SQL below. After seven days the four routes in issue #4163 should be near zero.
- Severity: low
- Concern: other worktrees have uncommitted edits in `services/orion-cortex-exec/app/executor.py` (`chat-turn-logprobs`, `kill-dead-phi-hint-fallback`, `reachable-v2-sql-comment`, `chat-kids-story-verb`). A later merge can collide on the option dict.
- Mitigation: this patch only adds the verb key and a small helper. Re-apply the key after the lane spread if a merge drops it.
- Issues opened: none
- Issues closed: issue #4163, when this merges (`Fixes #4163`)

## How to check after deploy

```sql
select route, count(*) from llm_call_usage
where recorded_at > now() - interval '7 days'
  and holder = 'cortex-exec'
  and coalesce(verb, '') = ''
group by 1;
```

Near zero on `metacog`, `agent`, `quick_turn`, and `chat` means the side hops are named.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4620
