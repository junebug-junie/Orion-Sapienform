## Summary

- Cortex-exec's own model hops now put a name on `options.verb`. The gateway copies that field into `llm_call_usage.verb`.
- The metacog draft uses the verb name (`log_orion_metacognition`). A hop with no verb sends no name and stays null (no step-name fallback; Orion round 2).
- The repair-pressure probe is `repair_pressure_probe`. A held turn still rides route `agent`. An open turn still rides `quick_turn`.
- The current-turn signal read is `current_turn_signal_probe` on route `chat`.
- The journal page pick is `journal_pageindex`.
- The ordinary verb step already sent a verb. That name now sits after the lane options, so lane metadata cannot cover it.

Refs #4163. That issue closes only with the post-deploy SQL below as proof (Orion round 2).

## Outcome moved

Empty `verb` on `holder='cortex-exec'` should fall toward zero after the restart, on the routes those hops actually use. In the week to 2026-12-02 the issue named metacog 2,108, agent 1,646, quick_turn 124, and chat 52. Live on 2026-12-08 the draft is `metacog_background` (it was `metacog` until 2026-12-03). That route gets `log_orion_metacognition`. The open-turn probe stays on `quick_turn`. The held-turn probe stays on `agent`. The current-turn probe stays on `chat`.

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
- Compatibility notes: extra option key. The client cuts a name at 128 characters. That matches the gateway's `_clip(verb, 128)` and the schema's `max_length`. The `llm_call_usage.verb` column is `text` with no length check. Live on 2026-12-08: 0 of 320,428 rows are longer than 128, and the longest name is 32.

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

45 passed. After Orion round 2 (fallback removed), the same files plus all of `test_current_turn_llm_signals.py`: 98 passed.

Orion round 1, the lane-verb test:

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-cortex-exec/tests/test_gateway_verb_passthrough.py \
  -q --tb=short -p no:cacheprovider
```

4 passed.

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
  - Evidence: the tests assert the name on routes `metacog`, `agent`, `quick_turn`, and `chat`. `test_a_lane_verb_key_does_not_cover_the_step_name` puts `verb=from_lane` in the lane dict and the request still carries the step's verb.

Reviewed in this session. No second reviewer was run.

## Restart required

From the clean primary checkout on `main`, after this merges:

```bash
scripts/safe_docker_build.sh orion-cortex-exec up -d --build
```

## Risks / concerns

- Severity: low
- Concern: the ledger check is UNVERIFIED until that restart. A rolling week mixes old unnamed rows with new ones, so it cannot prove the fix.
- Mitigation: the SQL below, pinned to the latest container start time. `quick_turn` should be zero within hours. That route is only the open-turn probe.
- Severity: low
- Concern: other worktrees have uncommitted edits in `services/orion-cortex-exec/app/executor.py`.
- Mitigation: checked 2026-12-08. None of them write `options.verb`. `chat-turn-logprobs` adds a log after the option-forward loop. `kill-dead-phi-hint-fallback` edits `_fallback_metacog_draft` (around lines 1008–1063). `reachable-v2-sql-comment` drops a `gateway_error` argument and a stance-publish argument. `chat-kids-story-verb` adds `chat_kids_story` to verb allow-lists. `origin/main` adds town-verb routes and a `TownEventService` branch. `git merge-tree` against `origin/main` produced no conflict markers.
- Issues opened: issue #4643 (other holders still unnamed), issue #4644 (the ledger cannot name the cortex-exec container).
- Review, Orion round 1 on PR #4620: the acceptance SQL now includes `metacog_background` and the clean control routes, and it is pinned to the container restart. A test now puts `verb` in the lane options and checks the step name still wins. The 128-character note now names the gateway clip, not a column limit.
- Review, Orion round 2 on PR #4620 (keep-up stand-in run): the step-name fallback is gone, because step names repeat across verbs and `options.verb` is also a gateway control key. A test checks that no fixed hop name is `introspect_spark`. The post-deploy check now needs `n >= 20` per route and the image digest. The spark candidate channel has no consumer since 2026-07-28, so the `unknown` → name change reaches no store.
- Issues closed: none on merge. Issue #4163 closes with the post-deploy SQL as evidence.

## How to check after deploy

Take the latest `StartedAt` from the four cortex-exec containers (`docker inspect -f '{{.Name}} {{.State.StartedAt}}'`). Then:

```sql
select route,
       count(*) as n,
       count(*) filter (where coalesce(verb, '') = '') as unnamed
from llm_call_usage
where recorded_at > timestamptz '<latest StartedAt>'
  and holder = 'cortex-exec'
group by 1
order by unnamed desc, n desc;
```

Unnamed should be zero on `metacog_background`, `quick_turn`, and `chat`. `agent` keeps named verbs; its unnamed count should fall by the held-turn probes. `quick`, `quick_embodied`, `judge`, and `quick_background` are the controls: they are already zero and must stay zero.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4620
