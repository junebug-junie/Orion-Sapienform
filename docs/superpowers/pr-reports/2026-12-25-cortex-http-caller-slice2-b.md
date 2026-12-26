# PR report: HTTP caller header and collision guard (slice 2B)

## Why this exists

The model gateway could not tell which program sent an HTTP call. FCC chat now names itself `fcc`. A caller may not take a real service's name such as `orion-mind`.

## The broader arc

Issue #4260 asked the gateway to record which program sent an HTTP model call. Issue #4641 asked whether those names stay free or get registered. Juniper accepted free names plus one collision guard.

## What came before

PR #4618 added `X-Orion-Caller` on the OpenAI and Anthropic doors. No live FCC client sent it. This slice wires FCC and refuses a name that matches a bus holder.

## Related tickets

The gateway did not record which program sent an HTTP model call: issue #4260. Caller names were not registered, so a suffix like `orion-mind` could look like Orion's mind: issue #4641. AI Town still omits the header: issue #4616.

## What this changes

FCC and harness chat send `X-Orion-Caller: fcc` on the Anthropic door. The gateway refuses a caller name that matches a real service, in any spelling, and logs the refusal. Heat and physiology reports treat `http:anthropic/fcc` as harness. Live proof after merge and rebuild is UNVERIFIED.

## What this does not do

Names stay free. There is no allowlist. AI Town still omits the header. No second API key. Issue #4260 stays open because unnamed HTTP is still a large remainder. Nothing is deployed.

## Summary

- Stable caller name: `fcc`.
- Spawn env, warm relay, and FCC transport all stamp it.
- `holder_for` refuses a service's name with HTTP 400: with or without `orion-`, any case, `_` for `-`, and with a dotted part (`orion-hub.retro_watch`). `fcc` and `ai-town`, in exactly that spelling, are the two exceptions: `FCC` is refused.
- Each refusal logs `passthrough_caller_refused door=... caller=... route=... corr=...`.
- The list is `services/orion-llm-gateway/app/caller_names.py`. A static gate compares it with `services/`, the `SERVICE_NAME` templates, `orion/bus/channels.yaml` and source names in code on every pull request.
- Reports keep matching bare `http:anthropic` and also match `http:anthropic/fcc`. The physiology report words the named row `harness turns (fcc)`, so the two rows read apart.
- Both reports also read `http:openai/ai-town` as AI Town, ahead of the day AI Town sends its name (issue #4616).

## Outcome moved

Anthropic-door FCC chat can show up as `http:anthropic/fcc` instead of the shared door label. A script cannot record itself as `orion-mind`.

## Current architecture

HTTP doors stored `http:openai` or `http:anthropic` unless the client sent `X-Orion-Caller`. FCC rebuilt upstream requests and dropped custom headers except the correlation id. Heat and physiology maps keyed only on the bare door labels.

## Architecture touched

- Harness spawn and warm relay
- FCC messages transport
- Gateway `holder_for` and both HTTP doors
- Heat archaeology and physiology holder labels

## Files changed

- `orion/harness/fcc_motor.py`, `orion/harness/fcc_warm_relay.py`
- `services/orion-fcc/orion_fcc_messages_transport.py`
- `services/orion-llm-gateway/app/caller_names.py` (new), `app/passthrough_proxy.py` and both doors
- `tests/test_caller_names_cover_services.py` (new), `.github/workflows/orion-static-gates.yml`
- `orion/physiology/heat_archaeology.py`, `services/orion-durable-runs/app/physiology_report.py`
- tests and READMEs

## Schema / bus / API changes

- Added: collision refuse on `X-Orion-Caller`, with one log line per refusal
- Removed: none
- Renamed: none
- Behavior changed: FCC chat is named `fcc`; colliding names get HTTP 400
- Compatibility notes: unnamed calls stay on the door label

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
services/orion-llm-gateway/tests/test_caller_holder_collision.py
services/orion-llm-gateway/tests/test_openai_passthrough.py
services/orion-llm-gateway/tests/test_anthropic_passthrough.py
services/orion-llm-gateway/tests/test_operator_holder_header.py
  72 passed
  break-the-code: drop the collision raise; four holder_for tests failed; restore passed

orion/harness/tests/test_call_usage_harness.py
orion/harness/tests/test_gpu_lease_transport.py
orion/harness/tests/test_fcc_warm_pool.py::test_relay_streams_sse_and_strips_client_lease
  passed; relay stamps x-orion-caller: fcc

orion/physiology/tests/test_heat_archaeology.py::test_holder_groups
  passed

FCC correlation/caller probe
  Not runnable on this host (FCC package `api` is not installed). CI ran it on aeb5f0203b:
  workflow "orion-fcc transport tests", job transport, run 51865236605: Ran 33 tests, OK.
  test_streamed_turn_forwards_its_id and test_non_streamed_turn_forwards_its_id assert the name.

After Orion's first review:
  services/orion-llm-gateway/tests, full folder, and tests/test_caller_names_cover_services.py: passed
  break-the-code: remove the log line -> both door tests fail; drop one service from the list ->
  the cover test fails; drop the dotted-part rule or the orion- rule -> both test files fail

After Orion's second message:
  services/orion-llm-gateway/tests 826 passed; tests/test_caller_names_cover_services.py 6 passed
  orion/physiology/tests and orion/introspect/tests 737 passed
  services/orion-durable-runs/tests/test_physiology_report.py 42 passed, 1 skipped
  break-the-code: fold case for the two door callers again -> FCC, Fcc and AI-Town tests fail;
  drop http:openai/ai-town from either map -> that map's test fails
```

## Evals run

```text
None. This is identity plumbing, not a quality eval.
```

## Docker/build/smoke checks

```text
Not run. Live holder rows UNVERIFIED. No deploy.
```

## Review findings fixed

- Finding: refuse list missed live holders such as `orion-topic-foundry` and `orion-recall`.
  - Fix: expand `BUS_HOLDER_NAMES` from service defaults plus known aliases; test those names.
  - Evidence: collision tests passed.
- Finding: heat and physiology maps would stop labeling harness after FCC starts sending the header.
  - Fix: add `http:anthropic/fcc` beside the bare door label.
  - Evidence: `test_holder_groups` and `holder_label('http:anthropic/fcc')`.
- Finding: FCC hop stamp was untested.
  - Fix: extend the FCC probe to assert `X-Orion-Caller: fcc`. The host cannot run it; CI did.
  - Evidence: run 51865236605.
- Finding (Orion's review and a second code review): organ names were open in their other spelling, with a dotted part, with `_`, and for services missing from the list. Refusals were not logged.
  - Fix: one stem per service in `caller_names.py`, a static gate over the repo, one log line per refusal.
  - Evidence: the tests above.
- Finding (Orion's second message): `FCC` passed the guard, was stored as sent, and missed both report maps.
  - Fix: only the exact names `fcc` and `ai-town` are exempt. Any other spelling gets HTTP 400 and a log line. Case is still kept on store, as decided on issue #4641.
  - Evidence: `test_holder_for_refuses_a_bus_holder_name[FCC]`.
- Finding (Orion's second message): `http:openai/ai-town` missed both report maps.
  - Fix: added to both maps now.
  - Evidence: `test_holder_groups`, `test_named_http_callers_stay_visible_in_the_words`.
- Finding (third code review): the restart list left out `orion-hub`, which serves the heat tool.
  - Fix: added, with its order.
  - Evidence: `services/orion-hub/scripts/power_attribution_introspect_listener.py`.

## Restart required

```bash
# After Juniper merges. Not run in this session.
# Rebuild orion-hub first or together with the rest: it serves the heat tool, and its old map would show
# http:anthropic/fcc as a group beside harness once calls are named.
# Then orion-llm-gateway, orion-harness-governor, orion-fcc, in any order: today's gateway already stores the name.
# orion-durable-runs only for the words "harness turns (fcc)"; until then its report prints http:anthropic/fcc.
```

## Risks / concerns

- Severity: medium
- Concern: live named holders are UNVERIFIED until rebuild. Issue #4260 stays open.
- `fcc` is not protected, and names are self-reported. A borrowed `fcc` counts as harness load, as an unnamed call on that door already does. The raw holder stays in both stores.
- Bare `http:anthropic` still counts as harness. In the 7 days to 2026-12-26, 4,027 of those calls carried no turn id, all on operator test routes (about 4% of the held hours). After the rebuild they are what the bare label mostly holds.
- One more reader must be widened and deployed before AI Town sends its name: `TOWN_NPC_LEASE` in `services/orion-prediction/app/family_c.py` still matches only bare `http:openai`. Its order is in issue #4616, which is closed as parked.
- Bare `http:openai` reads as AI Town but also holds other unnamed calls: 788 of 3,784 calls in the 7 days to 2026-12-26 were not on the town's route (`quick_background`), nearly all on operator routes. This was so before this PR.
- Mitigation: keep unnamed door labels; do not invent an AI Town API key.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5968
