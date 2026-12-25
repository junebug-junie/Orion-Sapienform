# PR report: HTTP caller header and collision guard (slice 2B)

## Why this exists

The model gateway could not tell which program sent an HTTP call. FCC chat now names itself `fcc`. A caller may not take a real bus holder name such as `orion-mind`.

## The broader arc

Issue #4260 asked the gateway to record which program sent an HTTP model call. Issue #4641 asked whether those names stay free or get registered. Juniper accepted free names plus one collision guard.

## What came before

PR #4618 added `X-Orion-Caller` on the OpenAI and Anthropic doors. No live FCC client sent it. This slice wires FCC and refuses a name that matches a bus holder.

## Related tickets

The gateway did not record which program sent an HTTP model call: issue #4260. Caller names were not registered, so a suffix like `orion-mind` could look like Orion's mind: issue #4641. AI Town still omits the header: issue #4616.

## What this changes

FCC and harness chat send `X-Orion-Caller: fcc` on the Anthropic door. The gateway refuses a caller name that matches a real bus or service holder. Heat and physiology reports treat `http:anthropic/fcc` as harness. Live proof after merge and rebuild is UNVERIFIED.

## What this does not do

Names stay free. There is no allowlist. AI Town still omits the header. No second API key. Issue #4260 stays open because unnamed HTTP is still a large remainder. Nothing is deployed.

## Summary

- Stable caller name: `fcc`.
- Spawn env, warm relay, and FCC transport all stamp it.
- `holder_for` refuses a colliding bus holder with HTTP 400.
- Reports keep matching bare `http:anthropic` and also match `http:anthropic/fcc`.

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
- `services/orion-llm-gateway/app/passthrough_proxy.py` and both doors
- `orion/physiology/heat_archaeology.py`, `services/orion-durable-runs/app/physiology_report.py`
- tests and READMEs

## Schema / bus / API changes

- Added: collision refuse on `X-Orion-Caller`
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
  UNVERIFIED on this host (FCC package `api` is not installed). CI job orion-fcc-tests runs it.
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
  - Fix: extend the FCC probe to assert `X-Orion-Caller: fcc`. Host run remains UNVERIFIED.
  - Evidence: probe updated; host cannot import FCC `api`.

## Restart required

```bash
# After Juniper merges. Not run in this session.
# Rebuild orion-llm-gateway, orion-harness-governor, orion-fcc.
```

## Risks / concerns

- Severity: medium
- Concern: live named holders are UNVERIFIED until rebuild. The refuse list is a static set, not a live census. Issue #4260 stays open.
- Mitigation: keep unnamed door labels; do not invent an AI Town API key.

## PR link

(draft; filled after open)
