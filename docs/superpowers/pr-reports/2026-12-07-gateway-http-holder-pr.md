# PR report: HTTP caller name on the model gateway

Fixes #4260.

## Summary

- Juniper chose a header, not one API key per caller (ref: issue #4260, 2026-12-07).
- `POST /v1/chat/completions` and `POST /v1/messages` read `X-Orion-Caller`.
- A valid name is stored in `llm_call_usage.holder` and on the GPU-pool lease as `<door>/<name>` (`http:openai/ai-town`).
- No header, or a name that does not match, keeps the door label `http:openai` or `http:anthropic`.
- `X-Orion-Operator-Holder` still wins on an operator work class when it is the `operator:<name>` shape.
- AI Town is not wired in this PR. Its HTTP client is in the upstream clone. Follow-up: issue #4616.

## Outcome moved

A program that sends `X-Orion-Caller` shows up under its own holder. A program that does not send it still shares the door row, same as before this patch.

## Current architecture

Bus calls already set `holder` from the caller's `source.name`. HTTP calls used a fixed door label. The only override was `X-Orion-Operator-Holder`, and only for operator evals on operator work classes. Cortex-exec's admission cue skips any holder matching `http:%`, so those HTTP calls are not counted as Orion's own waits.

## Architecture touched

- Service: orion-llm-gateway HTTP passthrough (`holder_for` in `app/passthrough_proxy.py`). Both doors already call it.
- Contract: `LlmCallUsageV1.holder` comment; cortex routing registry comment and the gate's docstring.
- No new bus channel, env key, or column.

## Files changed

- `services/orion-llm-gateway/app/passthrough_proxy.py`: resolve `X-Orion-Caller` onto the door label; operator header still wins when accepted.
- `services/orion-llm-gateway/app/pool_placement.py`: door-label comment. The `http:` prefix is required.
- `services/orion-llm-gateway/app/openai_passthrough.py`: docstring only. The door already calls `holder_for`.
- `services/orion-llm-gateway/tests/test_operator_holder_header.py`: name shape, fallback, operator-wins.
- `services/orion-llm-gateway/tests/test_openai_passthrough.py`: header reaches the OpenAI lease holder.
- `services/orion-llm-gateway/tests/test_anthropic_passthrough.py`: header reaches the Anthropic lease holder.
- `services/orion-llm-gateway/README.md`: header contract for scripts.
- `services/orion-ai-town/README.md`: AI Town must send `X-Orion-Caller: ai-town`; the wire script cannot do that.
- `config/integration/cortex_routing.yaml`: decision comment, ref issue #4260.
- `scripts/check_cortex_routing.py`: docstring matches the new holder rule.
- `docs/reports/2026-12-01-cortex-routing-audit.md`: the 2026-12-01 table stays a snapshot; the decision is recorded on it.
- `orion/schemas/llm_call_usage.py`: holder field comment.
- `docs/superpowers/pr-reports/2026-12-07-gateway-http-holder-pr.md`: this report.

## Schema / bus / API changes

- Added: request header `X-Orion-Caller` on the two HTTP model doors. Not a new column.
- Removed: none.
- Renamed: none.
- Behavior changed: when the header matches `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`, holder becomes `<door>/<name>`. Otherwise the door label. Operator header still replaces both when it is accepted.
- Compatibility notes: unnamed traffic is unchanged. Named holders still start with `http:`, so the admission cue (`holder NOT LIKE 'http:%'`) and temporal-self `gpu_wait` still skip them. `POST /v1/embeddings` does not use this holder.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  services/orion-llm-gateway/tests/test_operator_holder_header.py \
  services/orion-llm-gateway/tests/test_openai_passthrough.py \
  services/orion-llm-gateway/tests/test_anthropic_passthrough.py -q
61 passed (then 23 passed on the holder file after one more case)

python3 scripts/check_cortex_routing.py
check_cortex_routing: ok (24 direct model callers, all registered; merge base 0035c68174)
```

## Evals run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  services/orion-llm-gateway/evals/test_call_usage_eval.py \
  services/orion-llm-gateway/evals/test_inference_outcome_eval.py -q
6 passed

The live ledger eval (run_call_usage_eval.py) reads llm_call_usage from Postgres and does not
check holder. Not run. Live rows are UNVERIFIED until the gateway is restarted and a client
sends the header.
```

## Docker/build/smoke checks

```text
Not run. No compose or env change. The running gateway keeps the old door labels until it is rebuilt.
```

## Review findings fixed

- Finding: a valid `X-Orion-Operator-Holder` on Orion's own route (not an operator work class) must not hide `X-Orion-Caller`.
  - Fix: operator header is applied only when the route's work class accepts it; otherwise the caller header is read.
  - Evidence: `test_operator_header_on_orion_route_does_not_hide_caller` passed.
- Finding: a named holder must stay in the `http:` family or the admission cue would count HTTP traffic as Orion's own wait.
  - Fix: store `<door>/<name>`, never a bare caller name.
  - Evidence: unit cases expect `http:openai/ai-town` and `http:anthropic/my-script`.

## Restart required

From the clean primary checkout, on `main`, after this merges:

```bash
scripts/safe_docker_build.sh orion-llm-gateway up -d --build
```

## Risks / concerns

- Severity: low until a client sends the header. After that, medium for three exact-match readers.
- Concern: AI Town, operator scripts, and embeddings still do not send `X-Orion-Caller`. Live `holder` stays the door label. Issue #4616.
- Concern: when a client does send it, these exact matches stop seeing that traffic as the bare door label: `TOWN_NPC_LEASE` in `services/orion-prediction/app/family_c.py`, `HOLDER_LABELS` in `orion/physiology/heat_archaeology.py`, `HOLDER_WORDS` in `services/orion-durable-runs/app/physiology_report.py`. Update them in the same change that wires the first real client. Issue #4616.
- Mitigation: this PR does not change any call that omits the header. The header can be spoofed by any client that can reach the door. That was the accepted trade against one API key per caller.
- Collision: no open PR owns `services/orion-llm-gateway` passthrough holder resolution. Graphify community overlap on open PRs was shared config and docs, not this door.
- Issues opened: issue #4616. Issues closed: none (this PR says `Fixes #4260`).

## PR link

(filled after `gh pr create`)
