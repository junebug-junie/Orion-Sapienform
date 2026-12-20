## Why this exists

Half of Orion Prime's thought calls on the chat worker fail with an HTTP 502 error and force expensive retries, even though the model finished writing the full thought. The Qwen model running on Strata (`circe-worker-chat`) stops cleanly at the end of a valid JSON reply while leaving off only the final closing brace `}`. Because the gateway's Strata JSON checker (`services/orion-llm-gateway/app/strata_structured.py`) rejects that reply, it runs a full corrective retry that hits the same ~50% missing-brace failure again and turns a finished answer into a 502.

## The broader arc

No broader arc found. Searched `docs/superpowers/specs/` for `strata` and checked earlier Strata PR reports under `docs/superpowers/pr-reports/`; this is an operational reliability fix for Strata's prompt-and-validate structured output path.

## What came before

- PR #3355 moved Strata's prompt-and-validate JSON check into the gateway (`services/orion-llm-gateway/app/strata_structured.py`), added exact repair for single-quoted Python dicts, added one corrective retry, and began logging rejected raw replies (`strata_json_rejected`); this change adds a second strictly bounded exact repair to that same checker.
- PR #3620 stopped echoing back a bare `{` reply during the corrective retry so the model would not copy it; this change fixes the opposite end of the JSON object where the model finishes every field and omits only the closing `}`.
- PR #5548 ran live verification of Stage D agenda answers on `route=prime`, surfaced the ~50% `upstream_http_5xx` / `strata_json_rejected` rate on `circe-worker-chat`, and filed issue #5560 to diagnose and fix it.

## Related tickets

- About half of `route=prime` calls on `circe-worker-chat` fail with `upstream_http_5xx` (`strata_json_rejected`, `Expecting ',' delimiter`) because the model drops the final `}` after finishing its JSON object, issue #5560. (Kept open until 24 hours of live traffic after deploy confirms the failure rate drops; not closed with a Fixes keyword.)
- Non-streaming HTTP OpenAI passthrough calls (`/v1/chat/completions`, used by `route=operator` evals) forward `response_format` directly to Strata and bypass `strata_structured.py` takeover and repair, issue #5580.
- Prime's `parse_answer()` in `orion/prime/thought.py` treats an omitted `"move"` or `"concerns"` key identically to explicit `"move": null` / `"concerns": []`, so a shallow early-stopped reply would be silently accepted as a deliberate no-move thought, issue #5588.
- Structured-output repair outcomes (`strata_json_repaired`) live only in gateway logs and transient response diagnostics rather than Postgres `llm_call_usage`, so clean vs repaired `served` calls are lost on container restart, issue #5589.

## What this changes

When a Strata worker finishes a bus-RPC JSON reply normally (`finish_reason == "stop"`) and drops only the final root `}` on an otherwise complete, valid JSON object, the gateway repairs it on the first attempt instead of burning a second full ~13k-token prompt or returning HTTP 502. When the caller declared a `json_schema` with `required` keys, the repair refuses any object missing a required key so shallow early-stopped replies still trigger a retry instead of being silently closed. Every repair logs `strata_json_recovered ... repaired=missing_closing_brace finish_reason=stop raw_len=... key_count=... keys=...` (`raw_len` is `len(content)` before extraction) and records `strata_json_repaired`, `strata_json_attempts`, and `strata_json_key_count` in `structured_output_diagnostics`. Live 24-hour failure reduction on `route=prime` is `UNVERIFIED` until `orion-llm-gateway` is rebuilt and restarted from `main`.

## What this does not do

- This does not repair replies that hit the token cap (`finish_reason == "length"`), have no `finish_reason`, have an unclosed string or nested `{`/`[`, contain duplicate keys or `NaN`/`Infinity`, or have trailing prose after an unclosed object.
- This does not change the HTTP OpenAI passthrough path (`services/orion-llm-gateway/app/passthrough_proxy.py`, `route=operator`), which is tracked separately in issue #5580.
- This does not change Strata server settings, model weights, or prompt templates on `circe-worker-chat`.

## Summary

- Diagnosed issue #5560 from live 72-hour `llm_call_usage` data (93 `upstream_http_5xx` vs 85 `served` on `route=prime` via `circe-worker-chat`; 14-day daily 5xx rate 30%-65%; served avg 326.4 tokens, max 741 tokens vs `PRIME_MAX_TOKENS=1800`), live `/props` and Strata defaults (`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`, Strata 0.1.52 / image `strata:0.2.7-cuda12`, no stop sequences clipping `}`), and captured raw failures from issue #5560 and `/tmp/replica-disagreement-eval-live.json`: the model ends cleanly with `finish_reason="stop"` after completing every JSON field while omitting only the final root `}`.
- Added `_missing_closing_brace_text()` in `services/orion-llm-gateway/app/strata_structured.py`, strictly gated on `finish_reason == "stop"`, `json.JSONDecodeError` at exact EOF expecting `,` or `}`, a single-pass structural scan verifying balanced strings/escapes/nested `{}`/`[]` with exact `depth == 1` (`stack == ["{"]`, never closing early), and strict re-parsing of `extracted + "}"` into a non-empty JSON object with no duplicate keys, `NaN`, or overflow floats.
- Updated `corrective_messages()` to remind the model to close every `{` and `[` with `}` and `]` when a real multi-depth or malformed reply triggers the retry.
- Extended `strata_json_recovered` and `strata_json_rejected` logs in `services/orion-llm-gateway/app/llm_backend.py` with `finish_reason` and `raw_len`, and recorded `strata_json_attempts` and `strata_json_repaired` in `structured_output_diagnostics`.
- Added 35 unit and fake-Strata end-to-end regression tests in `services/orion-llm-gateway/tests/test_strata_structured.py` covering anonymized `route=prime`, `route=operator`, and `route=agent` shapes, `json_schema` `required`-key gating, `key_count`/`keys` logging, plus negative cases (`finish_reason="length"`, `None`, deeper nesting, bare quotes, duplicate keys, `NaN`, float overflow, trailing prose, and second root object).
- Filed follow-up issue #5580 for non-streaming `http_openai` Strata passthrough (`passthrough_proxy.py` / `route=operator`).

## Outcome moved

- Failure mode improved: eliminates single-missing-closing-brace `upstream_http_5xx` / `strata_json_rejected` failures and wasted full-prompt retries on bus-RPC Strata structured-output routes (`route=prime`, `route=prime_starved`, `route=agent`, `route=chat`, `route=judge`).
- Live 24-hour reduction: `UNVERIFIED` until `orion-llm-gateway` is rebuilt and restarted from clean `main`.

## Current architecture

- Service: `orion-llm-gateway`
- Entry points: `_execute_openai_chat()` in `services/orion-llm-gateway/app/llm_backend.py` calling `strata_structured.take_over()`, `strata_structured.check()`, `strata_structured.corrective_messages()`, and `strata_structured.with_content()`.
- Config path: no env keys added or changed; uses existing `backend == "strata"` route grants from `config/gpu_pool.yaml`.
- Bus channels: unchanged (`orion:exec:request:LLMGatewayService`, `reply_to`, `orion:llm:call:usage`).
- Schema registry entries: unchanged.
- Docker compose path: `services/orion-llm-gateway/docker-compose.yml` (unchanged).
- Tests: `services/orion-llm-gateway/tests/` (728 baseline passed; 763 passed after adding 35 cases in `test_strata_structured.py`).
- Evals: `services/orion-llm-gateway/evals/` (6 passed).
- Current gap: `strata_structured.check()` only repaired Python-literal single-quoted dicts (`_SINGLE_QUOTE_SIGNATURE`), so replies ending with `finish_reason="stop"` missing only the final `}` failed strict parsing, triggered a ~13k-token retry (whose prompt did not mention closing braces), and failed again ~50% of the time with HTTP 502.

## Architecture touched

- `services/orion-llm-gateway/app/strata_structured.py` (exact missing-closing-brace repair + brace-closing reminder in `corrective_messages`)
- `services/orion-llm-gateway/app/llm_backend.py` (recovery/rejection log fields `finish_reason` and `raw_len` + `structured_output_diagnostics` repair/attempt counters)
- `services/orion-llm-gateway/README.md` (documented the new repair and diagnostic fields)
- `services/orion-llm-gateway/tests/test_strata_structured.py` (positive and negative regression coverage)

## Files changed

- `services/orion-llm-gateway/app/strata_structured.py`: added `_missing_closing_brace_text()`, wired it into `check()` strictly when `finish_reason == "stop"`, updated `Verdict.repaired` comment/docstring, and added brace/bracket closing guidance to `corrective_messages()`.
- `services/orion-llm-gateway/app/llm_backend.py`: added `finish_reason` and `raw_len` to `strata_json_recovered` and `strata_json_rejected` logs, and recorded `strata_json_attempts` and `strata_json_repaired` in `structured_diag`.
- `services/orion-llm-gateway/tests/test_strata_structured.py`: added 33 unit and fake-Strata end-to-end tests for missing closing brace repairs, strict rejection boundaries, log lines, and diagnostics.
- `services/orion-llm-gateway/README.md`: documented `missing_closing_brace` repair, updated log fields, and `structured_output_diagnostics` fields.
- `docs/superpowers/pr-reports/2026-12-20-strata-json-closing-brace-pr.md`: this PR report.

## Schema / bus / API changes

- Added: optional diagnostic keys `strata_json_attempts` and `strata_json_repaired` inside `structured_output_diagnostics` on served Strata structured-output calls.
- Removed: none.
- Renamed: none.
- Behavior changed: complete non-empty JSON objects returned by a Strata worker with `finish_reason == "stop"` missing only the final root `}` are repaired canonically on attempt 0 instead of triggering retry/502.
- Compatibility notes: backward-compatible; callers still receive canonical JSON text in `choices[0].message.content`, and rejected replies keep the exact `upstream_http_5xx` / `http_502` failure shape.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: yes (`python3 scripts/sync_local_env_from_example.py --check` exited 0; 0 keys added or changed by this branch)
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest services/orion-llm-gateway/tests/test_strata_structured.py -q
-> 77 passed, 1 warning in 2.31s

/mnt/scripts/Orion-Sapienform/.venv/bin/pytest services/orion-llm-gateway/tests -q
-> 763 passed, 2 warnings in 13.82s

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_cortex_routing.py
-> check_cortex_routing: ok (24 direct model callers, all registered; merge base 803cbaa327)

python3 scripts/sync_local_env_from_example.py --check
-> exit 0 (Keys this branch added or changed in .env_example: 0 in 0 services; ok recorded for HEAD)

/usr/bin/git diff --check
-> exit 0
```

## Evals run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest services/orion-llm-gateway/evals -q
-> 6 passed in 0.05s
```

## Docker/build/smoke checks

```text
Not run (container build/restart is intentionally left to Juniper from clean main after merge).
Live 24-hour verification of route=prime upstream_http_5xx reduction and strata_json_recovered counts is UNVERIFIED until deploy.
Note: live `orion-llm-gateway` restarted ~20:35 UTC on 2026-12-20, so current container stdout only had 1 route=prime call (served cleanly); pre-restart 72h and 14-day failure rates were verified from Postgres `llm_call_usage` and `/tmp/replica-disagreement-eval-live.json`.
```

## Review findings fixed

- Finding: In `_missing_closing_brace_text()`, `json.dumps(value, ..., allow_nan=False)` ran outside the `try ... except (ValueError, TypeError):` block, so a missing-brace payload containing an overflowing float literal (e.g. `{"a": 1e309`) would pass `json.loads` as `inf` and raise an uncaught `ValueError` (turning a bad model reply into a `gateway_exception`).
  - Fix: Moved `json.dumps(...)` inside the `try ... except (ValueError, TypeError):` block in `services/orion-llm-gateway/app/strata_structured.py`.
  - Evidence: Added `'{"a": 1e309'` to `test_malformed_or_multi_depth_payloads_are_never_repaired` in `services/orion-llm-gateway/tests/test_strata_structured.py`; 761 passed.
- Finding: `git diff --check` flagged a trailing blank line at EOF in `services/orion-llm-gateway/tests/test_strata_structured.py`.
  - Fix: Removed the extra blank line at EOF.
  - Evidence: `/usr/bin/git diff --check` exited 0.
- Finding: Test parametrization helper in `test_missing_closing_brace_repaired_only_when_complete_stop` checked `raw.rstrip().endswith("}")` to infer `expected_repaired`, which misclassified nested objects ending with an inner `}` (`_AGENT_REFLECT_MISSING_BRACE`).
  - Fix: Parameterized `expected_repaired` explicitly per test case.
  - Evidence: All 75 tests in `services/orion-llm-gateway/tests/test_strata_structured.py` passed.

## Restart required

Run from the clean primary `main` checkout after merging this PR:

```bash
cd /mnt/scripts/Orion-Sapienform && git pull --ff-only && scripts/safe_docker_build.sh orion-llm-gateway build && scripts/safe_docker_build.sh orion-llm-gateway up -d
```

Post-deploy live verification commands (to confirm before closing issue #5560):

```bash
docker logs --since 24h orion-llm-gateway 2>&1 | grep -E "strata_json_(recovered|rejected)" | tail -n 40
/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/orion_sql_read.py "SELECT route, outcome, COUNT(*) FROM llm_call_usage WHERE created_at > now() - interval '24 hours' AND route IN ('prime','prime_starved','agent','chat','judge') GROUP BY 1,2 ORDER BY 1,3 DESC;"
```

## Risks / concerns

- Severity: Medium
- Concern: If a Strata model emits EOS (`finish_reason == "stop"`) early after completing only a subset of fields (e.g. `{"reading": "..."` without `concerns` or `move`) on a caller that sends `return_json=True` / `{"type": "json_object"}` without a `json_schema` `required` list, `_missing_closing_brace_text()` would close the shallow object. As Orion flagged in review of PR #5582, `orion/prime/thought.py:parse_answer()` uses `parsed.get("move")` and `parsed.get("concerns")` and treats missing keys as explicit `move=None` / `concerns=[]`, making a shallow early-stop reply silent where a 502 was legible.
- Mitigation: (1) Added `key_count=` and sorted top-level `keys=` to every `strata_json_recovered` log line so any shallow repair is immediately inspectable; (2) enforced `json_schema` `required` keys inside `_missing_closing_brace_text()` whenever a caller declares them; (3) filed bug issue #5588 for `orion/prime/thought.py:parse_answer()` to distinguish omitted keys from explicit `move=null`/`concerns=[]` (and optionally send a `required` schema).
- Severity: Medium
- Concern: Non-streaming `POST /v1/chat/completions` passthrough (`route=operator`, `http_openai`) still sends `response_format` directly to Strata and will continue seeing the same ~44% 502 rate on `--json-object` evals until handled in `passthrough_proxy.py`.
- Mitigation: Tracked in newly opened follow-up issue #5580.
- Severity: Low
- Concern: Repair telemetry (`strata_json_repaired`, `strata_json_attempts`) lives only in gateway logs and transient response diagnostics, not in Postgres `llm_call_usage`, so clean vs repaired `served` splits are lost across container restarts.
- Mitigation: Tracked in newly opened follow-up issue #5589.
- Issues opened: issue #5580 (non-streaming `http_openai` Strata passthrough), issue #5588 (`parse_answer()` omitted `move`/`concerns` handling), issue #5589 (persist structured repair status on `llm_call_usage`).
- Issues closed: none (issue #5560 kept open pending 24h live post-deploy verification).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5582
