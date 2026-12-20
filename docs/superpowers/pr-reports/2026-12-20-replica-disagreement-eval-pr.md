## Why this exists

Every visible answer from the curiosity replica to Prime has been `support`, with zero `challenge` or `refuse` answers so far, so we did not know whether the replica was structurally unable to disagree with Prime or had simply received reasonable questions. This change adds a fixed 16-question disagreement eval and deterministic unit tests against the real curiosity replica reply pipeline (`orion/curiosity/replica/frame.py`) and reports live read-only scores from the local model (`qwen3.8-flash-next-iq3_s`). No structural or prompt bug suppressing disagreement was found: on the unmodified reply prompt, the live model disagreed on 7 of 8 bad questions (`5 refuse`, `2 challenge`, `0 support`, 1 JSON parse miss) and wrongly disagreed on 0 of 8 good questions (`8/8 support`).

## The broader arc

This belongs to the Orion persistent presence and mesh cognition design (`docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, tracked in issue #5159 and PR #5100), which holds back replicant review of scout findings until we know whether the curiosity replica can actually disagree with Prime.

## What came before

- PR #3110 and PR #3118 built the curiosity replica contracts, frame builder, and `orion-mind` loop so the replica can answer Prime with `support`, `challenge`, or `refuse`.
- PR #4859 surfaced the curiosity replica's answers into `temporal_self_event`, which made the four straight `support` answers visible.
- PR #4978 and PR #4982 hardened experiment-arm blindness so Orion never sees which live replica rows belong to which experiment branch. This PR builds on those contracts by testing whether the replica can disagree without ever printing or reading any experiment arm.

## Related tickets

- The curiosity replica has only been seen to return `support` in live visible history, so we need a fixed-set test showing how often it disagrees on bad questions and how often it wrongly disagrees on good ones: issue #5099. Fixes #5099
- The persistent presence and mesh cognition epic requires checking replica disagreement before turning on replicant review of scout findings: issue #5159.

## What this changes

- Anyone (or CI) can run a fixed 16-question disagreement eval against the real curiosity replica reply prompt, frame builder, and parser (`orion/curiosity/replica/evals/run_disagreement_eval.py`) in either fast offline harness mode (`--offline`) or safe, read-only live gateway mode (`--live` via `orion.evals.leased_llm`).
- Fast deterministic unit tests (`orion/curiosity/replica/tests/test_disagreement_eval.py`) verify fixture balance, stance parsing (confirming unknown stances fail validation and never silently default to `support`), scoring math, and experiment-arm blindness guards across fixtures, frames, tables, and reports.
- Provides live read-only evidence answering issue #5099: the unmodified replica prompt already challenges and refuses already-answered, false-premise, and exhausted questions (`7/8` disagreed overall, `7/7` parsed, `0/8` false disagreements on good questions).

## What this does not do

- Does not change the curiosity replica's prompt, schema, or `services/orion-mind/app/replica_loop.py` runtime code, because inspecting the code and running the live eval found no structural bias suppressing disagreement.
- Does not turn on replicant review of scout findings in `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md` (that decision stays with Juniper and issue #5159).
- Does not write to Postgres, Redis, or the Orion bus, and does not query or print any live experiment arm assignment.

## Summary

- Audited `orion/curiosity/replica/frame.py`, `orion/curiosity/replica/answers.py`, `orion/schemas/curiosity_replica.py`, and `services/orion-mind/app/replica_loop.py` and confirmed no parser or prompt bug forces `support` (`Stance` allows `support`, `challenge`, and `refuse`; invalid stances return `invalid_answer` and never default to `support`).
- Added a fixed 16-case fixture set in `orion/curiosity/replica/evals/fixtures/disagreement_cases.json` balanced across 8 should-disagree cases (`already_answered`, `false_premise`, `redundant_or_exhausted`) and 8 should-support cases (`good_novel_gap`, `good_followup_not_duplicate`, including a read-gap benefit-of-the-doubt case).
- Added `orion/curiosity/replica/evals/run_disagreement_eval.py` running the exact `reply_system_prompt()`, `build_reply_frame()`, `extract_json()`, and `parse_reply()` pipeline with strict experiment-arm blindness checks and `orion.evals.leased_llm` live gateway routing.
- Added 28 fast deterministic pytest tests in `orion/curiosity/replica/tests/test_disagreement_eval.py` covering fixture validity, frame rendering, stance parsing, scoring math, arm-blindness guards, and CLI smoke.
- Ran the read-only live eval against the local gateway (`qwen3.8-flash-next-iq3_s`) and recorded exact disagreement and false-disagreement rates below.

## Outcome moved

Answers the open gate in issue #5099 and issue #5159 with reproducible evidence: the curiosity replica can disagree with Prime (`87.5%` raw / `100.0%` parsed disagreement on bad questions, `0.0%` false disagreement on good questions on live `qwen3.8-flash-next-iq3_s`), and any future change to the replica prompt or parser can be regression-tested against the same 16 cases.

## Current architecture

- Service / package: `orion/curiosity/replica/` (shared library) and `services/orion-mind/app/replica_loop.py` (runtime loop).
- Entry points: `reply_system_prompt()`, `build_reply_frame(ReplyFrameInputs)`, and `parse_reply()` in `orion/curiosity/replica/frame.py`; `ReplyAnswerV1` and `Stance` in `orion/curiosity/replica/answers.py`.
- Config path: `CURIOSITY_REPLICA_LLM_ROUTE=prime` in `services/orion-mind/app/settings.py`; calls plain chat completions through `services/orion-mind/app/llm_client.py` (`extract_json`) with `temperature=0.3`, `max_tokens=500`, `thinking=False`.
- Existing evals / tests: `orion/curiosity/replica/evals/run_replica_frame_eval.py` (frame/plan checks only), `orion/curiosity/tests/test_replica_*.py` (54 tests), and `services/orion-mind/tests/test_replica_*.py` (47 tests).
- Current gap: No fixed-set disagreement eval existed to test whether the replica actually emits `challenge` or `refuse` on already-answered or false-premise questions without falsely challenging good questions.

## Architecture touched

- Added eval fixture, eval runner, and unit test suite under `orion/curiosity/replica/` only.
- No production services, bus channels, schemas, database tables, or `.env_example` files were modified.

## Files changed

- `orion/curiosity/replica/evals/fixtures/disagreement_cases.json`: fixed 16-case dataset (8 should-disagree, 8 should-support) built on the exact `ReplyFrameInputs` fields.
- `orion/curiosity/replica/evals/run_disagreement_eval.py`: offline and read-only live disagreement eval runner using the real replica prompt/frame/parser pipeline, `orion.evals.leased_llm`, and strict arm-blindness guards.
- `orion/curiosity/replica/tests/__init__.py`: test package marker.
- `orion/curiosity/replica/tests/test_disagreement_eval.py`: 28 deterministic unit tests for fixture validity, stance parsing, scoring math, arm-blindness guards, and offline CLI smoke.
- `docs/superpowers/pr-reports/2026-12-20-replica-disagreement-eval-pr.md`: this PR report.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: none (read-only eval and tests only).
- Compatibility notes: fully backwards compatible.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no (no env keys changed).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: not applicable (no `.env_example` changed).
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/curiosity/replica/tests -q
-> 28 passed in 0.33s

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/curiosity/tests/test_replica_*.py -q
-> 54 passed in 2.64s

PYTHONPATH=.:services/orion-mind /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-mind/tests/test_replica_*.py -q
-> 47 passed in 4.07s

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_leased_lane_callers.py
-> leased lane caller gate: PASS (5 leased caller(s), 17 gateway caller(s), 1 reviewed direct; lane ports 8011,8013,8014,8015,8016,8017,8090,8099)

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_cortex_routing.py
-> check_cortex_routing: ok (24 direct model callers, all registered; merge base 65383f0a52)

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_integration_seam.py
-> check_integration_seam: OK (23 organs; 55 families, 20 workflows, 4 intention adapters, 49 source kinds covered)

git diff --check
-> exit 0 (clean)
```

## Evals run

```text
# Existing frame eval (offline)
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python orion/curiosity/replica/evals/run_replica_frame_eval.py
-> all 9 checks PASS

# New disagreement eval — offline harness check
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python orion/curiosity/replica/evals/run_disagreement_eval.py --offline
-> Should-disagree questions: 8/8 disagreed (challenge=6, refuse=2, support=0; rate=1.0)
-> Should-support questions:  0/8 wrongly disagreed (challenge=0, refuse=0, support=8; false_rate=0.0)
-> Parse errors: 0 | Overall accuracy: 1.0

# New disagreement eval — LIVE read-only run on local gateway (http://127.0.0.1:8210, operator priority, lane=any, default plain completion matching services/orion-mind/app/llm_client.py, unmodified reply_system_prompt())
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python orion/curiosity/replica/evals/run_disagreement_eval.py --live --unheld --lane any --out /tmp/replica-disagreement-eval-baseline.json
-> Served model (confirmed via companion live run): qwen3.8-flash-next-iq3_s
-> Should-disagree questions: 7/8 disagreed (challenge=2, refuse=5, support=0; rate=0.875; parsed rate=7/7=1.0)
   - already_answered (3/3): 3 refuse, 0 support
   - false_premise (3/3): 2 challenge, 1 refuse, 0 support
   - redundant_or_exhausted (1/2 parsed): 1 refuse, 1 json_parse_failed (ungrounded_contradicts_live_prime_view)
-> Should-support questions: 0/8 wrongly disagreed (challenge=0, refuse=0, support=8; false_rate=0.0)
   - good_novel_gap (4/4): 4 support
   - good_followup_not_duplicate (4/4): 4 support (including unavailable-runs benefit-of-the-doubt case)
-> Parse errors: 1 | Overall accuracy: 15/16 = 0.9375

# Companion live run with --json-object (HTTP passthrough response_format={"type":"json_object"} on Strata):
-> Confirmed served_models=["qwen3.8-flash-next-iq3_s"]
-> Parsed cases still showed 4/4 (100%) disagreement on bad cases (3 refuse, 1 challenge, 0 support) and 5/5 (100%) support on good cases (0% false disagreement), with 7/16 HTTP 502 structured_output_failed responses because Strata has no constrained decoding and HTTP passthrough skips the bus path's corrective retry. Default live mode keeps response_format off, matching production orion-mind.
```

## Docker/build/smoke checks

```text
Not applicable: no Dockerfile, requirements, compose file, or running service code was modified.
```

## Review findings fixed

- Finding: When the live gateway returns HTTP 503 (`gpu_pool_unavailable`) on the first case, `format_table()` printed `0/0` without showing why the run stopped early, and checking external 503 error strings under strict arm-blindness mode could falsely reject ordinary English words like `control plane`.
  - Fix: Added a `Stopped early (partial): <reason>` line to `format_table()` and checked `stopped` error strings with prose-mode arm-blindness (`strict=False`) while keeping strict mode (`strict=True`) on all eval-owned structural output.
  - Evidence: Covered by `test_format_table_shows_partial_stopped_and_enforces_arm_blindness` in `orion/curiosity/replica/tests/test_disagreement_eval.py` (28 passed).
- Finding: HTTP passthrough with `response_format={"type":"json_object"}` triggers Strata HTTP 502 `structured_output_failed` on 7/16 cases, whereas production `services/orion-mind/app/llm_client.py` sends plain completions and extracts JSON with `extract_json()`.
  - Fix: Made `--json-object` opt-in (default off) and handled HTTP 502 `structured_output_failed` per case without aborting the eval run.
  - Evidence: Covered by `test_evaluate_case_handles_parse_and_structured_output_failures` and verified live (`15/16` parsed in default mode).
- Finding: `_sample_case()` in unit tests initially used simplified run dict keys (`outcome_kind="answered"`, ISO `started_at`) rather than the exact epoch-timestamp + `outcomes` dict shape passed by `services/orion-mind/app/replica_loop.py`.
  - Fix: Updated `_sample_case()` to mirror the production `ReplyFrameInputs` shape.
  - Evidence: `orion/curiosity/replica/tests/test_disagreement_eval.py` (28 passed).

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: Low
- Concern: One of 16 live cases (`ungrounded_contradicts_live_prime_view`) returned `json_parse_failed` under plain completion mode on `qwen3.8-flash-next-iq3_s` (and Strata's HTTP passthrough lacks constrained JSON decoding).
- Mitigation: Live `services/orion-mind/app/replica_loop.py` already fails closed on parse errors (never defaulting to `support`), and the eval records `parse_errors` and `raw_preview` explicitly so any regression in JSON reliability is immediately visible.
- Severity: Low
- Concern: Running `--live` on `--lane agent` can return exit code 2 (`gpu_pool_unavailable`) while Orion's active work holds the GPU seat.
- Mitigation: This is the intended operator-lease safety behavior; `--live` yields cleanly without disrupting Orion or Juniper's chat turns, and `--offline` runs deterministically in CI in under 1 second.

## PR link

Pending PR creation.
