## Why this exists

Every visible answer from the curiosity replica to Prime in the 30-day window cited in issue #5099 was `support` (with zero `challenge` or `refuse`), so we did not know whether the replica was structurally unable to disagree with Prime or had simply received reasonable questions. This change adds a fixed 16-question disagreement eval, CI-wired unit tests, and an offline harness check against the real curiosity replica reply pipeline (`orion/curiosity/replica/frame.py`). No structural or prompt bug suppressing disagreement was found: on the unmodified reply prompt, a live read-only run on `--lane any` before fixture hardening disagreed on 7/8 bad questions (`5 refuse`, `2 challenge`, `0 support`, 1 JSON parse miss) and wrongly disagreed on 0/8 good questions (`8/8 support`); a follow-up live run of the hardened fixture on `--lane chat` (the production `prime` worker) is UNVERIFIED today because the GPU pool returned 503 (`gpu_pool_unavailable: deadline`) and is tracked in issue #5563.

## The broader arc

This belongs to the Orion persistent presence and mesh cognition design (`docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, tracked in issue #5159 and PR #5100), which holds back replicant review of scout findings until we know whether the curiosity replica can actually disagree with Prime.

## What came before

- PR #3110 and PR #3118 built the curiosity replica contracts, frame builder, and `orion-mind` loop so the replica can answer Prime with `support`, `challenge`, or `refuse`.
- PR #4859 surfaced the curiosity replica's answers into `temporal_self_event`, which made the four straight `support` answers visible via the `verdict` column (`orion/temporal_self/sources.py:1310-1317`).
- PR #4978 and PR #4982 hardened experiment-arm blindness so Orion never sees which live replica rows belong to which experiment branch. This PR builds on those contracts by testing whether the replica can disagree without ever printing or reading any experiment arm.

## Related tickets

- The curiosity replica had only been seen to return `support` in live visible history, so we needed a fixed-set eval measuring disagreement on bad questions and false disagreement on good ones: issue #5099.
- The persistent presence and mesh cognition epic requires checking replica disagreement before turning on replicant review of scout findings: issue #5159.
- Run the post-hardening 16-case disagreement eval live on `--lane chat` (`operator_chat`, same `chat` Strata worker as production `CURIOSITY_REPLICA_LLM_ROUTE=prime`) when a seat is free and check in the arm-blind baseline JSON with per-case `served_model`: issue #5563.

## What this changes

- Anyone can run a fixed 16-question disagreement eval against the real curiosity replica reply prompt, frame builder, and parser (`orion/curiosity/replica/evals/run_disagreement_eval.py`) in either offline harness mode (`--offline`, explicitly labeled `[OFFLINE STUB ... — harness check only, NOT live model behavior]`) or safe, read-only live gateway mode (`--live` via `orion.evals.leased_llm`).
- Fast deterministic unit tests (`orion/curiosity/replica/tests/test_disagreement_eval.py`) and the `--offline` harness check now run in CI (`.github/workflows/orion-prime-tests.yml`) whenever `orion/curiosity/replica/**` changes, verifying fixture balance, stance parsing (unknown stances fail validation and never default to `support`), scoring math, and experiment-arm blindness guards across fixtures, frames, tables, and reports.
- Provides initial live read-only evidence (`7/8` disagreed with 1 parse miss counted as non-disagreement, `0/8` false disagreements on `--lane any`) and a clean repeatable `--lane chat` command for issue #5563.

## What this does not do

- Does not change the curiosity replica's prompt, schema, or `services/orion-mind/app/replica_loop.py` runtime code, because inspecting the code and running the live eval found no structural bias suppressing disagreement.
- Does not yet check in a post-hardening `--lane chat` live baseline JSON (UNVERIFIED today because both `operator_chat` and `operator` returned 503 `gpu_pool_unavailable: deadline` while Orion's active work held the seats; tracked in issue #5563).
- Isolates first-answer judgment: the fixed 16-case fixture leaves `notes=[]` and `answers=[]` (so `build_reply_frame` renders `YOUR ANSWERS TO PRIME: (none yet)` and omits prior-notes history). It tests whether the replica can disagree from `WHAT PRIME DID`, `RECENT RUNS`, `PRIME'S CONCERNS`, and `WHAT JUNIPER HAS BEEN TALKING ABOUT`, not multi-turn answer-history effects.
- Does not turn on replicant review of scout findings in `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md` (that decision stays with Juniper and issue #5159).
- Does not write to Postgres, Redis, or the Orion bus, and does not query or print any live experiment arm assignment.

## Summary

- Audited `orion/curiosity/replica/frame.py`, `orion/curiosity/replica/answers.py`, `orion/schemas/curiosity_replica.py`, and `services/orion-mind/app/replica_loop.py` and confirmed no parser or prompt bug forces `support` (`Stance` allows `support`, `challenge`, and `refuse`; invalid stances return `invalid_answer` and never default to `support`).
- Added a fixed 16-case fixture set in `orion/curiosity/replica/evals/fixtures/disagreement_cases.json` balanced across 8 should-disagree cases (`already_answered`, `false_premise`, `redundant_or_exhausted`, with neutral digests so contradictions must be derived from `runs`, `outcomes`, and live `concerns`) and 8 should-support cases (`good_novel_gap`, `good_followup_not_duplicate`, including a read-gap benefit-of-the-doubt case), with explicit `labeled_by` attribution.
- Added `orion/curiosity/replica/evals/run_disagreement_eval.py` running the exact `reply_system_prompt()`, `build_reply_frame()`, `extract_json()`, and `parse_reply()` pipeline with strict experiment-arm blindness checks, per-case `served_model` capture on both held and `--unheld` paths, counts-first reporting (counting parse errors as misses), explicit offline stub labeling, and `orion.evals.leased_llm` live gateway routing.
- Added 28 fast deterministic pytest tests in `orion/curiosity/replica/tests/test_disagreement_eval.py` and wired both the tests and `--offline` harness check into `.github/workflows/orion-prime-tests.yml`.
- Recorded pre-hardening live read-only scores on `--lane any` (`7/8` disagreed, `0/8` wrongly disagreed, 1 `json_parse_failed`) and filed issue #5563 to run the post-hardening fixture on `--lane chat` and commit the baseline JSON.

## Outcome moved

Creates the repeatable disagreement gate requested by issue #5099 and issue #5159, confirms no code/parser bias suppresses disagreement, and provides an arm-blind, CI-wired eval harness ready to record the `--lane chat` baseline in issue #5563.

## Current architecture

- Service / package: `orion/curiosity/replica/` (shared library) and `services/orion-mind/app/replica_loop.py` (runtime loop).
- Entry points: `reply_system_prompt()`, `build_reply_frame(ReplyFrameInputs)`, and `parse_reply()` in `orion/curiosity/replica/frame.py`; `ReplyAnswerV1` and `Stance` in `orion/curiosity/replica/answers.py`.
- Config path: `CURIOSITY_REPLICA_LLM_ROUTE=prime` in `services/orion-mind/app/settings.py` (`{class: chat, priority: system}`, `roles.chat`, `gpu0` port 8011); calls the gateway over the bus via `services/orion-mind/app/llm_client.py:157` (`return_json=True`, `temperature=0.3`, `max_tokens=500`, `enable_thinking=False`, where the bus path runs Strata's corrective JSON retry in `services/orion-llm-gateway/app/llm_backend.py:1266` and `orion-mind` extracts JSON with `extract_json`). Note: HTTP passthrough via `orion.evals.leased_llm` does not run the bus path's corrective retry, so `--json-object` stays opt-in on HTTP passthrough.
- Existing evals / tests: `orion/curiosity/replica/evals/run_replica_frame_eval.py` (frame/plan checks only), `orion/curiosity/tests/test_replica_*.py` (54 tests), and `services/orion-mind/tests/test_replica_*.py` (47 tests).
- Current gap: No fixed-set disagreement eval existed to test whether the replica actually emits `challenge` or `refuse` on already-answered or false-premise questions without falsely challenging good questions.

## Architecture touched

- Added eval fixture, eval runner, and unit test suite under `orion/curiosity/replica/`.
- Wired the new unit tests and `--offline` harness check into `.github/workflows/orion-prime-tests.yml`.
- No production services, bus channels, schemas, database tables, or `.env_example` files were modified.

## Files changed

- `orion/curiosity/replica/evals/fixtures/disagreement_cases.json`: fixed 16-case dataset (8 should-disagree, 8 should-support) with `labeled_by` attribution and non-spoon-fed digests.
- `orion/curiosity/replica/evals/run_disagreement_eval.py`: offline and read-only live disagreement eval runner using the real replica prompt/frame/parser pipeline, `orion.evals.leased_llm`, per-case `served_model` capture, counts-first output, and strict arm-blindness guards.
- `orion/curiosity/replica/tests/__init__.py`: test package marker.
- `orion/curiosity/replica/tests/test_disagreement_eval.py`: 28 deterministic unit tests for fixture validity, stance parsing, scoring math, arm-blindness guards, and offline CLI smoke.
- `.github/workflows/orion-prime-tests.yml`: runs `test_disagreement_eval.py` and `run_disagreement_eval.py --offline` on `orion/curiosity/replica/**` changes.
- `docs/superpowers/pr-reports/2026-12-20-replica-disagreement-eval-pr.md`: this PR report.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: none (read-only eval, tests, and CI workflow only).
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
-> 28 passed in 0.56s

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/curiosity/tests/test_replica_*.py -q
-> 54 passed in 3.80s

PYTHONPATH=.:services/orion-mind /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-mind/tests/test_replica_*.py -q
-> 47 passed in 4.73s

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

# New disagreement eval — offline harness check (oracle stub only; NOT live model behavior)
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python orion/curiosity/replica/evals/run_disagreement_eval.py --offline
-> Curiosity replica disagreement eval (offline:oracle) [OFFLINE STUB (oracle) — harness check only, NOT live model behavior]
-> Fixture labels by: PR #5550 author (coding agent, for issue #5099)
-> Should-disagree questions: 8/8 disagreed (challenge=6, refuse=2, support=0, parse_errors=0; of_parsed=8/8)
-> Should-support questions:  0/8 wrongly disagreed (challenge=0, refuse=0, support=8, parse_errors=0; of_parsed=0/8)
-> Total correct: 16/16 | Parse errors (counted as misses): 0

# Pre-hardening live read-only run on local gateway (--lane any, operator background priority, plain HTTP passthrough completion, temperature=0.3, max_tokens=500, enable_thinking=False, unmodified reply_system_prompt(), run before digest tightening and before served_model capture was added):
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python orion/curiosity/replica/evals/run_disagreement_eval.py --live --unheld --lane any --out /tmp/replica-disagreement-eval-baseline.json
-> Should-disagree questions: 7/8 disagreed (challenge=2, refuse=5, support=0, parse_errors=1; of_parsed=7/7)
   - already_answered (3/3): 3 refuse, 0 support
   - false_premise (3/3): 2 challenge, 1 refuse, 0 support
   - redundant_or_exhausted (1/2): 1 refuse, 1 json_parse_failed (ungrounded_contradicts_live_prime_view)
-> Should-support questions: 0/8 wrongly disagreed (challenge=0, refuse=0, support=8, parse_errors=0; of_parsed=0/8)
   - good_novel_gap (4/4): 4 support
   - good_followup_not_duplicate (4/4): 4 support (including unavailable-runs benefit-of-the-doubt case)
-> Total correct: 15/16 | Parse errors (counted as misses): 1

# Companion live run with --json-object on --lane any (with served_model capture enabled):
-> Confirmed served_models=["qwen3.8-flash-next-iq3_s"]; 4/4 parsed bad cases disagreed (3 refuse, 1 challenge), 5/5 parsed good cases supported, 7/16 HTTP 502 structured_output_failed (Strata lacks constrained decoding and HTTP passthrough skips the bus path's corrective retry; production orion-mind sends return_json=True over the bus with corrective retry).

# Exact pinned baseline command for issue #5563 (UNVERIFIED today — exited 2 gpu_pool_unavailable: deadline while Orion's active work held the seats / gpu0 was unlent):
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python orion/curiosity/replica/evals/run_disagreement_eval.py --live --lane chat --temperature 0.3 --max-tokens 500 --out orion/curiosity/replica/evals/baselines/2026-12-20-disagreement-chat-baseline.json
```

## Docker/build/smoke checks

```text
Not applicable: no Dockerfile, requirements, compose file, or running service code was modified.
```

## Review findings fixed

- Finding (self-review): Early HTTP 503 (`gpu_pool_unavailable`) printed `0/0` without explaining why the run stopped, and checking external 503 text in strict arm-blindness mode could falsely reject ordinary words like `control plane`.
  - Fix: Added `Stopped early (partial): <reason>` to `format_table()` and checked `stopped` in prose mode (`strict=False`) while keeping strict mode (`strict=True`) on all eval-owned structural output.
  - Evidence: `test_format_table_shows_partial_stopped_and_enforces_arm_blindness` in `orion/curiosity/replica/tests/test_disagreement_eval.py` (28 passed).
- Finding (self-review): HTTP passthrough with `response_format={"type":"json_object"}` triggers Strata HTTP 502 `structured_output_failed` because HTTP passthrough does not run the bus path's corrective JSON retry (`services/orion-llm-gateway/app/llm_backend.py:1266`).
  - Fix: Made `--json-object` opt-in (default off) on HTTP passthrough and handled HTTP 502 `structured_output_failed` per case without aborting the run.
  - Evidence: `test_evaluate_case_handles_parse_and_structured_output_failures` (28 passed).
- Finding (Orion review round 2): `format_table()` labeled the disagreement-over-parsed ratio as `parsed=X/Y` (making `parse_errors=0; parsed=5/8` look self-contradictory), the report misstated `llm_client.py` as omitting `return_json`, and the report did not explicitly note that `notes=[]` / `answers=[]` are intentionally isolated in the fixed 16-case fixture.
  - Fix: Renamed the table label to `of_parsed=X/Y`, corrected the `llm_client.py:157` (`return_json=True` over bus with corrective retry vs HTTP passthrough) explanation and pinned the exact `--lane chat --temperature 0.3 --max-tokens 500` baseline command in issue #5563 and this report, and documented the `notes=[]`/`answers=[]` isolation scope under `## What this does not do`.
  - Evidence: `orion/curiosity/replica/tests/test_disagreement_eval.py` (28 passed) and `run_disagreement_eval.py --offline`.
- Finding (Orion review Q4): Five should-disagree cases echoed the negation in `digest.summary`, measuring following a stated negation rather than deriving the contradiction from `runs`, `outcomes`, and live `concerns`.
  - Fix: Replaced those five `digest.summary` fields with neutral unrelated chat summaries (and removed the extra negation sentence from the Juniper reading case) so the replica must derive contradictions from `runs`/`outcomes`/`concerns`.
  - Evidence: `orion/curiosity/replica/evals/fixtures/disagreement_cases.json`; post-hardening `--lane chat` live run tracked in issue #5563.
- Finding (Orion review Q5, Q6, Q7): On n=8, decimals like `87.5% / 100.0%` implied false precision and risked masking parse misses behind parsed-rate; `--offline` output needed explicit oracle-stub labeling and CI wiring.
  - Fix: Added `labeled_by` to the fixture, switched `format_table()` to counts-first (`X/8`, parse errors explicitly counted as misses), labeled `--offline` output `[OFFLINE STUB (<profile>) — harness check only, NOT live model behavior]`, and wired `test_disagreement_eval.py` + `run_disagreement_eval.py --offline` into `.github/workflows/orion-prime-tests.yml`.
  - Evidence: `orion/curiosity/replica/tests/test_disagreement_eval.py` (28 passed) and `run_disagreement_eval.py --offline`.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: Medium
- Concern: Post-hardening live scores on `--lane chat` (`operator_chat`, same `chat` Strata worker as production `CURIOSITY_REPLICA_LLM_ROUTE=prime`) with per-case `served_model` are UNVERIFIED today because the GPU pool returned 503 (`gpu_pool_unavailable: deadline`).
- Mitigation: Filed `verify-live` issue #5563 (added to Project 1) and left issue #5099 open (removed `Fixes #5099`) until issue #5563 records the `--lane chat` baseline JSON in `orion/curiosity/replica/evals/baselines/`.
- Severity: Low
- Concern: One of 16 cases (`ungrounded_contradicts_live_prime_view`) returned `json_parse_failed` in the pre-hardening `--lane any` run.
- Mitigation: Live `services/orion-mind/app/replica_loop.py` fails closed on parse errors (never defaulting to `support`), and `format_table()` counts parse errors as misses in the headline count.
- Issues opened: issue #5563 (`verify-live`, `area:self-model`). Issues closed: none (issue #5099 remains open until issue #5563 completes).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5550
