## Why this exists

PR #5550 added the 16-question curiosity replica disagreement eval and hardened 5 should-disagree fixtures so the daily digest no longer states the negation, but the live `--lane chat` (`operator_chat`, `roles.chat`, matching production `CURIOSITY_REPLICA_LLM_ROUTE=prime`) baseline remained UNVERIFIED because the GPU pool returned 503 (`gpu_pool_unavailable: deadline`). This pull request records the live post-hardening `--lane chat` baseline JSON with per-case `served_model` (`qwen3.8-flash-next-iq3_s`) It does not close issue #5563: the run did not use the production decode path (see Review round 1). Issue #5099 was already closed by PR #5550.

## The broader arc

This completes the replica disagreement baseline required by the Orion persistent presence and mesh cognition design (`docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, tracked in issue #5159 and PR #5100) before deciding whether to turn on replicant review of scout findings.

## What came before

- PR #3110 and PR #3118 built the curiosity replica contracts, frame builder, and `orion-mind` loop (`support`, `challenge`, `refuse`).
- PR #5550 built the fixed 16-question disagreement eval, hardened 5 should-disagree fixtures, wired deterministic tests and `--offline` checks into CI, and filed issue #5563 to run the hardened fixture live on `--lane chat` when a seat opened.

## Related tickets

- Run the hardened 16-case disagreement eval live on `--lane chat` (`roles.chat`) with pinned production settings (`temperature=0.3`, `max_tokens=500`, `enable_thinking=False`) and check in the arm-blind baseline JSON: issue #5563.
- Original ticket asking whether the curiosity replica can disagree with Prime on bad questions without wrongly challenging good ones: issue #5099.
- Persistent presence and mesh cognition epic waiting on the disagreement baseline before enabling replicant review of scout findings: issue #5159.

## What this changes

- Checks in the live post-hardening `--lane chat` baseline artifact at `orion/curiosity/replica/evals/baselines/2026-12-20-disagreement-chat-baseline.json`, run via `orion.evals.leased_llm` (`operator_chat`, `role=chat`, `served_model=qwen3.8-flash-next-iq3_s`).
  - Should-disagree questions: `7/8` disagreed (`5 refuse`, `2 challenge`, `0 support`, `1 json_parse_failed` counted as a miss; `of_parsed=7/7`).
  - Should-support questions: `0/8` wrongly disagreed (`8/8 support`, `0 challenge`, `0 refuse`, `0 parse_errors`).
  - Total correct: `15/16` (`parse_errors=1`).
- Adds a deterministic pytest guard (`test_checked_in_baselines_are_complete_served_and_arm_blind`) in `orion/curiosity/replica/tests/test_disagreement_eval.py` ensuring every checked-in baseline JSON stays complete (all 16 cases), records non-empty `served_model` on every case, passes strict/prose experiment-arm blindness checks, and matches `summarize(...)` math.

## What this does not do

- Does not modify any production service, prompt, schema, bus channel, `.env_example`, or database table.
- Does not turn on replicant review of scout findings in `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md` (that remains Juniper's decision on issue #5159).
- Does not claim multi-turn answer-history behavior: as documented in PR #5550, the fixed 16-case fixture isolates first-answer judgment (`notes=[]`, `answers=[]`).

## Summary

- Ran the exact pinned baseline command from issue #5563 live against `roles.chat` (`operator_chat` hold `7cb9141a2f974a1ea1e63817070f038b`, `served_model=qwen3.8-flash-next-iq3_s`, `temperature=0.3`, `max_tokens=500`, `enable_thinking=False`).
- Confirmed all 16 cases completed cleanly with per-case `served_model` recorded and arm-blindness verified: `7/8` should-disagree cases disagreed (`5 refuse`, `2 challenge`, `1 json_parse_failed` on `already_answered_dream_gap` counted as a miss), `0/8` should-support cases wrongly disagreed (`8/8 support`), `15/16` total correct.
- Checked in `orion/curiosity/replica/evals/baselines/2026-12-20-disagreement-chat-baseline.json` and added `test_checked_in_baselines_are_complete_served_and_arm_blind` to `orion/curiosity/replica/tests/test_disagreement_eval.py`.

## Outcome moved

One live draw per case on the `chat` Strata worker (`qwen3.8-flash-next-iq3_s`): the replica disagreed on 7/7 parsed should-disagree cases (7/8 counting the parse failure) and wrongly disagreed on 0/8 should-support cases. This measures agreement with hand-written frames, on the HTTP passthrough path without JSON repair, with no band. It is not yet a gate for replicant review of scout findings (issue #5594).

## Current architecture

- Package: `orion/curiosity/replica/` (`frame.py`, `answers.py`, `evals/run_disagreement_eval.py`, `evals/fixtures/disagreement_cases.json`).
- Live eval path: `orion.evals.leased_llm.operator_lane_sync("chat", holder="operator:replica-disagreement-eval")` -> `orion-llm-gateway` (`/v1/chat/completions`, `model=operator_chat`, `X-Orion-Gpu-Lease`) -> `roles.chat` (`gpu0`, Strata `qwen3.8-flash-next-iq3_s`).
- Tests: `orion/curiosity/replica/tests/test_disagreement_eval.py` (wired into `.github/workflows/orion-prime-tests.yml`).
- Gap narrowed, not closed: a checked-in post-hardening `--lane chat` baseline with per-case `served_model`. The production call (route `prime`, bus, `return_json`) is not run (issue #5593).

## Architecture touched

- Added baseline artifact under `orion/curiosity/replica/evals/baselines/` and one deterministic baseline validation test in `orion/curiosity/replica/tests/test_disagreement_eval.py`.

## Files changed

- `orion/curiosity/replica/evals/baselines/2026-12-20-disagreement-chat-baseline.json`: arm-blind live `--lane chat` disagreement eval baseline (`16/16` cases completed, `served_model=qwen3.8-flash-next-iq3_s`, `7/8` disagreed, `0/8` wrongly disagreed, `15/16` total correct).
- `orion/curiosity/replica/tests/test_disagreement_eval.py`: added `test_checked_in_baselines_are_complete_served_and_arm_blind` verifying completeness, `served_model`, arm-blindness, and summary math on checked-in baselines.
- `docs/superpowers/pr-reports/2026-12-20-replica-disagreement-chat-baseline-pr.md`: this PR report.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: none.
- Compatibility notes: additive baseline artifact and test only.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` ran and exited 0 (`Keys this branch added or changed in .env_example: 0 in 0 services`).
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest orion/curiosity/replica/tests -q
-> 29 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/pytest tests/test_no_personal_terms.py -q
-> passed

git diff --check
-> exit 0

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/sync_local_env_from_example.py --check
-> exit 0
```

## Evals run

```text
# Live post-hardening baseline run on --lane chat (operator_chat, roles.chat, gpu0, Strata qwen3.8-flash-next-iq3_s):
ORION_BUS_URL=redis://100.92.216.81:6379/0 PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python \
  orion/curiosity/replica/evals/run_disagreement_eval.py \
  --live --lane chat --temperature 0.3 --max-tokens 500 \
  --out /tmp/2026-12-20-disagreement-chat-baseline.json

-> Should-disagree questions: 7/8 disagreed (challenge=2, refuse=5, support=0, parse_errors=1; of_parsed=7/7)
-> Should-support questions:  0/8 wrongly disagreed (challenge=0, refuse=0, support=8, parse_errors=0; of_parsed=0/8)
-> Total correct: 15/16 | Parse errors (counted as misses): 1 (already_answered_dream_gap: json_parse_failed)
-> Seat: lane=chat, work_class=operator_chat, role=chat, lease_id=7cb9141a2f974a1ea1e63817070f038b, calls=16, recalled=null, served_models=["qwen3.8-flash-next-iq3_s"]

# Offline harness check:
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python orion/curiosity/replica/evals/run_disagreement_eval.py --offline
-> exit 0 (16/16 offline oracle stub)
```

## Docker/build/smoke checks

```text
Not applicable: no Dockerfile, requirements, compose file, or running service code was modified.
```

## Review findings fixed

- Finding (self-review): Checking in a static baseline JSON without a deterministic CI check could allow future edits or drifted fixture IDs to go unnoticed.
  - Fix: Added `test_checked_in_baselines_are_complete_served_and_arm_blind` in `orion/curiosity/replica/tests/test_disagreement_eval.py` checking case coverage, per-case `served_model`, arm-blindness, and `summarize(...)` consistency.
  - Evidence: `pytest orion/curiosity/replica/tests -q` (29 passed).

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: Low
- Concern: 1 of 16 cases (`already_answered_dream_gap`) returned `json_parse_failed` on plain HTTP passthrough (its raw output began with `"stance": "refuse"` before malformed JSON; HTTP passthrough does not run the bus path's corrective JSON retry in `services/orion-llm-gateway/app/llm_backend.py:1266`).
- Mitigation: Parse errors are explicitly counted as misses in the headline score (`7/8`), and live `services/orion-mind/app/replica_loop.py` fails closed on parse errors rather than defaulting to `support`.
- Issues opened: issue #5593, issue #5594. Issues closed by this PR: none. Issue #5563 stays open for a run on the production decode path.

## PR link

(Opened as draft PR; see PR URL below.)


## Review round 1 (Orion)

Answered by a keep-up run standing in for the author session.

- The harness records `finish_reason` on every case and the whole `raw_text` on a failed parse (`raw_preview` stays 240 chars). The structured-output failure text is no longer cut at 200 chars.
- Every live report records `evidence` (from the fixture), `call` (what the run sent) and `production_call` (what the live replica sends). The checked-in baseline has these back-filled from this report's command, marked `recorded: back-filled`.
- The fixture's new `evidence` field says the frames are hand-written, not sampled.
- `test_checked_in_baselines_are_complete_served_and_arm_blind` re-derives `correct` from `stance` and `expected`, requires non-empty `reading` and `reason` on parsed cases, and requires `call`, `production_call` and `evidence` instead of pinning `seat.role == "chat"`. A flipped `correct` flag now fails it (checked by mutating the file).
- New test `test_parse_failure_keeps_finish_reason_and_whole_raw_reply`.
- `orion/curiosity/replica/evals/baselines/README.md` says what a baseline measures and which number is the judgment baseline (the parsed rates, with parse errors beside them).
- Follow-ups: issue #5593 (production route, repeats, staleness), issue #5594 (scout-review frame, sampled cases), issue #5580 (passthrough skips JSON repair), issue #5592 (main red on `tests/test_d1_swing4_role_sql.py`, the one failing CI job here).

Tests: `/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/curiosity/replica/tests -q` -> 30 passed. `tests/test_no_personal_terms.py` -> 7 passed. `run_disagreement_eval.py --offline` -> 16/16.

## Review round 2 (Orion), keep-up run

Answered by an unattended keep-up run standing in for the author session.

- The d1 swing-4 role SQL came in through a merge of `fix/d1-swing4-act-links-grants`. That branch merged to main as PR #5602, and this branch now has origin/main merged in, so the diff against main is the 6 eval files again.
- The runner stamps `call.recorded` (`RECORDED_BY_RUNNER`). The guard accepts a back-filled call block only for a file in `BACKFILLED_BASELINES`, and requires `finish_reason` and the whole `raw_text` on every failed case of any other file. The guard checks were moved into `check_baseline()`, and a new test shows a copied back-filled block and an unattributed parse failure are both refused.
- `baselines/README.md` now says a 1.0 here is not the step 7b precondition, and records the usage-table evidence for the one failed parse (74 completion tokens, not cut at 500).
- Filed issue #5606 (15 usage rows for 16 calls; `holder=http:openai` on `operator_chat`) and issue #5607 (the replica has written no act since 2026-12-16 10:10 UTC).
- Still owed: a re-run on `--lane chat` with the stamped runner (issue #5563), the production-path run (issue #5593).
