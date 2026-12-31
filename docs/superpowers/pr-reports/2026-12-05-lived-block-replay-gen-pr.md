# PR report: lived block replay eval — generation half (spec check 14)

Refs #4341 (leave open). Spec: `docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md`, acceptance check 14.

## Summary

- Builds the generation half of `evals/run_lived_block_replay_eval.py`: for each arm, send a validated `CortexClientRequest` (`chat_quick`, recall off) over `orion:cortex:request`, embed replies, report via existing `summarize()`.
- Dry-run still works (`--dry-run`); generation is the default. Generation defaults to `--days 180`.
- **Check 14 status: NOT MEASURED.** Neither live run is a valid measurement (see Outcome).
- README states the intended window is `--days 180` and that check 14 is not yet measured.

## Outcome moved

Harness exists. **Check 14 is NOT MEASURED.** Do not close #4341 on this PR.

| run | what happened | usable? |
| --- | --- | --- |
| Run 1 (2026-12-05) | 140 sent, 0 empty; **use_pass=false** (median +0.0104, p=0.4119); drift p50 0.6919 / seed 0.668 | **No** — arm A contaminated on 20/40 turns (new lived header survived old-only strip) |
| Run 2 (2026-12-06, after strip fix) | strip OK (20→0); **112/160 empty**; use_diffs_n=12; drift_n=0; force numbers incomplete | **No** — sample collapse; empties were booked as `replies_empty` with `send_errors=0` (errors not separated yet) |

Strip fix is in the branch (`strip_old_lived_lines` removes the new gist header). Generation now: classifies `ok:false` as `reply_errors` (not empty), aborts on empty/error streaks, requires a one-probe-per-arm preflight, counts `embed_failed`, marks arm D `force_control_status=inconclusive_guardrail_conflict`, and writes `check_14_status=NOT_MEASURED` unless the run is clean.

Do **not** sit run-1 drift beside run-2 Use as one pass.

## Current architecture

- Eval file had dry-run only (`--dry-run` required). Arms A/B/C and `summarize()` / `sign_test_p` / `build_request` were already unit-tested.
- Live path for Juniper turns is `fcc_motor` with the lived block in WHO YOU ARE. This eval is a cortex `chat_quick` proxy.

## Architecture touched

- `orion-cortex-exec` eval only. No service runtime, schema, bus channel, or env key changes.
- Model calls go through cortex (`orion:cortex:request`), not a direct gateway/Claude call.

## Files changed

- `services/orion-cortex-exec/evals/run_lived_block_replay_eval.py`: generation path; strip new lived header; classify reply errors vs empty; preflight; streak abort; `embed_failed`; force-control inconclusive note.
- `services/orion-cortex-exec/tests/test_lived_relevance_evals.py`: send/extract/classify/summarize/defaults tests.
- `services/orion-cortex-exec/README.md`: generation exists; window = 180 days; check 14 NOT MEASURED.
- `docs/superpowers/pr-reports/2026-12-05-lived-block-replay-gen-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none in live services (eval-only)
- Compatibility notes: `--dry-run` is optional; bare run generates (needs `ORION_BUS_URL`)

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: n/a
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=.:services/orion-cortex-exec \
  .venv/bin/python -m pytest services/orion-cortex-exec/tests/test_lived_relevance_evals.py -q
```

## Evals run

```text
# dry-run smoke (earlier)
python3 services/orion-cortex-exec/evals/run_lived_block_replay_eval.py --dry-run --days 30
→ exit 0

# Run 1 — contaminated baseline (do not treat as check 14)
requests_sent=140, replies_empty=0, use_pass=false, arm A new-header contamination 20/40

# Run 2 — strip fixed, transport collapse (do not treat as check 14)
requests_sent=160, replies_empty=112, use_diffs_n=12, drift_n=0, check_14 NOT MEASURED
```

## Docker/build/smoke checks

```text
No service image rebuild. Live path used existing cortex-orch / cortex-exec-chat / vector-host.
```

## Review findings fixed

- Finding: bare generate with default `--days 30` can burn GPU when the sign test cannot pass
  - Fix: generation defaults to 180 days; refuse generate when `min_possible_sign_test_p >= 0.05`
  - Evidence: `test_main_defaults_days_by_mode`; guard in `generate()`
- Finding: arm A contaminated by new lived header (Orion round 2)
  - Fix: `strip_old_lived_lines` removes new gist/full block; meta counters
  - Evidence: unit test + run-2 `arm_a_still_has_new_header_after_strip=0`
- Finding: empty replies collapsed with service errors; no preflight; report claimed Fixes #4341 (Orion round 3)
  - Fix: `classify_cortex_reply` + `reply_errors`; streak abort; preflight; `embed_failed`; report/README say NOT MEASURED; Refs not Fixes
  - Evidence: unit tests; this report

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium (eval outcome, not a live regression)
- Concern: check 14 still needs a clean third pass (preflight green, no empty/error streak). A true GPU-pool operator lease does not wrap this cortex path today — preflight is the observable gate shipped here; quiet-window / lease wrapping is a follow-up.
- Concern: arm D remains inconclusive while `_build_hop_messages` appends the memory-guardrail line on every hop.
- Mitigation: `check_14_status=NOT_MEASURED` until a clean run; #4341 stays open.
- Issues opened: #4512 (third-pass lease/quiet gate), #4513 (arm D vs memory-guardrail)
- Issues closed: none (Refs #4341)

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4469
