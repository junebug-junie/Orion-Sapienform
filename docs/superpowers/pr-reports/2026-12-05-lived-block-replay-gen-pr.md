# PR report: lived block replay eval — generation half (spec check 14)

Fixes #4341. Spec: `docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md`, acceptance check 14.

## Summary

- Builds and runs the generation half of `evals/run_lived_block_replay_eval.py`: for each arm, send a validated `CortexClientRequest` (`chat_quick`, recall off) over `orion:cortex:request`, embed replies, report via existing `summarize()`.
- Dry-run still works (`--dry-run`); generation is the default. Generation defaults to `--days 180` (30 days cannot reach a useful picked-set n for the sign test).
- Live generation run completed: 140 requests sent, 0 empty, 0 errors. **use_pass = false** — the full answer is not reliably changing replies on this proxy path.
- README states the live window used was `--days 180`.

## Outcome moved

Check 14 is no longer “ticketed / dry-run only.” Numbers exist: median use diff +0.0104, sign-test p = 0.4119 (need median > 0 and p < 0.05). Drift of gists-only vs no-block (p50 0.6919) sits next to two no-block samples (p50 0.668) — gists do not drift more than normal variation on this proxy.

## Current architecture

- Eval file had dry-run only (`--dry-run` required). Arms A/B/C and `summarize()` / `sign_test_p` / `build_request` were already unit-tested.
- Live path for Juniper turns is `fcc_motor` with the lived block in WHO YOU ARE. This eval is a cortex `chat_quick` proxy.

## Architecture touched

- `orion-cortex-exec` eval only. No service runtime, schema, bus channel, or env key changes.
- Model calls go through cortex (`orion:cortex:request`), not a direct gateway/Claude call.

## Files changed

- `services/orion-cortex-exec/evals/run_lived_block_replay_eval.py`: generation path (`send_cortex_request`, embed, report); shared `_load_arms`; second system message so the arm motor prompt survives `_build_hop_messages`; bail if picked set cannot reach p < 0.05.
- `services/orion-cortex-exec/tests/test_lived_relevance_evals.py`: send/extract/summarize/defaults tests.
- `services/orion-cortex-exec/README.md`: generation exists; window used = 180 days.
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
→ 13 passed
```

## Evals run

```text
# dry-run smoke
python3 services/orion-cortex-exec/evals/run_lived_block_replay_eval.py --dry-run --days 30
→ exit 0; 7 gists live; 13/198 at or above threshold; 99 requests built, 0 sent

# one-shot cortex smoke
send_cortex_request(chat_quick) → non-empty reply (5 words), ~7.6 s

# live generation (issue #4341)
ORION_BUS_URL=redis://100.92.216.81:6379/0 \
  python3 services/orion-cortex-exec/evals/run_lived_block_replay_eval.py --days 180
→ exit 0 in ~46 min
  days=180, turns=449, gists_live=7, threshold=0.22
  at_or_above=30, picked_set=20, below_set=20, full_answer_inserted=20
  use_median_diff=0.0104, use_sign_test_p=0.4119, use_pass=false
  drift_gists_vs_none_p50=0.6919, drift_seed_vs_seed_p50=0.668
  reply_chars p50: A=760, B=811, C=784, A2=941
  requests_sent=140, replies_empty=0, send_errors=0
  proxy: chat_quick template + arm prompt as second system message; live path is fcc_motor
```

## Docker/build/smoke checks

```text
No service image rebuild. Live path used existing cortex-orch / cortex-exec-chat / vector-host.
```

## Review findings fixed

- Finding: bare generate with default `--days 30` can burn GPU when the sign test cannot pass
  - Fix: generation defaults to 180 days; refuse generate when `min_possible_sign_test_p >= 0.05`
  - Evidence: `test_main_defaults_days_by_mode`; guard in `generate()`
- Finding: comment said `chat_quick.j2` overwrites the first system message
  - Fix: name `_build_hop_messages` as the overwrite site
  - Evidence: docstring / constant comment in the eval file

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium (eval outcome, not a live regression)
- Concern: `use_pass` is false on the cortex `chat_quick` proxy — the full answer is not reliably pulling replies toward itself. Spec says say so plainly; shipping the measurement closes issue #4341 even when the pass bar is not met.
- Mitigation: result JSON and issue #4341 comment state the proxy and the fail; live motor path remains `fcc_motor` (UNVERIFIED by this eval).
- Issues opened: none
- Issues closed: Fixes #4341

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4469
