## Summary

- Every hourly "will Juniper message Orion?" forecast now also stores `p_no_hub`: the same model, refit at the same hour from the same data, without the three Hub attention inputs.
- The live grade (`GET :8132/reachable`) gains `hub_vs_no_hub`: all (the pre-registered bar), plus descriptive cold, hub-on and no-outreach-exposure subsets; mean log loss, daily gap, its SE, P(Hub inputs better), and the gap without tied hours. Only rows issued after deploy count.
- Spill fix: both Hub windows now end 5 min before the hour ([h-20m, h-5m) and [h-65m, h-20m)). Typing that starts just before the hour no longer counts as "looking".
- Bug fixed on the way: a 65-min window edge was converted to nanoseconds with `int()`, which landed 1 ns short and dropped the edge minute. It now rounds.
- Spec records the 12-01 re-read (22 live days) and the replay with the spill fix.

Fixes #3945 (code part). The issue stays open for the 14- and 28-day live reads.

## Outcome moved

Before: nothing live tested whether the Hub inputs help; the only evidence was an in-sample replay. After: each hour carries a paired no-Hub forecast, so the pre-registered live read (14 and 28 days after deploy, 28 final, bar P < 0.5) can run.

## Current architecture

orion-prediction issues one forecast per hour (`app/reachable.py`), stores it in `prediction_reachable_forecast`, settles it against `chat_message`, and grades served vs state-only vs base rate. Hub attention windows were [h-15m, h) and [h-60m, h-15m).

## Architecture touched

orion-prediction only, plus one additive column. No bus, no consumer, no env.

## Files changed

- `services/orion-prediction/app/reachable.py`: `p_no_hub` fit, `hub_vs_no_hub`, `HUB_GAP`/`HUB_REACH`, rounding fix.
- `services/orion-prediction/app/store.py`: `p_no_hub` and `fit` in REACHABLE_COLS and the boot column check; `orion_outreach_times` (Orion's unsolicited messages, read-only).
- `services/orion-sql-db/manual_migration_prediction_reachable_forecast_v2.sql`: `ADD COLUMN IF NOT EXISTS p_no_hub real`.
- `services/orion-prediction/evals/run_reachable_replay_eval.py`: `hub_paired` reads the same `p_no_hub` the service stores.
- `services/orion-prediction/tests/test_reachable.py`: window edges, spill, arm, grade tests.
- `docs/superpowers/specs/2026-11-10-juniper-reachable-forecast-design.md`: 12-01 re-read, live arm section, acceptance.

## Schema / bus / API changes

- Added: columns `prediction_reachable_forecast.p_no_hub` (real) and `fit` (jsonb: Hub window version, arm, typing coverage, both arms' coefficients), both nullable; `grade.hub_vs_no_hub` (all / cold / hub_on, full days only, hub-on and tie counts) in `GET /reachable`.
- Removed: none.
- Renamed: none.
- Behavior changed: Hub windows shifted 5 min earlier; feature names kept.
- Compatibility notes: old rows read `p_no_hub = NULL` and are left out of `hub_vs_no_hub`. The migration is on the post-pull allowlist (dry-run: "would apply"), so it lands before the rebuild; the boot check needs it.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-prediction && PYTHONPATH=../..:. python -m pytest tests/test_reachable.py -q   -> 34 passed
write path: v1+v2 migrations on a throwaway Postgres container, insert_reachable + reachable_rows round-trip p_no_hub and fit (prediction image)
full tests/ with the repo venv: 622 passed, 27 failed; the same 27 (test_backtest, test_causal,
test_closet_heat_balance, test_events, test_heat_balance) fail identically on main with this venv.
CI is the gate for those.
scripts/apply_post_pull_migrations.py --dry-run v2.sql (both columns, 12-01 21:30Z) -> NOT APPLIED: column fit, column p_no_hub; would apply (single transaction, lock_timeout=10s)
```

## Evals run

```text
evals/run_reachable_replay_eval.py --days 25 --until 2026-12-01T17:00:00+00:00 on live data (read-only):
 all hours vs base: gap -0.189, SE 0.053, P 0.9992; cold vs base: gap -0.042, SE 0.027, P 0.94
 hub_paired = the live grade hub_vs_no_hub on full days from 11-11 07:00Z (20 days, 12-01 stub dropped):
   all          (480 h): gap -0.015, SE 0.008, P(hub better) 0.96; untied -0.015, P 0.96
   cold         (327 h): gap -0.015, SE 0.009, P 0.95
   hub_on       (161 h): gap -0.031, SE 0.018, P 0.95
   no_outreach  (345 h): gap -0.012, SE 0.008, P 0.92 (135 of 480 hours outreach-exposed)
 fit_last_hour: bias -3.94 with Hub vs -3.18 without; hub_unknown -0.19 vs -0.98
 forecast() on live data with both fits: 0.05-0.06 s
 In-sample, so not the test. The live read is.
```

## Docker/build/smoke checks

```text
Replay ran in the orion-prediction-prediction image against live Postgres (worktree mounted read-only).
No build or deploy yet: deploy after merge.
```

## Review findings fixed

- Finding: the no-Hub arm also dropped `hub_unknown`, an era flag (1 before the sensor started, 0 at every live hour). A change in Juniper's message rate since the summer then read as "the Hub helps". Synthetic check by the reviewer: a 2% -> 10% step with no Hub minutes at all read P(hub better) 0.996.
  - Fix: the arm drops only `hub_lt15m` and `hub_15_60m`; `hub_unknown` stays in both.
  - Evidence: new test `test_base_rate_drift_at_sensor_start_is_not_credited_to_the_hub` (p == p_no_hub to 1e-6). Replay gap fell from -0.046 to -0.024 (all) and -0.041 to -0.021 (cold): about half the earlier in-sample "Hub gain" was drift. The old replay arm (#3927) had the same flaw.
- Finding: `hub_vs_no_hub` showed a P(hub better) from day 2.
  - Fix: gap and P appear from 14 days with the arm (`HUB_MIN_DAYS`, the first pre-registered read) and at least one message hour; before that, counts only.
  - Evidence: `test_hub_vs_no_hub_reads_none_before_any_arm_row`.

- Finding (Orion r2): the eval's own pairing kept the partial current day, so all/cold moved with the clock (-0.024 at 11Z, -0.019 at 17Z; same code at fe0ece419 and e564f0555 gave identical numbers at a fixed clock), and the hub_on quote came from a different subset window.
  - Fix: `hub_paired` now calls `hub_vs_no_hub` itself; `--until` fixes the clock; `fit_last_hour` makes the coefficient read reproducible.
  - Evidence: replay above, one computation for all four subsets.
- Finding (Orion r2): subsets printed P from 2 of their own days; outreach split was prose only; ties diluted the gap.
  - Fix: each subset needs its own 14 full days; `no_outreach` subset from `mark_outreach` (exposure window [h-65m, h+1h)); `gap_untied`.
  - Evidence: `test_each_subset_needs_its_own_fourteen_days`, `test_outreach_exposure_window_reaches_back_with_the_hub_and_through_the_hour`, `test_no_outreach_subset_drops_exposed_hours_and_is_absent_when_unmarked`.

## Restart required

```bash
# after merge, from clean primary main: git pull (auto-applies v2 migration), then
scripts/safe_docker_build.sh orion-prediction up -d --build
```

## Risks / concerns

- Severity: low
- Concern: the replay Hub gain (#3927's P 0.90 / 0.87, and this branch's first run) was about half era drift. The live read is now the only fair test.
- Mitigation: arm fixed before deploy; the 14/28-day clock starts at deploy.
- Concern: each hourly tick now fits two logistic models instead of one (about 2x a sub-second fit).
- Mitigation: none needed at one forecast per hour.
- Concern: the 12-01 calibration shows timid middle bins; this patch does not change that.
- Mitigation: decide from live rows later (handoff item 4).
- Issues opened: none. Issues closed: none (#3945 stays open for the live reads).
- Live path: UNVERIFIED until deploy; check new rows carry p_no_hub and the grade shows hub_vs_no_hub.

## PR link

(this PR)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
